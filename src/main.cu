#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "../include/HullWhite.cuh"

#define CUDA_CHECK(call)                                                                 \
    do                                                                                   \
    {                                                                                    \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess)                                                          \
        {                                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err));                                            \
            exit(EXIT_FAILURE);                                                          \
        }                                                                                \
    } while (0)

// Helper on host to estimate P(0, T) using the existing zeroCouponBondPrice kernel
static float estimateP0(curandState *d_state, float *d_sum, unsigned long long seed,
                        float sigma, float a, float T, int N, int n,
                        int numBlocks, int threadsPerBlock)
{
    init_curand_state<<<numBlocks, threadsPerBlock>>>(seed, n, d_state);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

    zeroCouponBondPrice<<<numBlocks, threadsPerBlock>>>(d_state, d_sum, sigma, a, 0.0f, T, N, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    return h_sum / static_cast<float>(n);
}

int main(void)
{
    // Model parameters from Section 6
    const float r0 = 0.012f;
    const float a = 1.0f;
    const float sigma = 0.1f;

    // Option parameters for Question 2.b: ZBC(5, 10, exp(-0.1))
    const float S1 = 5.0f;
    const float S2 = 10.0f;
    const float K = expf(-0.1f);

    // Monte Carlo & time-discretization parameters
    const int n = 1 << 18; // 262,144 paths
    const int N_per_unit = 100;
    const int threadsPerBlock = 256;
    const int numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    const unsigned long long seed = 42ULL;

    curandState *d_state = nullptr;
    float *d_sum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state, n * sizeof(curandState)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));

    // Estimate market curve values P(0, S1), P(0, S2), and f(0, S1) via Q1 kernel
    const float h = 0.05f;
    float P0_S1 = estimateP0(d_state, d_sum, seed, sigma, a, S1, static_cast<int>(S1 * N_per_unit), n, numBlocks, threadsPerBlock);
    float P0_S2 = estimateP0(d_state, d_sum, seed, sigma, a, S2, static_cast<int>(S2 * N_per_unit), n, numBlocks, threadsPerBlock);
    float P0_S1_minus = estimateP0(d_state, d_sum, seed, sigma, a, S1 - h, static_cast<int>((S1 - h) * N_per_unit), n, numBlocks, threadsPerBlock);
    float P0_S1_plus = estimateP0(d_state, d_sum, seed, sigma, a, S1 + h, static_cast<int>((S1 + h) * N_per_unit), n, numBlocks, threadsPerBlock);
    float f0_S1 = -(logf(P0_S1_plus) - logf(P0_S1_minus)) / (2.0f * h);

    // Question 2.b: Monte Carlo simulation of ZBC(5, 10, exp(-0.1))
    init_curand_state<<<numBlocks, threadsPerBlock>>>(seed + 1ULL, n, d_state);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

    zeroCouponBondCallPrice<<<numBlocks, threadsPerBlock>>>(
        d_state, d_sum, r0, sigma, a, S1, S2, K, P0_S1, P0_S2, f0_S1,
        static_cast<int>(S1 * N_per_unit), n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_sum = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    float zbc = h_sum / static_cast<float>(n);

    printf("P(0, %.1f) = %.6f\n", S1, P0_S1);
    printf("P(0, %.1f) = %.6f\n", S2, P0_S2);
    printf("f(0, %.1f) = %.6f\n", S1, f0_S1);
    printf("ZBC(%.1f, %.1f, exp(-0.1)=%.6f) = %.6f\n", S1, S2, K, zbc);

    CUDA_CHECK(cudaFree(d_sum));
    CUDA_CHECK(cudaFree(d_state));
    return 0;
}
