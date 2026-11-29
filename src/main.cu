#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "../include/HullWhite.cuh"

// Function that catches the error
void testCUDA(cudaError_t error, const char *file, int line) {

    if (error != cudaSuccess) {
        printf("There is an error in file %s at line %d\n", file, line);
        exit(EXIT_FAILURE);
    }
}

// Has to be defined in the compilation in order to get the correct value of the
// macros __FILE__ and __LINE__
#define testCUDA(error) (testCUDA(error, __FILE__, __LINE__))

// Helper on host to estimate P(0, T) using the Q1 kernel
static float estimateP0(curandState *devStates, float *dev_sum, unsigned long long seed,
                        float sigma, float a, float T, int N, int n, int NB, int NTPB) {
    init_curand_state<<<NB, NTPB>>>(seed, n, devStates);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));

    zeroCouponBondPrice<<<NB, NTPB>>>(devStates, dev_sum, sigma, a, 0.0f, T, N, n);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());

    float sum = 0.0f;
    testCUDA(cudaMemcpy(&sum, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    return sum / n;
}

int main(void) {
    // Parametres du modele Hull-White (Section 6)
    const float r0 = 0.012f;
    const float a = 1.0f;
    const float sigma = 0.1f;

    // Parametres de l'option (Question 2.b) : ZBC(5, 10, exp(-0.1))
    const float S1 = 5.0f;
    const float S2 = 10.0f;
    const float K = expf(-0.1f);

    // Parametres Monte Carlo et grille GPU
    const int NTPB = 512;
    const int NB = 512;
    const int n = NB * NTPB; // 262,144 trajectoires
    const int N_per_unit = 100;
    const unsigned long long seed = 1234ULL;

    curandState *devStates;
    float *dev_sum, *dev_sum2;
    testCUDA(cudaMalloc(&devStates, n * sizeof(curandState)));
    testCUDA(cudaMalloc(&dev_sum, sizeof(float)));
    testCUDA(cudaMalloc(&dev_sum2, sizeof(float)));

    // Estimation des donnees de marche P(0, S1), P(0, S2) et f(0, S1) via Q1
    const float h = 0.05f;
    float P0_S1 = estimateP0(devStates, dev_sum, seed, sigma, a, S1, (int)(S1 * N_per_unit), n, NB, NTPB);
    float P0_S2 = estimateP0(devStates, dev_sum, seed, sigma, a, S2, (int)(S2 * N_per_unit), n, NB, NTPB);
    float P0_S1_minus = estimateP0(devStates, dev_sum, seed, sigma, a, S1 - h, (int)((S1 - h) * N_per_unit), n, NB, NTPB);
    float P0_S1_plus = estimateP0(devStates, dev_sum, seed, sigma, a, S1 + h, (int)((S1 + h) * N_per_unit), n, NB, NTPB);
    float f0_S1 = -(logf(P0_S1_plus) - logf(P0_S1_minus)) / (2.0f * h);

    // Question 2.b : Simulation Monte Carlo de ZBC(5, 10, exp(-0.1))
    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    testCUDA(cudaMemset(dev_sum2, 0, sizeof(float)));

    float Tim;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    zeroCouponBondCallPrice_k<<<NB, NTPB>>>(
        devStates, dev_sum, dev_sum2, r0, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&Tim, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    float sum = 0.0f, sum2 = 0.0f;
    testCUDA(cudaMemcpy(&sum, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    testCUDA(cudaMemcpy(&sum2, dev_sum2, sizeof(float), cudaMemcpyDeviceToHost));

    double ci_error = 1.96 * sqrt(((double)sum2 - (double)sum * (double)sum) / (double)(n - 1));

    printf("=== Resultats ZBC (Question 2.b) ===\n");
    printf("P(0, %.1f) = %f\n", S1, P0_S1);
    printf("P(0, %.1f) = %f\n", S2, P0_S2);
    printf("f(0, %.1f) = %f\n", S1, f0_S1);
    printf("Estimated ZBC(%.1f, %.1f, exp(-0.1)=%f): %f\n", S1, S2, K, sum);
    printf("95%% CI error: %f\n", ci_error);
    printf("Execution time: %f ms\n", Tim);

    cudaFree(dev_sum);
    cudaFree(dev_sum2);
    cudaFree(devStates);

    return 0;
}
