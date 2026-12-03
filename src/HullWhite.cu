#include "../include/HullWhite.cuh"

__global__ void init_curand_state(unsigned long long seed, int n, curandState *state)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n)
        curand_init(seed, tid, 0, state + tid);
}

__device__ float marketFitting(float t)
{
    float theta = 0.0f;
    if (t >= 0 && t < 5)
        theta = 0.012f + 0.0014f * t;
    else if (t >= 5 && t <= 10)
        theta = 0.019f + 0.001f * (t - 5);
    return theta;
}

__device__ float average(float r, float a, float t, float s)
{
    float dt = t - s;
    return r * expf(-a * dt) + 0.5f * dt * (expf(-a * dt) * marketFitting(s) + marketFitting(t));
}

__device__ float uncertainty(float sigma, float a, float t, float s)
{
    return sqrt(sigma * sigma * (1 - exp(-2 * a * (t - s))) / (2 * a));
}

__device__ float shortRate(float r, float sigma, float a, float t, float s, float G)
{
    return average(r, a, t, s) + uncertainty(sigma, a, t, s) * G;
}

__global__ void zeroCouponBondPrice(curandState *state, float *sum, float sigma, float a, float t, float T, int N, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float tmp[1024];
    tmp[threadIdx.x] = 0.0f;
    if (tid < n)
    {
        curandState localState = state[tid];
        float r = 0.012f;
        float dt = (T - t) / N;
        float integral = 0.0f;
        float s = t;
        for (int i = 0; i < N; i++)
        {
            float G = curand_normal(&localState);
            float current_t = s + dt;
            float next_r = shortRate(r, sigma, a, current_t, s, G);
            integral += 0.5f * dt * (r + next_r);
            r = next_r;
            s = current_t;
        }
        state[tid] = localState;
        tmp[threadIdx.x] = expf(-integral);
    }
    __syncthreads();
    for (int i = blockDim.x / 2; i != 0; i /= 2)
    {
        if (threadIdx.x < i)
            tmp[threadIdx.x] += tmp[threadIdx.x + i];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(sum, tmp[0]);
}

float forwardRate(unsigned long long seed, curandState *state, float h, float sigma, float a, float t, float T, int N, int n)
{
    float v1 = T - h;
    float v2 = T + h;

    float *avg;
    cudaMalloc(&avg, sizeof(float));
    cudaMemset(avg, 0, sizeof(float));

    float h_avg1, h_avg2;

    init_curand_state<<<(n + 255) / 256, 256>>>(seed, n, state);
    zeroCouponBondPrice<<<(n + 1023) / 1024, 1024>>>(state, avg, sigma, a, t, v1, N, n);
    cudaMemcpy(&h_avg1, avg, sizeof(float), cudaMemcpyDeviceToHost);
    h_avg1 /= (float)n;

    cudaMemset(avg, 0, sizeof(float));

    init_curand_state<<<(n + 255) / 256, 256>>>(seed, n, state);
    zeroCouponBondPrice<<<(n + 1023) / 1024, 1024>>>(state, avg, sigma, a, t, v2, N, n);
    cudaMemcpy(&h_avg2, avg, sizeof(float), cudaMemcpyDeviceToHost);
    h_avg2 /= (float)n;

    cudaFree(avg);

    return -(logf(h_avg2) - logf(h_avg1)) / (v2 - v1);
}

__global__ void recoverTheta(float *f, float *theta, float dT, float sigma, float a, int M)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid <= M)
    {
        float dfdT;
        if (tid == 0)
            dfdT = (*(f + 1) - *f) / dT;
        else if (tid == M)
            dfdT = (*(f + M) - *(f + M - 1)) / dT;
        else
            dfdT = (*(f + tid + 1) - *(f + tid - 1)) / (2.0f * dT);
        float T = tid * dT;
        *(theta + tid) = dfdT + a * *(f + tid) + (sigma * sigma * (1.0f - expf(-2.0f * a * T))) / (2.0f * a);
    }
}

// B(t, T) = (1 - exp(-a * (T - t))) / a
__device__ float bondB(float a, float t, float T)
{
    return (1.0f - expf(-a * (T - t))) / a;
}

// A(t, T) from the analytical Hull-White ZCB expression (subject eq. in Section 6.2)
__device__ float bondA(float sigma, float a, float t, float T, float P0_t, float P0_T, float f0_t)
{
    float B = bondB(a, t, T);
    float varTerm = (sigma * sigma * (1.0f - expf(-2.0f * a * T)) / (4.0f * a)) * B * B;
    return (P0_T / P0_t) * expf(B * f0_t - varTerm);
}

// Analytical zero-coupon bond price P(t, T) = A(t, T) * exp(-B(t, T) * r(t))
__device__ float analyticalZeroCouponBond(float r_t, float sigma, float a, float t, float T, float P0_t, float P0_T, float f0_t)
{
    float A = bondA(sigma, a, t, T, P0_t, P0_T, f0_t);
    float B = bondB(a, t, T);
    return A * expf(-B * r_t);
}

// Monte Carlo simulation on GPU for ZBC(S1, S2, K) = E[exp(-int_0^S1 r_s ds) * max(P(S1, S2) - K, 0)]
__global__ void zeroCouponBondCallPrice_k(curandState *devStates, float *sum_payoff, float *sum2_payoff,
                                          float r0, float sigma, float a,
                                          float S1, float S2, float K,
                                          float P0_S1, float P0_S2, float f0_S1,
                                          int N, int n)
{
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    __shared__ float dev_payoff[1024];
    __shared__ float dev2_payoff[1024];
    dev_payoff[threadIdx.x] = 0.0f;
    dev2_payoff[threadIdx.x] = 0.0f;

    if (idx < n)
    {
        // Copie de l'etat cuRAND dans les registres pour la performance
        curandState localState = devStates[idx];
        float r = r0;
        float dt = S1 / N;
        float integral = 0.0f;
        float s = 0.0f;

        // Simulation de la trajectoire sur [0, S1] et integrale par la methode des trapezes
        for (int i = 0; i < N; i++)
        {
            float G = curand_normal(&localState);
            float next_t = s + dt;
            float next_r = shortRate(r, sigma, a, next_t, s, G);
            integral += 0.5f * dt * (r + next_r);
            r = next_r;
            s = next_t;
        }

        // Calcul du payoff actualise: exp(-int_0^S1 r_s ds) * max(P(S1, S2) - K, 0)
        float P_S1_S2 = analyticalZeroCouponBond(r, sigma, a, S1, S2, P0_S1, P0_S2, f0_S1);
        float payoff = 0.0f;
        if (P_S1_S2 > K)
        {
            payoff = expf(-integral) * (P_S1_S2 - K);
        }
        dev_payoff[threadIdx.x] = payoff;
        dev2_payoff[threadIdx.x] = payoff * payoff;

        // Sauvegarde de l'etat cuRAND
        devStates[idx] = localState;
    }
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i /= 2)
    {
        if (threadIdx.x < i)
        {
            dev_payoff[threadIdx.x] += dev_payoff[i + threadIdx.x];
            dev2_payoff[threadIdx.x] += dev2_payoff[i + threadIdx.x];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        atomicAdd(sum_payoff, dev_payoff[0] / n);
        atomicAdd(sum2_payoff, dev2_payoff[0] / n);
    }
}
