#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "../include/HullWhite.cuh"

void testCUDA(cudaError_t error, const char *file, int line)
{
    if (error != cudaSuccess)
    {
        fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}
#define testCUDA(error) (testCUDA(error, __FILE__, __LINE__))

static float estimateP0(curandState *devStates, float *dev_sum, unsigned long long seed,
                        float sigma, float a, float T, int N, int n, int NB, int NTPB)
{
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

double hostZeroCouponBondPrice(double sigma, double a, double T, int N)
{
    if (T <= 0.0 || N <= 0)
        return 1.0;
    double r = 0.012;
    double dt = T / N;
    double integral = 0.0;
    for (int i = 0; i < N; i++)
    {
        double t = i * dt;
        double k1 = (double)marketFitting((float)t) - a * r;
        double k2 = (double)marketFitting((float)(t + 0.5 * dt)) - a * (r + 0.5 * dt * k1);
        double k3 = (double)marketFitting((float)(t + 0.5 * dt)) - a * (r + 0.5 * dt * k2);
        double k4 = (double)marketFitting((float)(t + dt)) - a * (r + dt * k3);
        double next_r = r + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        integral += 0.5 * dt * (r + next_r);
        r = next_r;
    }
    return exp(-integral + 0.5 * sigma * sigma * (1.0 / (a * a)) *
                                (T - (2.0 / a) * (1.0 - exp(-a * T)) + (1.0 / (2.0 * a)) * (1.0 - exp(-2.0 * a * T))));
}

double hostForwardRate(double sigma, double a, double T, int N)
{
    const double eps = 1e-4;
    double T0 = (T - eps < 0.0) ? 0.0 : T - eps;
    double T1 = (T + eps > 10.0) ? 10.0 : T + eps;
    double P1 = hostZeroCouponBondPrice(sigma, a, T1, N);
    double P0 = hostZeroCouponBondPrice(sigma, a, T0, N);
    return -(log(P1) - log(P0)) / (T1 - T0);
}

int main(void)
{
    const float r0 = 0.012f;
    const float a = 1.0f;
    const float sigma = 0.1f;
    const float S1 = 5.0f;
    const float S2 = 10.0f;
    const float K = expf(-0.1f);

    const int NTPB = 512;
    const int NB_max = 512;
    const int n_max = NB_max * NTPB;
    const int N_per_unit = 100;
    const unsigned long long seed = 1234ULL;

    curandState *devStates;
    float *dev_sum, *dev_sum2;
    testCUDA(cudaMalloc(&devStates, n_max * sizeof(curandState)));
    testCUDA(cudaMalloc(&dev_sum, sizeof(float)));
    testCUDA(cudaMalloc(&dev_sum2, sizeof(float)));

    FILE *fp = fopen("slides/results_data.json", "w");
    if (!fp)
    {
        fprintf(stderr, "Cannot open slides/results_data.json\n");
        return 1;
    }

    // Q1 grid
    const int M = 20;
    const float dT = 10.0f / M;
    const int N_ref = 10000;
    float Pgrid[M + 1], fgrid[M + 1], Pexact[M + 1], fexact[M + 1], theta_rec[M + 1], theta_exact[M + 1];

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    float time_q1_ms = 0.0f;
    cudaEventRecord(ev0, 0);
    for (int i = 0; i <= M; ++i)
    {
        float T = i * dT;
        Pgrid[i] = estimateP0(devStates, dev_sum, seed, sigma, a, T, (int)(T * N_per_unit), n_max, NB_max, NTPB);
        Pexact[i] = (float)hostZeroCouponBondPrice(sigma, a, T, N_ref);
        fexact[i] = (float)hostForwardRate(sigma, a, T, N_ref);
        theta_exact[i] = marketFitting(T);
    }
    for (int i = 0; i <= M; ++i)
    {
        if (i == 0)
            fgrid[i] = -(logf(Pgrid[1]) - logf(Pgrid[0])) / dT;
        else if (i == M)
            fgrid[i] = -(logf(Pgrid[M]) - logf(Pgrid[M - 1])) / dT;
        else
            fgrid[i] = -(logf(Pgrid[i + 1]) - logf(Pgrid[i - 1])) / (2.0f * dT);
    }
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&time_q1_ms, ev0, ev1);

    // Q2a MC recovery
    float *f_dev, *theta_dev;
    testCUDA(cudaMalloc(&f_dev, (M + 1) * sizeof(float)));
    testCUDA(cudaMalloc(&theta_dev, (M + 1) * sizeof(float)));
    testCUDA(cudaMemcpy(f_dev, fgrid, (M + 1) * sizeof(float), cudaMemcpyHostToDevice));
    float time_q2a_ms = 0.0f;
    cudaEventRecord(ev0, 0);
    recoverTheta<<<(M + 1 + 255) / 256, 256>>>(f_dev, theta_dev, dT, sigma, a, M);
    testCUDA(cudaGetLastError());
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&time_q2a_ms, ev0, ev1);
    testCUDA(cudaMemcpy(theta_rec, theta_dev, (M + 1) * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(f_dev);
    cudaFree(theta_dev);

    // Q2a unit test (Mu=200)
    const int Mu = 200;
    const float dTu = 10.0f / Mu;
    float f_exact_u[201], theta_exact_u[201], theta_rec_u[201];
    for (int i = 0; i <= Mu; ++i)
    {
        float T = i * dTu;
        f_exact_u[i] = (float)hostForwardRate(sigma, a, T, N_ref);
        theta_exact_u[i] = marketFitting(T);
    }
    float *f_dev_u, *theta_dev_u;
    testCUDA(cudaMalloc(&f_dev_u, (Mu + 1) * sizeof(float)));
    testCUDA(cudaMalloc(&theta_dev_u, (Mu + 1) * sizeof(float)));
    testCUDA(cudaMemcpy(f_dev_u, f_exact_u, (Mu + 1) * sizeof(float), cudaMemcpyHostToDevice));
    recoverTheta<<<(Mu + 1 + 255) / 256, 256>>>(f_dev_u, theta_dev_u, dTu, sigma, a, Mu);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());
    testCUDA(cudaMemcpy(theta_rec_u, theta_dev_u, (Mu + 1) * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(f_dev_u);
    cudaFree(theta_dev_u);

    float maxErrThetaUnit = 0.0f;
    for (int i = 1; i < Mu; ++i)
    {
        float err = fabsf(theta_rec_u[i] - theta_exact_u[i]);
        if (err > maxErrThetaUnit)
            maxErrThetaUnit = err;
    }

    float P0_S1 = Pgrid[M / 2];
    float P0_S2 = Pgrid[M];
    float f0_S1 = fgrid[M / 2];

    // Q2b convergence
    const int n_vals[4] = {4096, 16384, 65536, 262144};
    float zbc_vals[4], zbc_ci[4], zbc_ms[4];
    for (int k = 0; k < 4; ++k)
    {
        int n_cur = n_vals[k];
        int nb_cur = n_cur / NTPB;
        init_curand_state<<<nb_cur, NTPB>>>(seed + 1ULL, n_cur, devStates);
        testCUDA(cudaGetLastError());
        testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
        testCUDA(cudaMemset(dev_sum2, 0, sizeof(float)));

        cudaEventRecord(ev0, 0);
        zeroCouponBondCallPrice_k<<<nb_cur, NTPB>>>(
            devStates, dev_sum, dev_sum2, r0, sigma, a,
            S1, S2, K, P0_S1, P0_S2, f0_S1, (int)(S1 * N_per_unit), n_cur);
        testCUDA(cudaGetLastError());
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&zbc_ms[k], ev0, ev1);

        float s1 = 0.0f, s2 = 0.0f;
        testCUDA(cudaMemcpy(&s1, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
        testCUDA(cudaMemcpy(&s2, dev_sum2, sizeof(float), cudaMemcpyDeviceToHost));
        zbc_vals[k] = s1;
        zbc_ci[k] = (float)(1.96 * sqrt(((double)s2 - (double)s1 * (double)s1) / (double)(n_cur - 1)));
    }

    // Q3 sensitivity
    init_curand_state<<<NB_max, NTPB>>>(seed + 1ULL, n_max, devStates);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    testCUDA(cudaMemset(dev_sum2, 0, sizeof(float)));
    float sens_ms = 0.0f;
    cudaEventRecord(ev0, 0);
    zeroCouponBondCallSensitivity_k<<<NB_max, NTPB>>>(
        devStates, dev_sum, dev_sum2, r0, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1, (int)(S1 * N_per_unit), n_max);
    testCUDA(cudaGetLastError());
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&sens_ms, ev0, ev1);

    float sens_mc = 0.0f, sens2_mc = 0.0f;
    testCUDA(cudaMemcpy(&sens_mc, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    testCUDA(cudaMemcpy(&sens2_mc, dev_sum2, sizeof(float), cudaMemcpyDeviceToHost));
    float sens_ci = (float)(1.96 * sqrt(((double)sens2_mc - (double)sens_mc * (double)sens_mc) / (double)(n_max - 1)));

    const float eps_vals[5] = {1e-4f, 5e-4f, 1e-3f, 5e-3f, 1e-2f};
    float fd_vals[5];
    for (int k = 0; k < 5; ++k)
    {
        float eps = eps_vals[k];
        float zp = 0.0f, zm = 0.0f;
        init_curand_state<<<NB_max, NTPB>>>(seed + 1ULL, n_max, devStates);
        testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
        zeroCouponBondCallPriceFixedMarket_k<<<NB_max, NTPB>>>(
            devStates, dev_sum, r0, sigma + eps, sigma, a,
            S1, S2, K, P0_S1, P0_S2, f0_S1, (int)(S1 * N_per_unit), n_max);
        testCUDA(cudaDeviceSynchronize());
        testCUDA(cudaMemcpy(&zp, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));

        init_curand_state<<<NB_max, NTPB>>>(seed + 1ULL, n_max, devStates);
        testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
        zeroCouponBondCallPriceFixedMarket_k<<<NB_max, NTPB>>>(
            devStates, dev_sum, r0, sigma - eps, sigma, a,
            S1, S2, K, P0_S1, P0_S2, f0_S1, (int)(S1 * N_per_unit), n_max);
        testCUDA(cudaDeviceSynchronize());
        testCUDA(cudaMemcpy(&zm, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
        fd_vals[k] = (zp - zm) / (2.0f * eps);
    }

    // Write JSON
    fprintf(fp, "{\n");
    fprintf(fp, "  \"q1\": {\n    \"T\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.2f", i ? "," : "", i * dT);
    fprintf(fp, "],\n    \"P_mc\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.8f", i ? "," : "", Pgrid[i]);
    fprintf(fp, "],\n    \"P_exact\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.8f", i ? "," : "", Pexact[i]);
    fprintf(fp, "],\n    \"f_mc\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.8f", i ? "," : "", fgrid[i]);
    fprintf(fp, "],\n    \"f_exact\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.8f", i ? "," : "", fexact[i]);
    fprintf(fp, "],\n    \"time_ms\": %.4f\n  },\n", time_q1_ms);

    fprintf(fp, "  \"q2a\": {\n    \"theta_rec\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.8f", i ? "," : "", theta_rec[i]);
    fprintf(fp, "],\n    \"theta_exact\": [");
    for (int i = 0; i <= M; ++i) fprintf(fp, "%s%.8f", i ? "," : "", theta_exact[i]);
    fprintf(fp, "],\n    \"Tu\": [");
    for (int i = 0; i <= Mu; ++i) fprintf(fp, "%s%.4f", i ? "," : "", i * dTu);
    fprintf(fp, "],\n    \"theta_rec_u\": [");
    for (int i = 0; i <= Mu; ++i) fprintf(fp, "%s%.8f", i ? "," : "", theta_rec_u[i]);
    fprintf(fp, "],\n    \"theta_exact_u\": [");
    for (int i = 0; i <= Mu; ++i) fprintf(fp, "%s%.8f", i ? "," : "", theta_exact_u[i]);
    fprintf(fp, "],\n    \"max_err_unit\": %.8e,\n    \"time_ms\": %.4f\n  },\n", maxErrThetaUnit, time_q2a_ms);

    fprintf(fp, "  \"q2b\": {\n    \"n\": [");
    for (int k = 0; k < 4; ++k) fprintf(fp, "%s%d", k ? "," : "", n_vals[k]);
    fprintf(fp, "],\n    \"zbc\": [");
    for (int k = 0; k < 4; ++k) fprintf(fp, "%s%.8f", k ? "," : "", zbc_vals[k]);
    fprintf(fp, "],\n    \"ci\": [");
    for (int k = 0; k < 4; ++k) fprintf(fp, "%s%.8f", k ? "," : "", zbc_ci[k]);
    fprintf(fp, "],\n    \"time_ms\": [");
    for (int k = 0; k < 4; ++k) fprintf(fp, "%s%.4f", k ? "," : "", zbc_ms[k]);
    fprintf(fp, "]\n  },\n");

    fprintf(fp, "  \"q3\": {\n    \"sens_mc\": %.8f,\n    \"sens_ci\": %.8f,\n    \"time_ms\": %.4f,\n", sens_mc, sens_ci, sens_ms);
    fprintf(fp, "    \"eps\": [");
    for (int k = 0; k < 5; ++k) fprintf(fp, "%s%.6f", k ? "," : "", eps_vals[k]);
    fprintf(fp, "],\n    \"fd\": [");
    for (int k = 0; k < 5; ++k) fprintf(fp, "%s%.8f", k ? "," : "", fd_vals[k]);
    fprintf(fp, "]\n  }\n}\n");

    fclose(fp);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dev_sum);
    cudaFree(dev_sum2);
    cudaFree(devStates);
    return 0;
}
