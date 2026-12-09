#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "../include/HullWhite.cuh"

// Function that catches the error
void testCUDA(cudaError_t error, const char *file, int line)
{

    if (error != cudaSuccess)
    {
        printf("There is an error in file %s at line %d\n", file, line);
        exit(EXIT_FAILURE);
    }
}

// Has to be defined in the compilation in order to get the correct value of the macros __FILE__ and __LINE__
#define testCUDA(error) (testCUDA(error, __FILE__, __LINE__))

namespace parameters
{
    // Parametres du modele Hull-White (Section 6)
    const float r0 = 0.012f;
    const float a = 1.0f;
    const float sigma = 0.1f;

    // Parametres Monte Carlo et grille GPU
    const int NTPB = 512;
    const int NB = 512;
    const int n = NB * NTPB; // 262,144 trajectoires

    const int N_per_unit = 100;
    const int N_ref = 10000; // pas pour la référence analytique
    const unsigned long long seed = 1234ULL;

    // Parametres de l'option (Question 2.b) : ZBC(5, 10, exp(-0.1))
    const float S1 = 5.0f;
    const float S2 = 10.0f;
    const float K = expf(-0.1f);

    const int M = 20; // grille [0,10], pas 0.5
    const float dT = 10.0f / M;

    // ---------- Q2.a : test unitaire de recoverTheta avec f exact ----------
    const int Mu = 200;
    const float dTu = 10.0f / Mu;

    const float eps = 1e-3f;
}

class GpuTimer
{
public:
    GpuTimer()
    {
        cudaEventCreate(&start_);
        cudaEventCreate(&stop_);
        cudaEventRecord(start_, 0);
    }
    ~GpuTimer()
    {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    float stop()
    {
        cudaEventRecord(stop_, 0);
        cudaEventSynchronize(stop_);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, start_, stop_);
        return ms;
    }

private:
    cudaEvent_t start_ = nullptr, stop_ = nullptr;
};

static double ci95(float sum, float sum2, int n)
{
    double var = (double)sum2 - (double)sum * (double)sum;
    return 1.96 * std::sqrt(var / (n - 1));
}

struct MCResult
{
    float mean = 0.f;
    float second = 0.f;
    float ms = 0.f;
};

static MCResult runZBCPrice(curandState *devStates, float *dev_sum, float *dev_sum2, float sigma, float P0_S1, float P0_S2, float f0_S1)
{
    using namespace parameters;
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    testCUDA(cudaMemset(dev_sum2, 0, sizeof(float)));
    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    GpuTimer timer;
    zeroCouponBondCallPrice_k<<<NB, NTPB>>>(
        devStates, dev_sum, dev_sum2, r0, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());
    MCResult res;
    res.ms = timer.stop();
    testCUDA(cudaMemcpy(&res.mean, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    testCUDA(cudaMemcpy(&res.second, dev_sum2, sizeof(float), cudaMemcpyDeviceToHost));
    return res;
}

static MCResult runZBCSensitivity(curandState *devStates, float *dev_sum, float *dev_sum2, float P0_S1, float P0_S2, float f0_S1)
{
    using namespace parameters;
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    testCUDA(cudaMemset(dev_sum2, 0, sizeof(float)));
    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    GpuTimer timer;
    zeroCouponBondCallSensitivity_k<<<NB, NTPB>>>(
        devStates, dev_sum, dev_sum2, r0, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());
    MCResult res;
    res.ms = timer.stop();
    testCUDA(cudaMemcpy(&res.mean, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    testCUDA(cudaMemcpy(&res.second, dev_sum2, sizeof(float), cudaMemcpyDeviceToHost));
    return res;
}

static float runZBCFixedMarket(curandState *devStates, float *dev_sum, float sigma, float sigma0, float P0_S1, float P0_S2, float f0_S1)
{
    using namespace parameters;
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    zeroCouponBondCallPriceFixedMarket_k<<<NB, NTPB>>>(
        devStates, dev_sum, r0, sigma, sigma0, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());
    float sum = 0.f;
    testCUDA(cudaMemcpy(&sum, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    return sum;
}

struct Q1Result
{
    float Pgrid[parameters::M + 1] = {};
    float fgrid[parameters::M + 1] = {};
    float maxErrP = 0.f;
    float maxErrF = 0.f;
    float ms = 0.f;
};

static Q1Result runQ1(curandState *devStates)
{
    using namespace parameters;
    Q1Result r;

    // P(0,T) Monte Carlo en un seul lancement GPU
    float *P_dev = nullptr;
    testCUDA(cudaMalloc(&P_dev, (M + 1) * sizeof(float)));
    testCUDA(cudaMemset(P_dev, 0, (M + 1) * sizeof(float)));

    init_curand_state<<<NB, NTPB>>>(seed, n, devStates);
    testCUDA(cudaGetLastError());

    {
        GpuTimer timer;
        zeroCouponBondCurve_k<<<NB, NTPB>>>(
            devStates, P_dev, r0, sigma, a, dT, M, (int)(dT * N_per_unit), n);
        testCUDA(cudaGetLastError());
        r.ms = timer.stop();
    }

    testCUDA(cudaMemcpy(r.Pgrid, P_dev, (M + 1) * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(P_dev);

    // f(0,T) by finite differences on log P
    for (int i = 0; i <= M; ++i)
    {
        if (i == 0)
            r.fgrid[i] = -(logf(r.Pgrid[1]) - logf(r.Pgrid[0])) / dT;
        else if (i == M)
            r.fgrid[i] = -(logf(r.Pgrid[M]) - logf(r.Pgrid[M - 1])) / dT;
        else
            r.fgrid[i] = -(logf(r.Pgrid[i + 1]) - logf(r.Pgrid[i - 1])) / (2.f * dT);
    }

    // Comparison with analytical reference
    for (int i = 0; i <= M; ++i)
    {
        float exact = (float)hostZeroCouponBondPrice(sigma, a, i * dT, N_ref);
        r.maxErrP = std::max(r.maxErrP, fabsf(r.Pgrid[i] - exact));
    }
    for (int i = 1; i < M; ++i)
    {
        float exact = (float)hostForwardRate(sigma, a, i * dT, N_ref);
        r.maxErrF = std::max(r.maxErrF, fabsf(r.fgrid[i] - exact));
    }
    return r;
}

struct Q2aResult
{
    float maxErrThetaUnit = 0.f;
    float slope1 = 0.f, inter1 = 0.f;
    float slope2 = 0.f, inter2 = 0.f;
    float theta_cont_left = 0.f;
    float theta_cont_right = 0.f;
};

static Q2aResult runQ2a(const float *fgrid)
{
    using namespace parameters;
    Q2aResult r;

    // --- Unit test with exact f on a finer grid
    {
        float f_exact[Mu + 1], theta_exact[Mu + 1], theta_rec[Mu + 1];
        for (int i = 0; i <= Mu; ++i)
        {
            float T = i * dTu;
            f_exact[i] = (float)hostForwardRate(sigma, a, T, N_ref);
            theta_exact[i] = marketFitting(T);
        }

        float *f_dev = nullptr, *theta_dev = nullptr;
        testCUDA(cudaMalloc(&f_dev, (Mu + 1) * sizeof(float)));
        testCUDA(cudaMalloc(&theta_dev, (Mu + 1) * sizeof(float)));
        testCUDA(cudaMemcpy(f_dev, f_exact, (Mu + 1) * sizeof(float),
                            cudaMemcpyHostToDevice));
        recoverTheta<<<(Mu + 1 + 255) / 256, 256>>>(
            f_dev, theta_dev, dTu, sigma, a, Mu);
        testCUDA(cudaGetLastError());
        testCUDA(cudaDeviceSynchronize());
        testCUDA(cudaMemcpy(theta_rec, theta_dev, (Mu + 1) * sizeof(float),
                            cudaMemcpyDeviceToHost));

        for (int i = 1; i < Mu; ++i)
            r.maxErrThetaUnit = std::max(r.maxErrThetaUnit,
                                         fabsf(theta_rec[i] - theta_exact[i]));

        cudaFree(f_dev);
        cudaFree(theta_dev);
    }
    {
        float theta_rec[M + 1];
        float *f_dev = nullptr, *theta_dev = nullptr;
        testCUDA(cudaMalloc(&f_dev, (M + 1) * sizeof(float)));
        testCUDA(cudaMalloc(&theta_dev, (M + 1) * sizeof(float)));
        testCUDA(cudaMemcpy(f_dev, fgrid, (M + 1) * sizeof(float),
                            cudaMemcpyHostToDevice));

        recoverTheta<<<(M + 1 + 255) / 256, 256>>>(
            f_dev, theta_dev, dT, sigma, a, M);
        testCUDA(cudaGetLastError());
        testCUDA(cudaDeviceSynchronize());
        testCUDA(cudaMemcpy(theta_rec, theta_dev, (M + 1) * sizeof(float),
                            cudaMemcpyDeviceToHost));

        auto linreg = [&](int i0, int i1, float &slope, float &intercept)
        {
            float sx = 0.f, sy = 0.f, sxx = 0.f, sxy = 0.f;
            int cnt = 0;
            for (int i = i0; i <= i1; ++i)
            {
                float x = i * dT, y = theta_rec[i];
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
                ++cnt;
            }
            float den = cnt * sxx - sx * sx;
            slope = (cnt * sxy - sx * sy) / den;
            intercept = (sy - slope * sx) / cnt;
        };

        const int i5 = M / 2; // T = 5
        linreg(1, i5 - 1, r.slope1, r.inter1);
        linreg(i5 + 1, M - 1, r.slope2, r.inter2);
        r.theta_cont_left = theta_rec[i5 - 1];
        r.theta_cont_right = theta_rec[i5 + 1];

        cudaFree(f_dev);
        cudaFree(theta_dev);
    }
    return r;
}

int main(void)
{
    using namespace parameters;
    curandState *devStates = nullptr;
    float *dev_sum = nullptr, *dev_sum2 = nullptr;
    testCUDA(cudaMalloc(&devStates, n * sizeof(curandState)));
    testCUDA(cudaMalloc(&dev_sum, sizeof(float)));
    testCUDA(cudaMalloc(&dev_sum2, sizeof(float)));

    // =======================================================================
    // Q1
    // =======================================================================
    Q1Result q1 = runQ1(devStates);

    printf("\n=== Tests Q1 ===\n");
    printf("Execution time Q1   = %f ms\n", q1.ms);
    printf("P(0,0)                  = %f  (attendu 1)\n", q1.Pgrid[0]);
    printf("f(0,0)                  = %f  (attendu %.4f)\n", q1.fgrid[0], r0);
    printf("max |P_MC - P_analytic| = %e\n", q1.maxErrP);
    printf("max |f_MC - f_analytic| = %e\n", q1.maxErrF);

    // =======================================================================
    // Q2.a
    // =======================================================================
    Q2aResult q2a = runQ2a(q1.fgrid);

    printf("\n=== Test unitaire Q2.a (f exact) ===\n");
    printf("max |theta_rec - theta_exact| = %e\n", q2a.maxErrThetaUnit);

    printf("\n=== Test intégration Q2.a (f Monte Carlo) ===\n");
    printf("[0,5]  : slope=%f intercept=%f   (attendu ~0.0014, ~0.012)\n",
           q2a.slope1, q2a.inter1);
    printf("[5,10] : slope=%f intercept=%f   (attendu ~0.0010, ~0.014)\n",
           q2a.slope2, q2a.inter2);
    printf("continuité : theta(5-) = %f, theta(5+) = %f   (attendu ~0.019)\n",
           q2a.theta_cont_left, q2a.theta_cont_right);

    // =======================================================================
    // Bilan Q1 / Q2.a
    // =======================================================================
    int failed = 0;
    auto check = [&](bool ok, const char *msg)
    {
        if (!ok)
        {
            printf("ECHEC %s\n", msg);
            ++failed;
        }
    };

    check(fabsf(q1.Pgrid[0] - 1.0f) < 1e-5f, "P(0,0)");
    check(fabsf(q1.fgrid[0] - r0) < 1e-2f, "f(0,0)");
    check(q1.maxErrP < 1e-2f, "Q1 P vs analytic");
    check(q1.maxErrF < 2e-2f, "Q1 f vs analytic");
    check(q2a.maxErrThetaUnit < 1e-3f, "Q2.a unitaire");
    check(fabsf(q2a.slope1 - 0.0014f) < 5e-3f, "pente [0,5]");
    check(fabsf(q2a.slope2 - 0.0010f) < 5e-3f, "pente [5,10]");
    check(fabsf(q2a.inter1 - 0.012f) < 5e-3f, "intercept [0,5]");
    check(fabsf(q2a.inter2 - 0.014f) < 5e-3f, "intercept [5,10]");
    check(fabsf(q2a.theta_cont_left - q2a.theta_cont_right) < 5e-3f,
          "continuité en T=5");

    printf("\n=== Bilan ===\n");
    if (failed == 0)
        printf("Tous les tests passent.\n");
    else
        printf("%d test(s) en échec.\n", failed);

    // Market data for Q2.b and Q3 (S1 = 5, S2 = 10)
    const float P0_S1 = q1.Pgrid[M / 2];
    const float P0_S2 = q1.Pgrid[M];
    const float f0_S1 = q1.fgrid[M / 2];

    // =======================================================================
    // Q2.b : MC ZBC(5, 10, e^{-0.1})
    // =======================================================================
    MCResult zbc = runZBCPrice(devStates, dev_sum, dev_sum2, sigma, P0_S1, P0_S2, f0_S1);
    double ci = ci95(zbc.mean, zbc.second, n);

    printf("\n=== Resultats ZBC (Question 2.b) ===\n");
    printf("P(0, %.1f) = %f\n", S1, P0_S1);
    printf("P(0, %.1f) = %f\n", S2, P0_S2);
    printf("f(0, %.1f) = %f\n", S1, f0_S1);
    printf("Estimated ZBC(%.1f, %.1f, exp(-0.1)=%f): %f\n",
           S1, S2, K, zbc.mean);
    printf("95%% CI error : %f\n", ci);
    printf("Execution time (MC)     : %f ms\n", zbc.ms);

    // =======================================================================
    // Q3 : MC pathwise sensitivity ∂σ ZBC, compared to finite differences
    // =======================================================================
    MCResult sens = runZBCSensitivity(devStates, dev_sum, dev_sum2,
                                      P0_S1, P0_S2, f0_S1);
    double sens_ci = ci95(sens.mean, sens.second, n);

    float zbc_plus = runZBCFixedMarket(devStates, dev_sum,
                                       sigma + eps, sigma,
                                       P0_S1, P0_S2, f0_S1);
    float zbc_minus = runZBCFixedMarket(devStates, dev_sum,
                                        sigma - eps, sigma,
                                        P0_S1, P0_S2, f0_S1);
    float sens_fd = (zbc_plus - zbc_minus) / (2.f * eps);

    printf("\n=== Resultats Sensibilite d_sigma ZBC (Question 3) ===\n");
    printf("MC pathwise d_sigma ZBC : %f (+/- %f, 95%% CI)\n", sens.mean, sens_ci);
    printf("Finite diff (eps=%.4f)  : %f\n", eps, sens_fd);
    printf("Abs diff |MC - FD|      : %f\n", fabsf(sens.mean - sens_fd));
    printf("Execution time (MC)     : %f ms\n", sens.ms);

    // =======================================================================
    // Bilan Q2.b & Q3 (validation analytique Brigo & Mercurio [3])
    // =======================================================================
    double B_S1_S2 = (1.0 - std::exp(-(double)a * (S2 - S1))) / (double)a;
    double sigma_P = (double)sigma * B_S1_S2 * std::sqrt((1.0 - std::exp(-2.0 * (double)a * S1)) / (2.0 * (double)a));
    double h_bm = std::log((double)P0_S2 / ((double)K * (double)P0_S1)) / sigma_P + 0.5 * sigma_P;
    auto norm_cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    auto norm_pdf = [](double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI); };
    double zbc_exact = (double)P0_S2 * norm_cdf(h_bm) - (double)K * (double)P0_S1 * norm_cdf(h_bm - sigma_P);
    double sens_exact = (double)P0_S2 * norm_pdf(h_bm) * (sigma_P / (double)sigma);
    double zbc_lb = std::max((double)P0_S2 - (double)K * (double)P0_S1, 0.0);

    printf("\n=== Bilan Q2.b & Q3 ===\n");
    printf("ZBC analytique (Brigo-Mercurio) : %f (err = %e)\n", zbc_exact, std::fabs((double)zbc.mean - zbc_exact));
    printf("d_sigma ZBC analytique          : %f (err = %e)\n", sens_exact, std::fabs((double)sens.mean - sens_exact));

    int failed_q23 = 0;
    auto check_q23 = [&](bool ok, const char *msg)
    {
        if (!ok)
        {
            printf("ECHEC %s\n", msg);
            ++failed_q23;
        }
    };
    check_q23((double)zbc.mean >= zbc_lb - 1e-4, "borne d'arbitrage ZBC");
    check_q23(std::fabs((double)zbc.mean - zbc_exact) <= std::max(1e-3, 2.0 * ci), "Q2.b ZBC vs analytique");
    check_q23(fabsf(sens.mean - sens_fd) < 1e-3f, "Q3 MC vs differences finies");
    check_q23(std::fabs((double)sens.mean - sens_exact) <= std::max(5e-3, 2.0 * sens_ci), "Q3 d_sigma ZBC vs analytique");

    if (failed_q23 == 0)
        printf("Tous les tests Q2.b & Q3 passent.\n");
    else
        printf("%d test(s) Q2.b & Q3 en echec.\n", failed_q23);

    cudaFree(dev_sum);
    cudaFree(dev_sum2);
    cudaFree(devStates);
    return 0;
}
