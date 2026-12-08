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

int main(void)
{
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

    // Donnees de marche P(0, S1), P(0, S2) et f(0, S1) issues de la grille Q1
    float P0_S1 = 0.0f, P0_S2 = 0.0f, f0_S1 = 0.0f;

    // ============================================================
    // ===== TESTS Q1 + Q2.a ======================================
    // ============================================================
    {
        const int M = 20; // grille [0,10], pas 0.5
        const float dT = 10.0f / M;
        const int N_unit = 100;  // pas MC par unité de temps
        const int N_ref = 10000; // pas pour la référence analytique

        float Pgrid[M + 1];
        float fgrid[M + 1];
        float theta_rec[M + 1];

        // ---------- Q1 : P(0,T) Monte Carlo en un seul lancement GPU ----------
        float *P_dev = nullptr;
        testCUDA(cudaMalloc(&P_dev, (M + 1) * sizeof(float)));
        testCUDA(cudaMemset(P_dev, 0, (M + 1) * sizeof(float)));

        init_curand_state<<<NB, NTPB>>>(seed, n, devStates);
        testCUDA(cudaGetLastError());

        float Tim_q1 = 0.0f;
        cudaEvent_t start_q1, stop_q1;
        cudaEventCreate(&start_q1);
        cudaEventCreate(&stop_q1);
        cudaEventRecord(start_q1, 0);

        zeroCouponBondCurve_k<<<NB, NTPB>>>(devStates, P_dev, r0, sigma, a, dT, M, (int)(dT * N_unit), n);
        testCUDA(cudaGetLastError());

        cudaEventRecord(stop_q1, 0);
        cudaEventSynchronize(stop_q1);
        cudaEventElapsedTime(&Tim_q1, start_q1, stop_q1);
        cudaEventDestroy(start_q1);
        cudaEventDestroy(stop_q1);

        testCUDA(cudaMemcpy(Pgrid, P_dev, (M + 1) * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(P_dev);

        // ---------- Q1 : f(0,T) par différences finies sur log P ----------
        for (int i = 0; i <= M; ++i)
        {
            if (i == 0)
                fgrid[i] = -(logf(Pgrid[1]) - logf(Pgrid[0])) / dT;
            else if (i == M)
                fgrid[i] = -(logf(Pgrid[M]) - logf(Pgrid[M - 1])) / dT;
            else
                fgrid[i] = -(logf(Pgrid[i + 1]) - logf(Pgrid[i - 1])) / (2.0f * dT);
        }

        printf("\n=== Tests Q1 ===\n");
        printf("Execution time Q1   = %f ms\n", Tim_q1);
        printf("P(0,0)              = %f  (attendu 1)\n", Pgrid[0]);
        printf("f(0,0)              = %f  (attendu %.4f)\n", fgrid[0], r0);

        // Comparaison P_MC vs P_analytic
        float maxErrP = 0.0f;
        for (int i = 0; i <= M; ++i)
        {
            float exact = hostZeroCouponBondPrice(sigma, a, i * dT, N_ref);
            float err = fabsf(Pgrid[i] - exact);
            if (err > maxErrP)
                maxErrP = err;
        }
        printf("max |P_MC - P_analytic| = %e\n", maxErrP);

        // Comparaison f_MC vs f_analytic
        float maxErrF = 0.0f;
        for (int i = 1; i < M; ++i)
        {
            float exact = hostForwardRate(sigma, a, i * dT, N_ref);
            float err = fabsf(fgrid[i] - exact);
            if (err > maxErrF)
                maxErrF = err;
        }
        printf("max |f_MC - f_analytic| = %e\n", maxErrF);

        // ---------- Q2.a : test unitaire de recoverTheta avec f exact ----------
        const int Mu = 200;
        const float dTu = 10.0f / Mu;

        float f_exact_u[201];
        float theta_exact_u[201];
        float theta_rec_u[201];

        for (int i = 0; i <= Mu; ++i)
        {
            float T = i * dTu;
            f_exact_u[i] = hostForwardRate(sigma, a, T, N_ref);
            theta_exact_u[i] = marketFitting(T);
        }

        float *f_dev_u = nullptr;
        float *theta_dev_u = nullptr;
        testCUDA(cudaMalloc(&f_dev_u, (Mu + 1) * sizeof(float)));
        testCUDA(cudaMalloc(&theta_dev_u, (Mu + 1) * sizeof(float)));
        testCUDA(cudaMemcpy(f_dev_u, f_exact_u, (Mu + 1) * sizeof(float),
                            cudaMemcpyHostToDevice));

        recoverTheta<<<(Mu + 1 + 255) / 256, 256>>>(
            f_dev_u, theta_dev_u, dTu, sigma, a, Mu);
        testCUDA(cudaGetLastError());
        testCUDA(cudaDeviceSynchronize());
        testCUDA(cudaMemcpy(theta_rec_u, theta_dev_u, (Mu + 1) * sizeof(float),
                            cudaMemcpyDeviceToHost));

        float maxErrThetaUnit = 0.0f;
        for (int i = 1; i < Mu; ++i)
        {
            float err = fabsf(theta_rec_u[i] - theta_exact_u[i]);
            if (err > maxErrThetaUnit)
                maxErrThetaUnit = err;
        }
        printf("\n=== Test unitaire Q2.a (f exact) ===\n");
        printf("max |theta_rec - theta_exact| = %e\n", maxErrThetaUnit);

        cudaFree(f_dev_u);
        cudaFree(theta_dev_u);

        // ---------- Q2.a : test d'intégration avec f Monte Carlo ----------
        float *f_dev = nullptr;
        float *theta_dev = nullptr;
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

        // Régression linéaire par morceaux
        auto linreg = [&](int i0, int i1, float &slope, float &intercept)
        {
            float sx = 0.f, sy = 0.f, sxx = 0.f, sxy = 0.f;
            int cnt = 0;
            for (int i = i0; i <= i1; ++i)
            {
                float x = i * dT;
                float y = theta_rec[i];
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
                cnt++;
            }
            float den = cnt * sxx - sx * sx;
            slope = (cnt * sxy - sx * sy) / den;
            intercept = (sy - slope * sx) / cnt;
        };

        int i5 = M / 2; // indice de T = 5
        float slope1, inter1, slope2, inter2;
        linreg(1, i5 - 1, slope1, inter1);     // segment [0,5]
        linreg(i5 + 1, M - 1, slope2, inter2); // segment [5,10]

        printf("\n=== Test intégration Q2.a (f Monte Carlo) ===\n");
        printf("[0,5]  : slope=%f intercept=%f   (attendu ~0.0014, ~0.012)\n",
               slope1, inter1);
        printf("[5,10] : slope=%f intercept=%f   (attendu ~0.0010, ~0.014)\n",
               slope2, inter2);
        printf("continuité : theta(5-) = %f, theta(5+) = %f   (attendu ~0.019)\n",
               theta_rec[i5 - 1], theta_rec[i5 + 1]);

        cudaFree(f_dev);
        cudaFree(theta_dev);

        // ---------- Assertions ----------
        printf("\n=== Bilan ===\n");
        int failed = 0;
        if (fabsf(Pgrid[0] - 1.0f) > 1e-5f)
        {
            printf("ECHEC P(0,0)\n");
            failed++;
        }
        if (fabsf(fgrid[0] - r0) > 1e-2f)
        {
            printf("ECHEC f(0,0)\n");
            failed++;
        }
        if (maxErrP > 1e-2f)
        {
            printf("ECHEC Q1 P vs analytic\n");
            failed++;
        }
        if (maxErrF > 2e-2f)
        {
            printf("ECHEC Q1 f vs analytic\n");
            failed++;
        }
        if (maxErrThetaUnit > 1e-3f)
        {
            printf("ECHEC Q2.a unitaire\n");
            failed++;
        }
        if (fabsf(slope1 - 0.0014f) > 5e-3f)
        {
            printf("ECHEC pente [0,5]\n");
            failed++;
        }
        if (fabsf(slope2 - 0.0010f) > 5e-3f)
        {
            printf("ECHEC pente [5,10]\n");
            failed++;
        }
        if (fabsf(inter1 - 0.012f) > 5e-3f)
        {
            printf("ECHEC intercept [0,5]\n");
            failed++;
        }
        if (fabsf(inter2 - 0.014f) > 5e-3f)
        {
            printf("ECHEC intercept [5,10]\n");
            failed++;
        }
        if (fabsf(theta_rec[i5 - 1] - theta_rec[i5 + 1]) > 5e-3f)
        {
            printf("ECHEC continuité en T=5\n");
            failed++;
        }

        if (failed == 0)
            printf("Tous les tests passent.\n");
        else
            printf("%d test(s) en échec.\n", failed);

        // Recuperation directe des valeurs pour Q2.b et Q3 (S1=5, S2=10)
        P0_S1 = Pgrid[M / 2];
        P0_S2 = Pgrid[M];
        f0_S1 = fgrid[M / 2];
    }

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

    // Question 3 : Sensibilite d_sigma ZBC(5, 10, exp(-0.1)) par Monte Carlo trajectoriel
    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    testCUDA(cudaMemset(dev_sum2, 0, sizeof(float)));

    float Tim_sens;
    cudaEvent_t start_sens, stop_sens;
    cudaEventCreate(&start_sens);
    cudaEventCreate(&stop_sens);
    cudaEventRecord(start_sens, 0);

    zeroCouponBondCallSensitivity_k<<<NB, NTPB>>>(
        devStates, dev_sum, dev_sum2, r0, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());

    cudaEventRecord(stop_sens, 0);
    cudaEventSynchronize(stop_sens);
    cudaEventElapsedTime(&Tim_sens, start_sens, stop_sens);
    cudaEventDestroy(start_sens);
    cudaEventDestroy(stop_sens);

    float sens_mc = 0.0f, sens2_mc = 0.0f;
    testCUDA(cudaMemcpy(&sens_mc, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));
    testCUDA(cudaMemcpy(&sens2_mc, dev_sum2, sizeof(float), cudaMemcpyDeviceToHost));
    double sens_ci_error = 1.96 * sqrt(((double)sens2_mc - (double)sens_mc * (double)sens_mc) / (double)(n - 1));

    // Comparaison avec une approximation par differences finies centrees en sigma = 0.1
    const float eps = 1e-3f;
    float zbc_plus = 0.0f, zbc_minus = 0.0f;

    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    zeroCouponBondCallPriceFixedMarket_k<<<NB, NTPB>>>(
        devStates, dev_sum, r0, sigma + eps, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());
    testCUDA(cudaMemcpy(&zbc_plus, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));

    init_curand_state<<<NB, NTPB>>>(seed + 1ULL, n, devStates);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemset(dev_sum, 0, sizeof(float)));
    zeroCouponBondCallPriceFixedMarket_k<<<NB, NTPB>>>(
        devStates, dev_sum, r0, sigma - eps, sigma, a,
        S1, S2, K, P0_S1, P0_S2, f0_S1,
        (int)(S1 * N_per_unit), n);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());
    testCUDA(cudaMemcpy(&zbc_minus, dev_sum, sizeof(float), cudaMemcpyDeviceToHost));

    float sens_fd = (zbc_plus - zbc_minus) / (2.0f * eps);

    printf("\n=== Resultats Sensibilite d_sigma ZBC (Question 3) ===\n");
    printf("MC pathwise d_sigma ZBC : %f (+/- %f, 95%% CI)\n", sens_mc, sens_ci_error);
    printf("Finite diff (eps=%.4f): %f\n", eps, sens_fd);
    printf("Abs diff |MC - FD|      : %f\n", fabsf(sens_mc - sens_fd));
    printf("Execution time (MC)     : %f ms\n", Tim_sens);

    // Validation analytique Q2.b & Q3 (Brigo & Mercurio [3])
    double B_S1_S2 = (1.0 - exp(-(double)a * (S2 - S1))) / (double)a;
    double sigma_P = (double)sigma * B_S1_S2 * sqrt((1.0 - exp(-2.0 * (double)a * S1)) / (2.0 * (double)a));
    double h_bm = log((double)P0_S2 / ((double)K * (double)P0_S1)) / sigma_P + 0.5 * sigma_P;
    auto norm_cdf = [](double x) { return 0.5 * erfc(-x / sqrt(2.0)); };
    auto norm_pdf = [](double x) { return exp(-0.5 * x * x) / sqrt(2.0 * M_PI); };
    double zbc_exact = (double)P0_S2 * norm_cdf(h_bm) - (double)K * (double)P0_S1 * norm_cdf(h_bm - sigma_P);
    double sens_exact = (double)P0_S2 * norm_pdf(h_bm) * (sigma_P / (double)sigma);
    double zbc_lb = fmax((double)P0_S2 - (double)K * (double)P0_S1, 0.0);

    printf("\n=== Bilan Q2.b & Q3 ===\n");
    printf("ZBC analytique (Brigo-Mercurio)      : %f (err = %e)\n", zbc_exact, fabs((double)sum - zbc_exact));
    printf("d_sigma ZBC analytique               : %f (err = %e)\n", sens_exact, fabs((double)sens_mc - sens_exact));
    int failed_q23 = 0;
    if ((double)sum < zbc_lb - 1e-4)
    {
        printf("ECHEC borne d'arbitrage ZBC\n");
        failed_q23++;
    }
    if (fabs((double)sum - zbc_exact) > fmax(1e-3, 2.0 * ci_error))
    {
        printf("ECHEC Q2.b ZBC vs analytique\n");
        failed_q23++;
    }
    if (fabsf(sens_mc - sens_fd) > 1e-3f)
    {
        printf("ECHEC Q3 MC vs differences finies\n");
        failed_q23++;
    }
    if (fabs((double)sens_mc - sens_exact) > fmax(5e-3, 2.0 * sens_ci_error))
    {
        printf("ECHEC Q3 d_sigma ZBC vs analytique\n");
        failed_q23++;
    }
    if (failed_q23 == 0)
        printf("Tous les tests Q2.b & Q3 passent.\n");
    else
        printf("%d test(s) Q2.b & Q3 en echec.\n", failed_q23);

    cudaFree(dev_sum);
    cudaFree(dev_sum2);
    cudaFree(devStates);

    return 0;
}
