#ifndef HULL_WHITE_H
#define HULL_WHITE_H

#include <curand_kernel.h>

// ---------------------------------------------------------------------------
// Host-only
// ---------------------------------------------------------------------------
double hostZeroCouponBondPrice(double sigma, double a, double T, int N);

double hostForwardRate(double sigma, double a, double T, int N);

float forwardRate(unsigned long long seed, curandState *state, float h, float sigma, float a, float t, float T, int N, int n);

// ---------------------------------------------------------------------------
// __device__
// ---------------------------------------------------------------------------
__device__ float average(float r, float a, float t, float s);

__device__ float uncertainty(float sigma, float a, float t, float s);

__device__ float shortRate(float r, float sigma, float a, float t, float s, float G);

// Analytical Hull-White zero-coupon bond helpers B(t, T), A(t, T), and P(t, T)
__device__ float bondB(float a, float t, float T);

__device__ float bondA(float sigma, float a, float t, float T, float P0_t, float P0_T, float f0_t);

__device__ float analyticalZeroCouponBond(float r_t, float sigma, float a, float t, float T, float P0_t, float P0_T, float f0_t);

// Sensitivity d_sigma r(t) induction helper and d_sigma P(t, T)
__device__ float dShortRate_dsigma(float dr, float sigma, float a, float t, float s, float G);

__device__ float dZeroCouponBond_dsigma(float P_t_T, float dr_t, float sigma, float a, float t, float T);

// Short-rate step with fixed market curve (adjusts theta for sigma != sigma0)
__device__ float shortRateFixedMarket(float r, float sigma, float sigma0, float a, float t, float s, float G);

__host__ __device__ float marketFitting(float t);

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__global__ void init_curand_state(unsigned long long seed, int n, curandState *state);

__global__ void zeroCouponBondPrice(curandState *state, float *sum, float sigma, float a, float t, float T, int N, int n);

__global__ void zeroCouponBondCurve_k(curandState *state, float *P_out, float r0, float sigma, float a,
                                      float dT, int M, int steps_per_grid, int n);

__global__ void recoverTheta(float *f, float *theta, float dT, float sigma, float a, int M);

// Monte Carlo kernel for European call option ZBC(S1, S2, K) on a zero-coupon bond
__global__ void zeroCouponBondCallPrice_k(curandState *devStates, float *sum_payoff, float *sum2_payoff,
                                          float r0, float sigma, float a,
                                          float S1, float S2, float K,
                                          float P0_S1, float P0_S2, float f0_S1,
                                          int N, int n);

// Monte Carlo kernel for ZBC(S1, S2, K) under fixed market curve (used for finite differences)
__global__ void zeroCouponBondCallPriceFixedMarket_k(curandState *devStates, float *sum_payoff,
                                                     float r0, float sigma, float sigma0, float a,
                                                     float S1, float S2, float K,
                                                     float P0_S1, float P0_S2, float f0_S1,
                                                     int N, int n);

// Monte Carlo kernel for pathwise sensitivity d_sigma ZBC(S1, S2, K)
__global__ void zeroCouponBondCallSensitivity_k(curandState *devStates, float *sum_sens, float *sum2_sens,
                                                float r0, float sigma, float a,
                                                float S1, float S2, float K,
                                                float P0_S1, float P0_S2, float f0_S1,
                                                int N, int n);

#endif
