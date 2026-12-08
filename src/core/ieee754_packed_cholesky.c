/*
 * ieee754_packed_cholesky.c
 * =========================
 * Self-contained, auditable ISO C99 packed lower-triangular binary64 Cholesky
 * certification kernel for Zero-RH Stage-2 operator norm bounds.
 *
 * Compiled with:
 *   gcc -std=c99 -O3 -fno-fast-math -ffp-contract=off -frounding-math -shared -fPIC
 *
 * Properties:
 * 1. Zero closed-source BLAS/LAPACK (oneMKL) dependency and zero binary32 downgrade.
 * 2. Packed lower-triangular storage: n*(n+1)/2 IEEE-754 binary64 doubles
 *    (295.44 MiB at n = 8800, keeping total process VmHWM < 850 MiB).
 * 3. Verifies FE_TONEAREST and x86_64 MXCSR (RC=0, FTZ=0, DAZ=0) on the executing
 *    OS thread at entry.
 * 4. Deterministic 4-lane tree summation for j >= 8 (and plain sequential for j < 8)
 *    with #if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif: every inner-product term undergoes at most
 *    ceil(j/4) + 5 <= j + 1 <= n + 1 IEEE-754 roundings, strictly bounded by
 *    Higham's sequential factor gamma_{n+1} (Theorem 10.3, Higham 2002; Theorem 3.1,
 *    Jeannerod & Rump 2013).
 */

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static int verify_thread_ieee754_env(void) {
    if (fegetround() != FE_TONEAREST) {
        return -1;
    }
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t mxcsr = 0;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    /* Bits 13..14: rounding control (00 = nearest); bit 15: FTZ; bit 6: DAZ */
    if ((mxcsr & 0xE040U) != 0U) {
        return -2;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    /* Bits 22..23: RMode (00 = RN); bit 24: FZ; bit 19: FZ16 */
    if ((fpcr & 0x01C80000ULL) != 0ULL) {
        return -2;
    }
#else
#error "Unsupported CPU architecture for hardware FTZ/DAZ verification"
#endif
    return 0;
}

/*
 * Factorize symmetric matrix B stored in row-major packed lower triangle `ap`
 * (length n*(n+1)/2, entry (i, j) for 0 <= j <= i < n at ap[i*(i+1)/2 + j])
 * in-place into lower-triangular Cholesky factor L (B approx L * L^T).
 *
 * Return codes:
 *   0 : Success; writes *out_l_max = max_{i>=j} |L_{ij}| and
 *       *out_max_row_sum = fl(|| |L| |L|^T e ||_inf).
 *   1 : Matrix not safely SPD (non-positive radicand, NaN/Inf, or L_ii < min_piv).
 *  -1 : Host thread rounding mode is not FE_TONEAREST.
 *  -2 : x86_64 MXCSR has non-nearest rounding, FTZ, or DAZ enabled.
 *  -3 : Scratch allocation failure.
 */
int ieee754_packed_cholesky_certify(
    size_t n,
    double *ap,
    double min_piv,
    double *out_l_max,
    double *out_max_row_sum
) {
    int env_rc = verify_thread_ieee754_env();
    if (env_rc != 0) {
        return env_rc;
    }
    if (n == 0) {
        *out_l_max = 0.0;
        *out_max_row_sum = 0.0;
        return 0;
    }

    for (size_t i = 0; i < n; ++i) {
        double * const row_i = ap + (i * (i + 1)) / 2;

        for (size_t j = 0; j < i; ++j) {
            const double * const row_j = ap + (j * (j + 1)) / 2;
            double sum;
            if (j < 8) {
                sum = row_i[j];
                for (size_t k = 0; k < j; ++k) {
                    sum -= row_i[k] * row_j[k];
                }
            } else {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                size_t k = 0;
                for (; k + 4 <= j; k += 4) {
                    s0 += row_i[k]     * row_j[k];
                    s1 += row_i[k + 1] * row_j[k + 1];
                    s2 += row_i[k + 2] * row_j[k + 2];
                    s3 += row_i[k + 3] * row_j[k + 3];
                }
                double tail = 0.0;
                for (; k < j; ++k) {
                    tail += row_i[k] * row_j[k];
                }
                sum = row_i[j] - (((s0 + s1) + (s2 + s3)) + tail);
            }
            const double lij = sum / row_j[j];
            if (!isfinite(lij)) {
                return 1;
            }
            row_i[j] = lij;
        }

        double dsum;
        if (i < 8) {
            dsum = row_i[i];
            for (size_t k = 0; k < i; ++k) {
                const double lik = row_i[k];
                dsum -= lik * lik;
            }
        } else {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            size_t k = 0;
            for (; k + 4 <= i; k += 4) {
                s0 += row_i[k]     * row_i[k];
                s1 += row_i[k + 1] * row_i[k + 1];
                s2 += row_i[k + 2] * row_i[k + 2];
                s3 += row_i[k + 3] * row_i[k + 3];
            }
            double tail = 0.0;
            for (; k < i; ++k) {
                tail += row_i[k] * row_i[k];
            }
            dsum = row_i[i] - (((s0 + s1) + (s2 + s3)) + tail);
        }

        if (!(dsum > 0.0) || !isfinite(dsum)) {
            return 1;
        }
        const double lii = sqrt(dsum);
        if (!isfinite(lii) || lii < min_piv) {
            return 1;
        }
        row_i[i] = lii;
    }

    double *col_sums = (double *)calloc(n, sizeof(double));
    if (col_sums == NULL) {
        return -3;
    }

    double l_max = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double * const row_i = ap + (i * (i + 1)) / 2;
        for (size_t j = 0; j <= i; ++j) {
            const double a = fabs(row_i[j]);
            if (a > l_max) {
                l_max = a;
            }
            col_sums[j] += a;
        }
    }

    double max_row_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double * const row_i = ap + (i * (i + 1)) / 2;
        double rsum = 0.0;
        for (size_t j = 0; j <= i; ++j) {
            rsum += fabs(row_i[j]) * col_sums[j];
        }
        if (rsum > max_row_sum) {
            max_row_sum = rsum;
        }
    }

    free(col_sums);
    if (!isfinite(l_max) || !isfinite(max_row_sum)) {
        return 1;
    }
    *out_l_max = l_max;
    *out_max_row_sum = max_row_sum;
    return 0;
}
