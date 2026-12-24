#include "csr.h"

#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* Hard cap on padded slots so a very irregular matrix cannot exhaust RAM. */
#define SELL_MAX_STORED 120000000LL

void sell_free(sell_t *S)
{
    if (!S) {
        return;
    }
    free(S->slice_len);
    free(S->slice_off);
    free(S->colidx);
    free(S->val);
    memset(S, 0, sizeof(*S));
}

int csr_to_sell(const csr_t *A, int C, sell_t *S)
{
    memset(S, 0, sizeof(*S));
    const int64_t n = A->n, m = A->m;
    if (C < 1) {
        C = 1;
    }
    S->n = n;
    S->m = m;
    S->C = C;
    if (n <= 0) {
        return 0;
    }
    const int64_t n_slices = (n + C - 1) / C;
    S->n_slices = n_slices;
    S->slice_len = (int32_t *)calloc((size_t)n_slices, sizeof(int32_t));
    S->slice_off = (int64_t *)calloc((size_t)n_slices + 1, sizeof(int64_t));
    if (!S->slice_len || !S->slice_off) {
        sell_free(S);
        return -1;
    }

    for (int64_t s = 0; s < n_slices; ++s) {
        const int64_t r0 = s * (int64_t)C;
        int64_t r1 = r0 + C;
        if (r1 > n) {
            r1 = n;
        }
        int64_t len = 0;
        for (int64_t i = r0; i < r1; ++i) {
            const int64_t l = A->rowptr[i + 1] - A->rowptr[i];
            if (l > len) {
                len = l;
            }
        }
        if (len > 0x7fffffffLL) {
            sell_free(S);
            return -1;
        }
        S->slice_len[s] = (int32_t)len;
        const int64_t slots = len * (int64_t)C;
        if (slots > SELL_MAX_STORED - S->slice_off[s]) {
            sell_free(S);
            return -2;
        }
        S->slice_off[s + 1] = S->slice_off[s] + slots;
    }

    const int64_t stored = S->slice_off[n_slices];
    if (stored > 0) {
        S->colidx = (int32_t *)calloc((size_t)stored, sizeof(int32_t));
        S->val = (double *)calloc((size_t)stored, sizeof(double));
        if (!S->colidx || !S->val) {
            sell_free(S);
            return -1;
        }
    }
    S->stored = stored;

    for (int64_t s = 0; s < n_slices; ++s) {
        const int64_t r0 = s * (int64_t)C;
        int64_t r1 = r0 + C;
        if (r1 > n) {
            r1 = n;
        }
        const int64_t off = S->slice_off[s];
        for (int64_t i = r0; i < r1; ++i) {
            const int64_t c = i - r0;
            const int64_t ks = A->rowptr[i], ke = A->rowptr[i + 1];
            for (int64_t k = ks; k < ke; ++k) {
                const int64_t j = k - ks;
                const int64_t pos = off + j * (int64_t)C + c;
                S->colidx[pos] = A->colidx[k];
                S->val[pos] = A->val[k];
            }
        }
    }
    return 0;
}

/*
 * SELL-C SpMV: for each slice and each slot j, the C entries are contiguous,
 * so AVX2 processes four rows of the slice at a time (gather x, FMA into y).
 * A final chunk shorter than C falls back to the scalar loop.
 */
void sell_spmv(const sell_t *restrict S, const double *restrict x, double *restrict y)
{
    const int64_t n = S->n;
    if (n <= 0) {
        return;
    }
    memset(y, 0, (size_t)n * sizeof(double));
    const int C = S->C;
    for (int64_t s = 0; s < S->n_slices; ++s) {
        const int64_t base = s * (int64_t)C;
        int64_t rows = n - base;
        if (rows > C) {
            rows = C;
        }
        double *restrict yp = y + base;
        const int64_t off = S->slice_off[s];
        const int64_t len = S->slice_len[s];
        for (int64_t j = 0; j < len; ++j) {
            const int32_t *restrict c = S->colidx + off + j * (int64_t)C;
            const double *restrict v = S->val + off + j * (int64_t)C;
            int64_t i = 0;
#if defined(__AVX2__)
            for (; i + 3 < rows; i += 4) {
                __m128i ci = _mm_loadu_si128((const __m128i *)(c + i));
                __m256d xv = _mm256_i32gather_pd(x, ci, 8);
                __m256d vv = _mm256_loadu_pd(v + i);
                __m256d yv = _mm256_loadu_pd(yp + i);
                yv = _mm256_fmadd_pd(vv, xv, yv);
                _mm256_storeu_pd(yp + i, yv);
            }
#endif
            for (; i < rows; ++i) {
                yp[i] += v[i] * x[c[i]];
            }
        }
    }
}
