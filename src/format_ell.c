#include "csr.h"

#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* Hard cap on padded slots so a very irregular matrix cannot exhaust RAM. */
#define ELL_MAX_STORED 120000000LL /* ~1.44 GB for colidx + val */

void ell_free(ell_t *E)
{
    if (!E) {
        return;
    }
    free(E->colidx);
    free(E->val);
    memset(E, 0, sizeof(*E));
}

int csr_to_ell(const csr_t *A, ell_t *E)
{
    memset(E, 0, sizeof(*E));
    const int64_t n = A->n, m = A->m;

    int64_t max_len = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = A->rowptr[i + 1] - A->rowptr[i];
        if (len > max_len) {
            max_len = len;
        }
    }
    E->n = n;
    E->m = m;
    E->max_len = max_len;
    if (n <= 0 || max_len <= 0) {
        return 0;
    }
    if (max_len > ELL_MAX_STORED / n) {
        return -2;
    }
    const int64_t stored = n * max_len;
    E->colidx = (int32_t *)calloc((size_t)stored, sizeof(int32_t));
    E->val = (double *)calloc((size_t)stored, sizeof(double));
    if (!E->colidx || !E->val) {
        ell_free(E);
        return -1;
    }
    E->stored = stored;

    for (int64_t i = 0; i < n; ++i) {
        const int64_t s = A->rowptr[i], e = A->rowptr[i + 1];
        for (int64_t k = s; k < e; ++k) {
            const int64_t j = k - s;
            E->colidx[j * n + i] = A->colidx[k];
            E->val[j * n + i] = A->val[k];
        }
    }
    return 0;
}

/*
 * ELL SpMV: sweep slot j = 0..max_len-1 over all rows. For a fixed j, both
 * val and colidx are contiguous in i, so the inner loop is vectorised over
 * rows with an AVX2 gather of x[colidx] and a fused multiply-add into y.
 */
void ell_spmv(const ell_t *restrict E, const double *restrict x, double *restrict y)
{
    const int64_t n = E->n;
    if (n <= 0) {
        return;
    }
    memset(y, 0, (size_t)n * sizeof(double));
    for (int64_t j = 0; j < E->max_len; ++j) {
        const int32_t *restrict c = E->colidx + j * n;
        const double *restrict v = E->val + j * n;
        int64_t i = 0;
#if defined(__AVX2__)
        for (; i + 3 < n; i += 4) {
            __m128i ci = _mm_loadu_si128((const __m128i *)(c + i));
            __m256d xv = _mm256_i32gather_pd(x, ci, 8);
            __m256d vv = _mm256_loadu_pd(v + i);
            __m256d yv = _mm256_loadu_pd(y + i);
            yv = _mm256_fmadd_pd(vv, xv, yv);
            _mm256_storeu_pd(y + i, yv);
        }
#endif
        for (; i < n; ++i) {
            y[i] += v[i] * x[c[i]];
        }
    }
}
