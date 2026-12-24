#include "csr.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t bc;  /* block column */
    int16_t r;   /* row inside block */
    int16_t c;   /* column inside block */
    double v;
} bcsr_entry_t;

static int cmp_entry(const void *pa, const void *pb)
{
    const bcsr_entry_t *a = (const bcsr_entry_t *)pa;
    const bcsr_entry_t *b = (const bcsr_entry_t *)pb;
    if (a->bc != b->bc) {
        return a->bc < b->bc ? -1 : 1;
    }
    if (a->r != b->r) {
        return a->r < b->r ? -1 : 1;
    }
    if (a->c != b->c) {
        return a->c < b->c ? -1 : 1;
    }
    return 0;
}

void bcsr_free(bcsr_t *B)
{
    if (!B) {
        return;
    }
    free(B->browptr);
    free(B->bcolidx);
    free(B->val);
    memset(B, 0, sizeof(*B));
}

int csr_to_bcsr(const csr_t *A, int R, int C, bcsr_t *B)
{
    memset(B, 0, sizeof(*B));
    if (R < 1 || C < 1 || R > 64 || C > 64) {
        return -1;
    }
    const int64_t n = A->n, m = A->m;
    B->n = n;
    B->m = m;
    B->R = R;
    B->C = C;
    if (n <= 0 || m <= 0) {
        return 0;
    }
    const int64_t nb_rows = (n + R - 1) / R;
    const int64_t nb_cols = (m + C - 1) / C;
    B->nb_rows = nb_rows;
    B->nb_cols = nb_cols;
    B->browptr = (int64_t *)calloc((size_t)nb_rows + 1, sizeof(int64_t));
    if (!B->browptr) {
        bcsr_free(B);
        return -1;
    }

    int64_t cap = A->nnz < 1024 ? (A->nnz > 0 ? A->nnz : 1) : 1024;
    B->bcolidx = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    B->val = (double *)malloc((size_t)cap * (size_t)R * (size_t)C * sizeof(double));
    if (!B->bcolidx || !B->val) {
        bcsr_free(B);
        return -1;
    }

    bcsr_entry_t *tmp = NULL;
    int64_t tmp_cap = 0;
    int64_t nblocks = 0;

    for (int64_t rb = 0; rb < nb_rows; ++rb) {
        const int64_t base = rb * (int64_t)R;
        int64_t rows = n - base;
        if (rows > R) {
            rows = R;
        }
        int64_t cnt = 0;
        for (int64_t r = 0; r < rows; ++r) {
            cnt += A->rowptr[base + r + 1] - A->rowptr[base + r];
        }
        if (cnt > tmp_cap) {
            bcsr_entry_t *nt = (bcsr_entry_t *)realloc(tmp, (size_t)cnt * sizeof(bcsr_entry_t));
            if (!nt) {
                free(tmp);
                bcsr_free(B);
                return -1;
            }
            tmp = nt;
            tmp_cap = cnt;
        }
        int64_t t = 0;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t ks = A->rowptr[base + r], ke = A->rowptr[base + r + 1];
            for (int64_t k = ks; k < ke; ++k) {
                const int32_t col = A->colidx[k];
                tmp[t].bc = col / C;
                tmp[t].r = (int16_t)r;
                tmp[t].c = (int16_t)(col % C);
                tmp[t].v = A->val[k];
                ++t;
            }
        }
        if (cnt > 1) {
            qsort(tmp, (size_t)cnt, sizeof(bcsr_entry_t), cmp_entry);
        }

        int64_t u = 0;
        while (u < cnt) {
            const int32_t bc = tmp[u].bc;
            if (nblocks == cap) {
                const int64_t ncap = cap * 2;
                int32_t *nc = (int32_t *)realloc(B->bcolidx, (size_t)ncap * sizeof(int32_t));
                if (nc) {
                    B->bcolidx = nc;
                }
                double *nv = (double *)realloc(B->val,
                                               (size_t)ncap * (size_t)R * (size_t)C * sizeof(double));
                if (!nc || !nv) {
                    if (nv) {
                        B->val = nv;
                    }
                    free(tmp);
                    bcsr_free(B);
                    return -1;
                }
                B->val = nv;
                cap = ncap;
            }
            B->bcolidx[nblocks] = bc;
            double *blk = B->val + nblocks * (int64_t)R * (int64_t)C;
            memset(blk, 0, (size_t)R * (size_t)C * sizeof(double));
            while (u < cnt && tmp[u].bc == bc) {
                /* += keeps duplicate (row, col) entries additive, matching CSR */
                blk[(int64_t)tmp[u].c * R + tmp[u].r] += tmp[u].v;
                ++u;
            }
            ++nblocks;
        }
        B->browptr[rb + 1] = nblocks;
    }

    free(tmp);
    B->nblocks = nblocks;
    return 0;
}

/*
 * BCSR SpMV. Values inside a block are column-major, so for a fixed block
 * column c the R row multipliers are contiguous and can be fused into R
 * row accumulators with one broadcast of x[col]. Fast path for R == 4 keeps
 * the four accumulators in registers.
 */
void bcsr_spmv(const bcsr_t *restrict B, const double *restrict x, double *restrict y)
{
    const int64_t n = B->n, m = B->m;
    if (n <= 0) {
        return;
    }
    memset(y, 0, (size_t)n * sizeof(double));
    const int R = B->R, C = B->C;
    const int64_t block = (int64_t)R * (int64_t)C;

    if (R == 4) {
        for (int64_t rb = 0; rb < B->nb_rows; ++rb) {
            const int64_t base = rb * 4;
            int64_t rows = n - base;
            if (rows > 4) {
                rows = 4;
            }
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int64_t k = B->browptr[rb]; k < B->browptr[rb + 1]; ++k) {
                const double *blk = B->val + k * block;
                const int64_t col0 = (int64_t)B->bcolidx[k] * (int64_t)C;
                for (int c = 0; c < C; ++c) {
                    const int64_t col = col0 + c;
                    if (col >= m) {
                        break;
                    }
                    const double xv = x[col];
                    const double *cp = blk + (int64_t)c * 4;
                    a0 += cp[0] * xv;
                    a1 += cp[1] * xv;
                    a2 += cp[2] * xv;
                    a3 += cp[3] * xv;
                }
            }
            y[base] = a0;
            if (rows > 1) {
                y[base + 1] = a1;
            }
            if (rows > 2) {
                y[base + 2] = a2;
            }
            if (rows > 3) {
                y[base + 3] = a3;
            }
        }
        return;
    }

    /* Generic block height. */
    for (int64_t rb = 0; rb < B->nb_rows; ++rb) {
        const int64_t base = rb * (int64_t)R;
        int64_t rows = n - base;
        if (rows > R) {
            rows = R;
        }
        for (int64_t k = B->browptr[rb]; k < B->browptr[rb + 1]; ++k) {
            const double *blk = B->val + k * block;
            const int64_t col0 = (int64_t)B->bcolidx[k] * (int64_t)C;
            for (int c = 0; c < C; ++c) {
                const int64_t col = col0 + c;
                if (col >= m) {
                    break;
                }
                const double xv = x[col];
                const double *cp = blk + (int64_t)c * R;
                for (int64_t r = 0; r < rows; ++r) {
                    y[base + r] += cp[r] * xv;
                }
            }
        }
    }
}
