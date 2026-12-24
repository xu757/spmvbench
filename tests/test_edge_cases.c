/*
 * Edge-case tests for every SpMV kernel and L4 format conversion.
 *
 * Complements tests/test_kernels.c (hand-computed golden values): here the
 * goal is robustness on degenerate and boundary inputs:
 *   - empty matrices (n = 0, and nnz = 0), 1x1 single nonzero
 *   - row lengths 0..20 to hit every unroll / vector tail (1..7, 8, 9..)
 *   - extreme load imbalance for the OpenMP nnz split (all nnz in one row)
 *   - duplicate and out-of-order column indices (CSR allows duplicates)
 *   - tall/narrow and short/wide aspect ratios
 *   - partial BCSR block rows / columns on both sides
 *   - SELL tail slices for n not a multiple of C, C = 1 / 7 / 32 / 64
 *   - ELL / SELL padded-size guard (returns -2 without allocating)
 *   - invalid CSR invariants rejected by csr_check, invalid block sizes
 *
 * Every "y" buffer is pre-filled with a 1e300 sentinel before each kernel so
 * that a row left unwritten shows up as a huge error instead of passing on
 * stale zeros.
 */
#include "csr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
static int g_checked = 0;

static void report(const char *name, int ok)
{
    printf("edge/%-16s %s\n", name, ok ? "ok" : "FAIL");
    ++g_checked;
    if (!ok) {
        ++g_fail;
    }
}

static void reset_sentinel(double *y, int64_t n)
{
    for (int64_t i = 0; i < n; ++i) {
        y[i] = 1e300;
    }
}

static int err_ok(const double *y, const double *ref, int64_t n)
{
    return csr_rel_err(y, ref, n) <= 1e-12;
}

/*
 * Run L1, L2, L3 (various thread counts) and ELL / SELL(C in {1,7,32,64}) /
 * BCSR({4x4, 3x2, 1x1, 2x5}) on A and compare each with L0.
 */
static int check_all(const csr_t *A, const char *tag)
{
    const int64_t n = A->n, m = A->m;
    const size_t xn = (size_t)(m > 0 ? m : 1);
    const size_t yn = (size_t)(n > 0 ? n : 1);
    double *x = (double *)malloc(xn * sizeof(double));
    double *yref = (double *)malloc(yn * sizeof(double));
    double *y = (double *)malloc(yn * sizeof(double));
    if (!x || !yref || !y) {
        free(x); free(yref); free(y);
        printf("edge/%-14s OOM\n", tag);
        ++g_fail;
        return 0;
    }
    csr_fill_x(m, x);
    csr_spmv_l0(A, x, yref);

    int ok = 1;

    reset_sentinel(y, n);
    csr_spmv_l1(A, x, y);
    ok &= err_ok(y, yref, n);

    reset_sentinel(y, n);
    csr_spmv_l2(A, x, y);
    ok &= err_ok(y, yref, n);

    const int threads[] = {1, 2, 3, 5, 7, 16};
    for (size_t t = 0; t < sizeof(threads) / sizeof(threads[0]); ++t) {
        reset_sentinel(y, n);
        csr_spmv_l3(A, x, y, threads[t]);
        ok &= err_ok(y, yref, n);
    }
    reset_sentinel(y, n);
    csr_spmv_l3(A, x, y, 0);
    ok &= err_ok(y, yref, n);

    ell_t E;
    reset_sentinel(y, n);
    if (csr_to_ell(A, &E) != 0) {
        ok = 0;
    } else {
        ell_spmv(&E, x, y);
        if (E.stored != E.n * E.max_len) {
            ok = 0;
        }
        ok &= err_ok(y, yref, n);
        ell_free(&E);
    }

    const int chunks[] = {1, 7, 32, 64};
    for (size_t c = 0; c < sizeof(chunks) / sizeof(chunks[0]); ++c) {
        sell_t S;
        reset_sentinel(y, n);
        if (csr_to_sell(A, chunks[c], &S) != 0) {
            ok = 0;
            continue;
        }
        sell_spmv(&S, x, y);
        if (n > 0 && S.stored != S.slice_off[S.n_slices]) {
            ok = 0;
        }
        if (n == 0 && S.stored != 0) {
            ok = 0;
        }
        ok &= err_ok(y, yref, n);
        sell_free(&S);
    }

    const int blocks[][2] = {{4, 4}, {3, 2}, {1, 1}, {2, 5}};
    for (size_t b = 0; b < sizeof(blocks) / sizeof(blocks[0]); ++b) {
        bcsr_t B;
        reset_sentinel(y, n);
        if (csr_to_bcsr(A, blocks[b][0], blocks[b][1], &B) != 0) {
            ok = 0;
            continue;
        }
        bcsr_spmv(&B, x, y);
        ok &= err_ok(y, yref, n);
        bcsr_free(&B);
    }

    free(x); free(yref); free(y);
    report(tag, ok);
    return ok;
}

static void test_empty(void)
{
    csr_t A;
    int ok = (csr_alloc(&A, 0, 0, 0) == 0) && (csr_check(&A) == 0);
    ok &= check_all(&A, "empty_0x0");

    bcsr_t B;
    ok &= (csr_to_bcsr(&A, 0, 4, &B) == -1);
    ok &= (csr_to_bcsr(&A, 4, 65, &B) == -1);
    ok &= (csr_to_bcsr(&A, 65, 4, &B) == -1);
    sell_t S;
    ok &= (csr_to_sell(&A, 0, &S) == 0) && (S.C == 1);
    sell_free(&S);
    csr_free(&A);
    report("empty_api", ok);
}

static void test_zero_nnz(void)
{
    csr_t A;
    int ok = (csr_alloc(&A, 5, 7, 0) == 0) && (csr_check(&A) == 0);
    /* rowptr is zeroed by csr_alloc: every row is empty */
    ok &= check_all(&A, "zero_nnz_5x7");

    ell_t E;
    ok &= (csr_to_ell(&A, &E) == 0) && (E.stored == 0) && (E.max_len == 0) &&
          (E.n == 5) && (E.m == 7);
    ell_free(&E);
    bcsr_t B;
    ok &= (csr_to_bcsr(&A, 4, 4, &B) == 0) && (B.nblocks == 0) &&
          (B.nb_rows == 2) && (B.nb_cols == 2) && (B.browptr[1] == 0) &&
          (B.browptr[2] == 0);
    bcsr_free(&B);
    sell_t S;
    ok &= (csr_to_sell(&A, 32, &S) == 0) && (S.stored == 0) && (S.n_slices == 1);
    sell_free(&S);
    csr_free(&A);
    report("zero_fmt", ok);
}

static void test_single(void)
{
    csr_t A;
    int ok = (csr_alloc(&A, 1, 1, 1) == 0);
    A.rowptr[0] = 0;
    A.rowptr[1] = 1;
    A.colidx[0] = 0;
    A.val[0] = 2.5;
    ok &= (csr_check(&A) == 0);
    const double x[1] = {4.0};
    double y[1] = {0.0};
    csr_spmv_l0(&A, x, y);
    ok &= (fabs(y[0] - 10.0) <= 1e-12); /* 2.5 * 4 */
    ok &= check_all(&A, "single_1x1");
    csr_free(&A);
    report("single_hand", ok);
}

/* Rows of length 0,1,2,...,20 -> covers every unroll and vector tail. */
static void test_row_lengths(void)
{
    const int64_t n = 21, m = 64;
    int64_t nnz = 0;
    for (int64_t i = 0; i < n; ++i) {
        nnz += i;
    }
    csr_t A;
    int ok = (csr_alloc(&A, n, m, nnz) == 0);
    int64_t k = 0;
    A.rowptr[0] = 0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < i; ++j) {
            A.colidx[k] = (int32_t)((i * 3 + j) % m);
            A.val[k] = 1.0 + 0.25 * (double)((i + j) % 9);
            ++k;
        }
        A.rowptr[i + 1] = k;
    }
    ok &= (csr_check(&A) == 0);
    ok &= check_all(&A, "rowlen_0to20");
    csr_free(&A);
    report("rowlen_build", ok);
}

/* All nonzeros packed into the first or last row: worst imbalance for L3. */
static void test_skew(int at_end)
{
    const int64_t n = 64, m = 64, nnz = 64;
    csr_t A;
    int ok = (csr_alloc(&A, n, m, nnz) == 0);
    for (int64_t i = 0; i <= n; ++i) {
        if (at_end) {
            A.rowptr[i] = (i <= n - 1) ? 0 : nnz;
        } else {
            A.rowptr[i] = (i == 0) ? 0 : nnz;
        }
    }
    for (int64_t j = 0; j < nnz; ++j) {
        A.colidx[j] = (int32_t)((j * 17 + 5) % m); /* permutation of columns */
        A.val[j] = 1.0 + 0.5 * (double)(j % 5);
    }
    ok &= (csr_check(&A) == 0);
    ok &= check_all(&A, at_end ? "skew_last_row" : "skew_first_row");
    csr_free(&A);
    report(at_end ? "skew_last_build" : "skew_first_build", ok);
}

/* Duplicate column indices and descending column order in a row. */
static void test_duplicates(void)
{
    csr_t A;
    int ok = (csr_alloc(&A, 4, 6, 7) == 0);
    const int64_t rp[5] = {0, 3, 6, 6, 7};
    const int32_t ci[7] = {5, 2, 5, 0, 0, 0, 3};
    const double vv[7] = {1.0, 2.0, 3.0, 1.5, -0.5, 2.0, 4.0};
    memcpy(A.rowptr, rp, sizeof(rp));
    memcpy(A.colidx, ci, sizeof(ci));
    memcpy(A.val, vv, sizeof(vv));
    ok &= (csr_check(&A) == 0);

    double x[6];
    csr_fill_x(6, x); /* x0=1, x1=1.001, ..., x5=1.005 */
    const double golden[4] = {
        1.0 * x[5] + 2.0 * x[2] + 3.0 * x[5], /* y0 = 6.024 */
        3.0 * x[0],                           /* y1 = 3.0   */
        0.0,                                  /* y2 = 0     */
        4.0 * x[3],                           /* y3 = 4.012 */
    };
    double y0[4] = {0};
    csr_spmv_l0(&A, x, y0);
    ok &= err_ok(y0, golden, 4);
    ok &= check_all(&A, "duplicates");
    csr_free(&A);
    report("duplicates_golden", ok);
}

/* 1 x 2000 (single long row) and 2000 x 1 (many short rows, sparse). */
static void test_aspect(void)
{
    {
        const int64_t n = 1, m = 2000, nnz = 2000;
        csr_t A;
        int ok = (csr_alloc(&A, n, m, nnz) == 0);
        A.rowptr[0] = 0;
        A.rowptr[1] = nnz;
        for (int64_t j = 0; j < nnz; ++j) {
            A.colidx[j] = (int32_t)j;
            A.val[j] = 1.0 + 0.5 * (double)(j % 7);
        }
        ok &= (csr_check(&A) == 0);
        ok &= check_all(&A, "wide_1x2000");
        csr_free(&A);
        report("wide_build", ok);
    }
    {
        const int64_t n = 2000, m = 1;
        int64_t nnz = 0;
        for (int64_t i = 0; i < n; ++i) {
            nnz += (i % 3 == 0) ? 1 : 0;
        }
        csr_t A;
        int ok = (csr_alloc(&A, n, m, nnz) == 0);
        A.rowptr[0] = 0;
        int64_t k = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (i % 3 == 0) {
                A.colidx[k] = 0;
                A.val[k] = 1.0 + 0.25 * (double)(i % 11);
                ++k;
            }
            A.rowptr[i + 1] = k;
        }
        ok &= (csr_check(&A) == 0);
        ok &= check_all(&A, "tall_2000x1");
        csr_free(&A);
        report("tall_build", ok);
    }
}

/* 5 x 6 matrix touching both last partial block row and partial block col. */
static void test_boundary_blocks(void)
{
    csr_t A;
    int ok = (csr_alloc(&A, 5, 6, 6) == 0);
    const int64_t rp[6] = {0, 3, 3, 3, 4, 6};
    const int32_t ci[6] = {0, 3, 5, 4, 3, 5};
    const double vv[6] = {1.0, -2.0, 0.5, 3.0, 4.0, -1.5};
    memcpy(A.rowptr, rp, sizeof(rp));
    memcpy(A.colidx, ci, sizeof(ci));
    memcpy(A.val, vv, sizeof(vv));
    ok &= (csr_check(&A) == 0);
    ok &= check_all(&A, "blocks_5x6");
    csr_free(&A);
    report("blocks_build", ok);
}

/* 33 rows -> SELL slice tail of 1 row for C=32, and odd slices for C=7. */
static void test_sell_tail(void)
{
    const int64_t n = 33, m = 40;
    int64_t nnz = 0;
    for (int64_t i = 0; i < n; ++i) {
        nnz += (i % 5 == 0) ? 0 : (i % 7 + 1);
    }
    csr_t A;
    int ok = (csr_alloc(&A, n, m, nnz) == 0);
    A.rowptr[0] = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = (i % 5 == 0) ? 0 : (i % 7 + 1);
        for (int64_t j = 0; j < len; ++j) {
            A.colidx[k] = (int32_t)((i * 11 + j * 3) % m);
            A.val[k] = 0.125 * (double)(1 + (i + j) % 15);
            ++k;
        }
        A.rowptr[i + 1] = k;
    }
    ok &= (csr_check(&A) == 0);
    ok &= check_all(&A, "sell_tail_33");
    csr_free(&A);
    report("sell_tail_build", ok);
}

/*
 * Padded-size guards: 128000 rows, one 1000-nnz row per 32-row SELL slice.
 *   ELL: n * max_len = 128e6 > 120e6  -> -2
 *   SELL: 4000 slices * 1000 * 32 = 128e6 > 120e6 -> -2
 * Both must fail BEFORE allocating the padded arrays.
 */
static void test_padded_limits(void)
{
    const int64_t n = 128000, m = 5000, slices = n / 32, per = 1000;
    const int64_t nnz = slices * per; /* 4,000,000 */
    csr_t A;
    int ok = (csr_alloc(&A, n, m, nnz) == 0);
    A.rowptr[0] = 0;
    for (int64_t i = 0; i < n; ++i) {
        A.rowptr[i + 1] = A.rowptr[i] + ((i % 32 == 0) ? per : 0);
    }
    int64_t k = 0;
    for (int64_t s = 0; s < slices; ++s) {
        const int64_t base = (s * 7) % m;
        for (int64_t j = 0; j < per; ++j) {
            A.colidx[k] = (int32_t)((base + j) % m);
            A.val[k] = 1.0;
            ++k;
        }
    }
    ok &= (csr_check(&A) == 0) && (A.rowptr[n] == nnz);

    ell_t E;
    int rc_e = csr_to_ell(&A, &E);
    ok &= (rc_e == -2);
    if (rc_e == 0) {
        ell_free(&E);
    }
    sell_t S;
    int rc_s = csr_to_sell(&A, 32, &S);
    ok &= (rc_s == -2);
    if (rc_s == 0) {
        sell_free(&S);
    }
    csr_free(&A);
    report("padded_limits", ok);
}

/* csr_check must reject malformed CSR structures. */
static void test_invalid_csr(void)
{
    csr_t A;
    int ok = (csr_alloc(&A, 3, 2, 2) == 0);
    const int64_t rp[4] = {0, 1, 2, 2};
    const int32_t ci[2] = {0, 1};
    const double vv[2] = {1.0, 2.0};
    memcpy(A.rowptr, rp, sizeof(rp));
    memcpy(A.colidx, ci, sizeof(ci));
    memcpy(A.val, vv, sizeof(vv));
    ok &= (csr_check(&A) == 0);

    csr_t bad;
    ok &= (csr_alloc(&bad, 3, 2, 2) == 0);
    memcpy(bad.rowptr, rp, sizeof(rp));
    memcpy(bad.colidx, ci, sizeof(ci));
    memcpy(bad.val, vv, sizeof(vv));

    bad.rowptr[0] = 1;
    ok &= (csr_check(&bad) == -2); /* rowptr[0] != 0 */
    bad.rowptr[0] = 0;
    bad.rowptr[3] = 1;
    ok &= (csr_check(&bad) == -2); /* rowptr[n] != nnz */
    bad.rowptr[3] = 2;
    bad.rowptr[2] = 0;
    ok &= (csr_check(&bad) == -3); /* decreasing rowptr: 1 > 0 */
    bad.rowptr[2] = 2;
    bad.colidx[1] = 2;
    ok &= (csr_check(&bad) == -4); /* column out of range */
    bad.colidx[1] = -1;
    ok &= (csr_check(&bad) == -4); /* negative column */

    csr_t neg;
    ok &= (csr_alloc(&neg, -1, 2, 0) == -1);
    csr_free(&bad);
    csr_free(&A);
    report("invalid_csr", ok);
}

int main(void)
{
    test_empty();
    test_zero_nnz();
    test_single();
    test_row_lengths();
    test_skew(1);
    test_skew(0);
    test_duplicates();
    test_aspect();
    test_boundary_blocks();
    test_sell_tail();
    test_padded_limits();
    test_invalid_csr();

    printf("%d checks, %d failed: %s\n", g_checked, g_fail,
           g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
