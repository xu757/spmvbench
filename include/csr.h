#ifndef CSR_H
#define CSR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compressed sparse row matrix, square-agnostic (n rows, m columns). */
typedef struct {
    int64_t n;        /* rows */
    int64_t m;        /* columns */
    int64_t nnz;      /* stored nonzeros */
    int64_t *rowptr;  /* n+1 entries: row i owns [rowptr[i], rowptr[i+1]) */
    int32_t *colidx;  /* nnz entries: column index of each nonzero */
    double  *val;     /* nnz entries: value of each nonzero */
} csr_t;

/* Allocate an empty CSR shell (arrays zeroed). Returns 0 on success. */
int  csr_alloc(csr_t *A, int64_t n, int64_t m, int64_t nnz);
void csr_free(csr_t *A);

/* Validate invariants (rowptr monotonic, 0..nnz, colidx in range). 0 = ok. */
int  csr_check(const csr_t *A);

/* Read a Matrix Market "matrix coordinate real general" file into CSR.
 * Returns 0 on success; on failure writes a message into err. */
int  csr_from_mtx(csr_t *A, const char *path, char *err, size_t errsz);

/* Deterministic x used by every benchmark: x[j] = 1 + 0.001 * (j % 977). */
void csr_fill_x(int64_t m, double *x);

/*
 * Kernels, all computing y = A * x (y is overwritten).
 *   L0: baseline scalar loop, compiled -O2 only.
 *   L1: tuned scalar (4-way accumulator unroll), -O3 -march=native.
 *   L2: AVX2/FMA gather kernel (falls back to L1 if not compiled with AVX2).
 *   L3: L1 kernel across threads, row ranges balanced by nnz prefix.
 */
void csr_spmv_l0(const csr_t *A, const double *x, double *y);
void csr_spmv_l1(const csr_t *A, const double *x, double *y);
void csr_spmv_l2(const csr_t *A, const double *x, double *y);
void csr_spmv_l3(const csr_t *A, const double *x, double *y, int threads);

/* Max OpenMP threads available to csr_spmv_l3 when threads <= 0. */
int    csr_omp_max_threads(void);

/* ------------------------------------------------------------------------
 * L4: alternative storage formats (single-threaded kernels, same y = A*x).
 * These conversions preserve the matrix exactly; padding entries are zero.
 * ---------------------------------------------------------------------- */

/*
 * ELL: padded column-major rows. Entry (i, j) for row i, slot j (0 <= j <
 * max_len) lives at index j*n + i, so all rows' j-th entries are contiguous.
 */
typedef struct {
    int64_t n, m;
    int64_t max_len;   /* slots per row (max row length) */
    int64_t stored;    /* n * max_len, including zero padding */
    int32_t *colidx;   /* stored entries: column (0 for padding) */
    double  *val;      /* stored entries: value (0.0 for padding) */
} ell_t;

/* Returns 0 ok, -1 out of memory, -2 padded size exceeds memory limit. */
int  csr_to_ell(const csr_t *A, ell_t *E);
void ell_free(ell_t *E);
void ell_spmv(const ell_t *E, const double *x, double *y);

/*
 * SELL-C: rows grouped into slices of C rows (default C = 32); each slice is
 * padded to its own longest row. Layout: [slice][slot j][row in slice c],
 * i.e. index slice_off[s] + j*C + c.
 */
typedef struct {
    int64_t n, m;
    int     C;           /* rows per slice */
    int64_t n_slices;
    int64_t stored;      /* total slots incl. padding and padded tail rows */
    int32_t *slice_len;  /* n_slices: max row length inside each slice */
    int64_t *slice_off;  /* n_slices + 1: start offset of each slice */
    int32_t *colidx;     /* stored entries */
    double  *val;        /* stored entries */
} sell_t;

/* Returns 0 ok, -1 out of memory, -2 padded size exceeds memory limit. */
int  csr_to_sell(const csr_t *A, int C, sell_t *S);
void sell_free(sell_t *S);
void sell_spmv(const sell_t *S, const double *x, double *y);

#define SELL_DEFAULT_CHUNK 32

/*
 * BCSR: R x C dense blocks (default 4x4). Only blocks containing at least one
 * nonzero are stored. Within a block values are column-major:
 * val[k*R*C + c*R + r] = A[(block_row*R + r), (bcolidx[k]*C + c)].
 */
typedef struct {
    int64_t n, m;
    int64_t nb_rows, nb_cols;  /* ceil(n/R), ceil(m/C) */
    int64_t nblocks;           /* stored blocks (non-empty only) */
    int     R, C;
    int64_t *browptr;          /* nb_rows + 1 block-row offsets */
    int32_t *bcolidx;          /* nblocks block column indices */
    double  *val;              /* nblocks * R * C doubles */
} bcsr_t;

/* Returns 0 ok, -1 out of memory or invalid block size. */
int  csr_to_bcsr(const csr_t *A, int R, int C, bcsr_t *B);
void bcsr_free(bcsr_t *B);
void bcsr_spmv(const bcsr_t *B, const double *x, double *y);

/* max_i |y[i]-ref[i]| / max(1, max_i |ref[i]|) */
double csr_rel_err(const double *y, const double *ref, int64_t n);

#ifdef __cplusplus
}
#endif

#endif /* CSR_H */
