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

/* max_i |y[i]-ref[i]| / max(1, max_i |ref[i]|) */
double csr_rel_err(const double *y, const double *ref, int64_t n);

#ifdef __cplusplus
}
#endif

#endif /* CSR_H */
