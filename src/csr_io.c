#include "csr.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err, size_t errsz, const char *msg)
{
    if (err && errsz) {
        snprintf(err, errsz, "%s", msg);
    }
}

int csr_alloc(csr_t *A, int64_t n, int64_t m, int64_t nnz)
{
    memset(A, 0, sizeof(*A));
    if (n < 0 || m < 0 || nnz < 0) {
        return -1;
    }
    A->rowptr = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    A->colidx = (int32_t *)malloc((size_t)(nnz ? nnz : 1) * sizeof(int32_t));
    A->val = (double *)malloc((size_t)(nnz ? nnz : 1) * sizeof(double));
    if (!A->rowptr || !A->colidx || !A->val) {
        csr_free(A);
        return -1;
    }
    A->n = n;
    A->m = m;
    A->nnz = nnz;
    return 0;
}

void csr_free(csr_t *A)
{
    free(A->rowptr);
    free(A->colidx);
    free(A->val);
    memset(A, 0, sizeof(*A));
}

int csr_check(const csr_t *A)
{
    if (!A || A->n < 0 || A->m < 0 || A->nnz < 0) {
        return -1;
    }
    if (A->rowptr[0] != 0 || A->rowptr[A->n] != A->nnz) {
        return -2;
    }
    for (int64_t i = 0; i < A->n; ++i) {
        if (A->rowptr[i] > A->rowptr[i + 1]) {
            return -3;
        }
        for (int64_t k = A->rowptr[i]; k < A->rowptr[i + 1]; ++k) {
            if (A->colidx[k] < 0 || A->colidx[k] >= A->m) {
                return -4;
            }
        }
    }
    return 0;
}

/* Returns 1 and stores next non-blank, non-comment line; 0 on EOF. */
static int next_data_line(FILE *f, char *buf, size_t cap)
{
    while (fgets(buf, (int)cap, f)) {
        char *p = buf;
        while (*p && isspace((unsigned char)*p)) {
            ++p;
        }
        if (*p == '\0' || *p == '%') {
            continue;
        }
        return 1;
    }
    return 0;
}

int csr_from_mtx(csr_t *A, const char *path, char *err, size_t errsz)
{
    memset(A, 0, sizeof(*A));
    FILE *f = fopen(path, "r");
    if (!f) {
        set_err(err, errsz, "cannot open matrix file");
        return -1;
    }

    char line[2048];
    if (!fgets(line, sizeof(line), f)) {
        fclose(f);
        set_err(err, errsz, "empty matrix file");
        return -1;
    }

    char banner[32] = {0}, obj[32] = {0}, fmt[32] = {0}, field[32] = {0}, sym[32] = {0};
    int nf = 0;
    if (line[0] == '%' && line[1] == '%') {
        nf = sscanf(line + 2, "%31s %31s %31s %31s %31s", banner, obj, fmt, field, sym);
    }
    if (nf < 4 || strcmp(banner, "MatrixMarket") != 0 || strcmp(obj, "matrix") != 0 ||
        strcmp(fmt, "coordinate") != 0) {
        fclose(f);
        set_err(err, errsz, "not a MatrixMarket coordinate matrix file");
        return -1;
    }
    if (strcmp(field, "real") != 0 && strcmp(field, "double") != 0) {
        fclose(f);
        set_err(err, errsz, "only real/double matrices are supported");
        return -1;
    }
    if (nf >= 5 && strcmp(sym, "general") != 0) {
        fclose(f);
        set_err(err, errsz, "only general (non-symmetric) matrices are supported");
        return -1;
    }

    if (!next_data_line(f, line, sizeof(line))) {
        fclose(f);
        set_err(err, errsz, "missing size line");
        return -1;
    }
    long long nr = 0, nc = 0, nz = 0;
    if (sscanf(line, "%lld %lld %lld", &nr, &nc, &nz) != 3 || nr < 0 || nc < 0 || nz < 0) {
        fclose(f);
        set_err(err, errsz, "bad size line");
        return -1;
    }
    if (nz > 2000000000LL || nr > 2000000000LL || nc > 2000000000LL) {
        fclose(f);
        set_err(err, errsz, "matrix too large for 32-bit indices");
        return -1;
    }

    int32_t *ri = NULL, *ci = NULL;
    double *vv = NULL;
    ri = (int32_t *)malloc((size_t)(nz ? nz : 1) * sizeof(int32_t));
    ci = (int32_t *)malloc((size_t)(nz ? nz : 1) * sizeof(int32_t));
    vv = (double *)malloc((size_t)(nz ? nz : 1) * sizeof(double));
    if (!ri || !ci || !vv) {
        free(ri);
        free(ci);
        free(vv);
        fclose(f);
        set_err(err, errsz, "out of memory while reading triplets");
        return -1;
    }

    long long got = 0;
    while (got < nz) {
        if (!next_data_line(f, line, sizeof(line))) {
            break;
        }
        long long r = 0, c = 0;
        double v = 0.0;
        if (sscanf(line, "%lld %lld %lf", &r, &c, &v) != 3) {
            free(ri);
            free(ci);
            free(vv);
            fclose(f);
            set_err(err, errsz, "bad triplet line");
            return -1;
        }
        if (r < 1 || r > nr || c < 1 || c > nc) {
            free(ri);
            free(ci);
            free(vv);
            fclose(f);
            set_err(err, errsz, "triplet index out of range");
            return -1;
        }
        ri[got] = (int32_t)(r - 1);
        ci[got] = (int32_t)(c - 1);
        vv[got] = v;
        ++got;
    }
    fclose(f);
    if (got != nz) {
        free(ri);
        free(ci);
        free(vv);
        set_err(err, errsz, "fewer triplets than declared nnz");
        return -1;
    }

    if (csr_alloc(A, (int64_t)nr, (int64_t)nc, (int64_t)nz) != 0) {
        free(ri);
        free(ci);
        free(vv);
        set_err(err, errsz, "out of memory for CSR arrays");
        return -1;
    }

    int64_t *cur = (int64_t *)calloc((size_t)(A->n + 1), sizeof(int64_t));
    if (!cur) {
        csr_free(A);
        free(ri);
        free(ci);
        free(vv);
        set_err(err, errsz, "out of memory for row cursor");
        return -1;
    }
    for (long long k = 0; k < got; ++k) {
        A->rowptr[ri[k] + 1]++;
    }
    for (int64_t i = 0; i < A->n; ++i) {
        A->rowptr[i + 1] += A->rowptr[i];
    }
    memcpy(cur, A->rowptr, (size_t)(A->n + 1) * sizeof(int64_t));
    for (long long k = 0; k < got; ++k) {
        int64_t pos = cur[ri[k]]++;
        A->colidx[pos] = ci[k];
        A->val[pos] = vv[k];
    }
    free(cur);
    free(ri);
    free(ci);
    free(vv);
    return 0;
}

void csr_fill_x(int64_t m, double *x)
{
    for (int64_t j = 0; j < m; ++j) {
        x[j] = 1.0 + 0.001 * (double)(j % 977);
    }
}

double csr_rel_err(const double *y, const double *ref, int64_t n)
{
    double max_diff = 0.0, max_ref = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double d = fabs(y[i] - ref[i]);
        double a = fabs(ref[i]);
        if (d > max_diff) {
            max_diff = d;
        }
        if (a > max_ref) {
            max_ref = a;
        }
    }
    if (max_ref < 1.0) {
        max_ref = 1.0;
    }
    return max_diff / max_ref;
}
