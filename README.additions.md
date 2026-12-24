# 本 fork 相对上游的改动说明（工作稿，持续更新）

上游：`jamtrott/spmvbench`（GPL-3.0-or-later）。
本 fork 在保留上游 `csrspmv`/`ellspmv` 不变的前提下，新增一套可控的 CSR SpMV 实验内核与测量入口，用于课程设计「SpMV / CSR 体系结构优化」。

## 1. 构建

依赖：GCC（支持 C11、OpenMP、AVX2/FMA）。Windows 上用 WinLibs MinGW-w64，Linux 用系统 GCC 即可。

```bash
make            # 上游 csrspmv/ellspmv + tools/spmv_driver + tests/test_kernels
make check      # 跑单元测试 + test.mtx 冒烟
make clean
```

- `win_compat.h`：仅 `_WIN32` 生效，提供 `sysconf(_SC_LINE_MAX)` 桩，使上游代码可在 MinGW 下编译；在 Linux 上是空头文件。
- 上游目标使用 `UP_CFLAGS = -O2 -g -Wall -fopenmp`；我方内核按翻译单元分别指定编译参数，见下。

## 2. 分层与编译参数（消融实验的基础）

| 层级 | 文件 | 编译参数 | 实现要点 |
|---|---|---|---|
| L0 基线 | `src/csr_baseline.c` | `-O2` | 教科书式标量循环，固定为加速比基准 |
| L1 标量调优 | `src/spmv_l1.c` | `-O3 -march=native -funroll-loops` | `restrict`、4 路独立累加器展开、行尾标量处理 |
| L2 SIMD | `src/spmv_l2.c` | `-O3 -march=native -mavx2 -mfma` | `_mm256_i32gather_pd` 收集 x、`_mm256_fmadd_pd` 乘加，2 个向量累加器，8 元素展开；未启用 AVX2 时退回 L1 |
| L3 多核 | `src/spmv_l3.c` | `-O3 -march=native -funroll-loops -fopenmp` | 按 nnz 前缀和在 `rowptr` 上二分切分行区间，各线程近等计算量；行内核同 L1 |

每个内核一个 `.c`，把编译参数差异隔离在翻译单元级别，避免 `-O3/-march=native` 污染 L0 基线。

## 3. 数据与接口约定

- 矩阵输入：Matrix Market `matrix coordinate real general`（`.mtx`，1-based，非对称）。
- 向量：`x[j] = 1.0 + 0.001 * (j % 977)`，不落盘，由驱动生成。
- 逐元素校验：以 L0 结果为参考，`max_rel_err = max|y-ref| / max(1, max|ref|)`，门限 `1e-12`。
- 输出：`tools/spmv_driver` 每行打印一个 JSON 对象（字段：matrix_id, config, threads, n, m, nnz, warmup, repeat, bytes_moved, median_ms, p95_ms, std_rel_pct, gflops, bw_gbs, max_rel_err, convert_ms, fill_ratio_pct, status）。

```bash
./tools/spmv_driver --mtx <file.mtx> --config L0|L1|L2|L3 \
                    [--threads N] [--warmup 5] [--repeat 30] [--id NAME]
```

`bytes_moved = 12*nnz + 8*(n+1) + 8*m + 8*n`（A 的 val+colidx、rowptr、x、y）。
`gflops = 2*nnz / median_ms`；`bw_gbs = bytes_moved / median_ms`。L3 的 `threads=0` 表示使用 OpenMP 默认线程数（输出实际线程数）。

## 4. 当前状态

- [x] L0–L3 内核、驱动、单元测试、`make check` 通过
- [x] 上游程序在 MinGW 下可编译运行
- [ ] L4（ELL / SELL-C / BCSR 格式与转换）
- [ ] 正式矩阵 M1–M5 与全网格测量（由角色 B 的脚本产出）
- [ ] Roofline / 图表 / 报告
