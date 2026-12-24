# 上游仓库选定记录（角色 A，2026-12-24）

## 1. 结论

**选定 `jamtrott/spmvbench`**（https://github.com/jamtrott/spmvbench ，GPL-3.0，默认分支 `main`，基线提交以 fork 当时的远端 `main` 为准）。

- 我方核心仓库 = 该仓库的 fork（`xu757/spmvbench`）。
- 所有实验代码、脚本与结果以 commit 形式提交在 fork 中，最终向上游 `jamtrott/spmvbench` 发起 PR。

## 2. 候选对比

| 候选仓库 | License | 语言/构建 | 最后 push | 结论 |
|---|---|---|---|---|
| **jamtrott/spmvbench** | GPL-3.0 | C / 单 Makefile | 2025-07-31 | **选用**：自带 Matrix Market 读取、CSR+ELL、OpenMP，x86 侧没有显式 SIMD 内核，AVX2/FMA 补丁有真实价值 |
| luuhwy/VNEC | MIT | C + C++ / CMake + googletest | 2024-02-06 | 排除：需下载 TAMU 数据集，构建链重，4 天内风险高 |
| atmughrabi/OpenGraph | BSD-2 | C / 大型工程 | 2024-04-27 | 排除：仓库约 250MB，已高度优化，不适合作为起点 |
| Cagnurt/HPC-SpMV-with-BCSR-form | MIT | C / 无构建系统，依赖 MPI | 2023-07-01 | 排除：必须 MPI，且只覆盖九对角对称矩阵 |
| CMU-SAFARI/SparseP | MIT | C / 依赖 UPMEM PIM 硬件 | 2022-06-29 | 排除：需要专用硬件 |

## 3. 实测证据（本机：Win11 + MinGW-w64 GCC 16.2.0）

1. `make all` 通过。上游 `csrspmv`/`ellspmv` 需 `-include win_compat.h`（补充 `sysconf(_SC_LINE_MAX)`）。
2. 上游 `csrspmv test.mtx` 输出向量 `[3, 1, 3, 6]`，与手算一致。
3. 新增 `tools/spmv_driver` 在 `test.mtx` 上输出 `y = (3, 1, 3, 6)`，`tests/test_kernels` 四个内核全部 PASS。
4. 百万非零随机矩阵（100000×100000，10 nnz/行）初步冒烟（非正式数据，仅供确认程序正确）：

| 配置 | 线程 | median_ms | max_rel_err |
|---|---|---|---|
| L0 | 1 | 0.554 | 0 |
| L1 | 1 | 0.542 | 2.45e-16 |
| L2 | 1 | 0.499 | 2.45e-16 |
| L3 | 8 | 0.274 | 2.45e-16 |
| L3 | 16 | 0.261 | 2.45e-16 |

注：该矩阵只有 14.4MB，可完全放入 30MB L3，测不到 DRAM 带宽，只能说明程序正确、多线程生效。正式矩阵将放大到 L3 容量之外。

## 4. 对我方的意义

- 上游缺少 x86 AVX2/FMA 内核；L1 的标量调优、L2 的 AVX2/FMA gather 内核、Windows 兼容层都是可提交 PR 的独立补丁。
- 上游已有 `csrspmv` 作为交叉参考，同时我们保留自己可控的测量入口 `tools/spmv_driver`（单行 JSON），避免依赖上游 verbose 输出在 Windows 上的格式问题（`%'.6f` 的千位分隔标志在 UCRT 下不生效）。
- 风险：作者响应速度未知，PR 可能不被合并；该风险只影响 +10% 加分，不影响主线验收与报告。
