# 本 fork 相对上游的改动说明（工作稿，持续更新）

上游：`jamtrott/spmvbench`（GPL-3.0-or-later）。
本 fork 在保留上游 `csrspmv`/`ellspmv` 不变的前提下，新增一套可控的 CSR SpMV 实验内核与测量入口，用于课程设计「SpMV / CSR 体系结构优化」。

## 1. 构建

依赖：GCC（支持 C11、OpenMP、AVX2/FMA）。Windows 上用 WinLibs MinGW-w64，Linux 用系统 GCC 即可。

```bash
make            # 上游 csrspmv/ellspmv + tools/spmv_driver + tools/bw_stream + tools/cpu_peak + 单测/边界测试
make check      # 跑内核单测 + 边界用例 + STREAM/FMA 自检 + test.mtx 冒烟
make edge       # 只跑边界/退化输入测试（tests/test_edge_cases）
make stream     # 运行 STREAM 风格带宽基准（默认 3x128MiB，约数秒）
make peak       # 运行双精度 FMA 吞吐微基准（Roofline 计算天花板，约 1 秒）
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
| L4 · ELL | `src/format_ell.c` | `-O3 -march=native -funroll-loops` | 行补零到最长行长，列主序 `[slot j][row i]`；AVX2 gather + FMA 沿行方向向量化；`fill = max_len*n/nnz` |
| L4 · SELL-C | `src/format_sell.c` | 同上 | 每 `C=32` 行一片、片内按该片最长行补齐，布局 `[slice][slot j][c]`；减少 ELL 的整矩阵最大行长惩罚，AVX2 沿片内行向量化 |
| L4 · BCSR | `src/format_bcsr.c` | 同上 | 4×4 稠密块 CSR，仅存含非零的块，块内列主序 `[c][r]`；一个 `x[col]` 广播到 4 行累加器；转换按块行分组排序构造 |

每个内核一个 `.c`，把编译参数差异隔离在翻译单元级别，避免 `-O3/-march=native` 污染 L0 基线。L4 三种格式均为单线程内核（与 L1/L2 同口径，用于隔离“存储格式”的影响）；CSR→格式的转换在计时外单独测一次记入 `convert_ms`。

## 3. 数据与接口约定

- 矩阵输入：Matrix Market `matrix coordinate real general`（`.mtx`，1-based，非对称）。行内列索引允许无序、允许重复列；重复列按数值累加处理（L0–L3 自然累加，ELL/SELL 原样保留后累加，BCSR 在块内 `+=` 累加）。
- 向量：`x[j] = 1.0 + 0.001 * (j % 977)`，不落盘，由驱动生成。
- 逐元素校验：以 L0 结果为参考，`max_rel_err = max|y-ref| / max(1, max|ref|)`，门限 `1e-12`。
- 输出：`tools/spmv_driver`（v0.3.0）每行打印一个 JSON 对象（字段：matrix_id, config, threads, n, m, nnz, warmup, repeat, batch, bytes_moved, median_ms, p95_ms, std_rel_pct, gflops, bw_gbs, max_rel_err, convert_ms, fill_ratio_pct, status）。

```bash
./tools/spmv_driver --mtx <file.mtx> --config L0|L1|L2|L3|ELL|SELL|BCSR \
                    [--threads N] [--warmup 5] [--repeat 30] [--batch 10] [--id NAME]
```

- `--batch N`（默认 1）：每个计时样本内连续执行 `N` 次内核，`samples[r] = 样本墙钟 / N`，`median_ms`/`p95_ms` 仍为单次调用耗时；用于摊薄 Windows 调度抖动（正式数据取 `--batch 10`，`bench.py` 默认传递并在 `raw.csv` 记录 `batch` 列）。

字节数口径（JSON 的 `bytes_moved`，用于带宽与 Roofline 的算术强度）：
- CSR（L0–L3）：`bytes_moved = 12*nnz + 8*(n+1) + 8*m + 8*n`（val+colidx、rowptr、x、y）。
- ELL：`12*stored + 8*m + 8*n`，`stored = n*max_len`（含补零）；`fill_ratio_pct = 100*stored/nnz`。
- SELL-C：`12*stored + 8*(n_slices+1) + 8*m + 8*n`，`stored = Σ_s slice_len[s]*C`。
- BCSR：`8*stored + 4*nblocks + 8*(nb_rows+1) + 8*m + 8*n`，`stored = 16*nblocks`。
- `gflops = 2*nnz / median_ms`（只算有效浮点运算，不随填充膨胀）；`bw_gbs = bytes_moved / median_ms`。
- `convert_ms`：CSR→该格式的一次性转换耗时（毫秒），不计入 `median_ms`；CSR 配置恒为 0.0。
- 内存保护：ELL/SELL 的补零槽位上限 1.2 亿（约 1.44GB），超过时返回 `status:"error"` 而不是耗尽内存。

## 4. STREAM 风格内存带宽基准（Roofline 带宽天花板）

`tools/bw_stream.c`（`-O3 -march=native -funroll-loops`，自动向量化）：在 3 个 `double` 数组（默认每数组 1600 万元素，即 3×122 MiB，总量远超 30 MB L3）上依次测 Copy / Scale / Add / Triad 四个内核，每个内核预热后多次计时取中位数，输出一行 JSON：

```bash
./tools/bw_stream --n 16000000 --warmup 3 --repeat 20 --id <name>
./tools/bw_stream --self-test   # 小数组手算校验：c=1, b=3, c=4, a=15
```

- 流量口径：Copy/Scale 每元素 16 B（读+写各 1 次），Add/Triad 每元素 24 B；`*_gbs = 每次流量 / median_ms`（十进制 GB/s）。
- JSON 字段：`bench, version, id, n, warmup, repeat, scalar, copy_ms, copy_gbs, copy_std_pct, scale_ms, scale_gbs, scale_std_pct, add_ms, add_gbs, add_std_pct, triad_ms, triad_gbs, triad_std_pct, best_kernel, best_gbs, status`。
- 实测结果与环境记录在资料仓库 `logs/stream-a.md`（本机：Copy 25.2 GB/s、Triad 21.4 GB/s），供 Roofline 天花板与 `scripts/plot_results.py` 引用。

## 5. 双精度 FMA 吞吐微基准（Roofline 计算天花板）

`tools/cpu_peak.c`（`-O3 -march=native -mfma -funroll-loops -fopenmp`）测三种 FMA 吞吐，输出一行 JSON：

```bash
./tools/cpu_peak --iter 8388608 --warmup 5 --repeat 30 [--threads N] --id <name>
./tools/cpu_peak --self-test   # 小规模（iter=1000）校验三内核结果：标量 8*it、AVX2 32*it、多线程 32*it*T
```

- 三个微内核：标量双精度 `__builtin_fma`（`vfmadd`，单线程）；AVX2 4 路 `_mm256_fmadd_pd`（单线程）；AVX2 4 路 + OpenMP 多线程。每个微内核 8 条独立累加链（8 标量 / 8 个 ymm），每迭代 8 次 FMA；每次迭代浮点运算：标量 16 flop/线程，AVX2 64 flop/线程。
- `gflops = 总 flops / median_ms`（2 次浮点运算/FMA）；结果经 `volatile` sink 累加，防止编译器消除；数组无访存，只测执行单元吞吐。
- JSON 字段：`bench, version, id, iter, warmup, repeat, threads, scalar_st_ms, scalar_st_gflops, scalar_st_std_pct, avx2_st_ms, avx2_st_gflops, avx2_st_std_pct, avx2_mt_ms, avx2_mt_gflops, avx2_mt_std_pct, status`；编译时无 AVX2/FMA 则 AVX2 字段为 0、`status:"no_avx2"`。
- 实测结果（i7-14650HX，24 线程）：标量 17.7 Gflops、AVX2 单线程 70.4 Gflops（恰为 4 倍，指令发射率一致）、AVX2 24 线程 0.85–0.97 Tflops（约 913 Gflops，线程多时 std 6–11%，因系统调度噪声）；详见资料仓库 `logs/peak-a.md`。Roofline 拐点 ≈ 913/25.2 ≈ 36 flop/byte，SpMV 的 AI≈0.15 远在拐点左侧。

## 6. Python 评测脚本（`scripts/`）

| 脚本 | 作用 | 典型命令（核心仓库根目录） |
|---|---|---|
| `scripts/gen_matrix.py` | 生成确定性 M1–M5 `.mtx` 与 `manifest.json`（含 sha256） | `python scripts/gen_matrix.py --out ../spmvbench-docs/data --seed 20261224` |
| `scripts/bench.py` | 调用 `spmv_driver` 跑 5 矩阵 × 11 配置 = 55 次测量，写 `raw.csv`/`summary.csv` | `python scripts/bench.py --driver tools/spmv_driver.exe --data ../spmvbench-docs/data --out ../spmvbench-docs/results/raw.csv --warmup 5 --repeat 30 --batch 10` |
| `scripts/plot_results.py` | 读 `raw.csv` 画加速比、线程扩展（双 y 轴）、Roofline 三图 | `python scripts/plot_results.py --raw ../spmvbench-docs/results/raw.csv --out ../spmvbench-docs/figures --stream-gbs 25.226 --peak-gflops 913.8` |

- 需 Python 3.9+；`plot_results.py` 另需 `matplotlib`、`numpy`。`bench.py --quick` 只跑 M1/M4、`repeat=5`，输出写到临时路径以免覆盖正式数据。
- `raw.csv` 共 19 列（在 18 列基础上增加 `batch`）；`summary.csv` 对每个 `(matrix_id, config, threads)` 给出相对同矩阵 L0 的 `speedup` 与 `time_s`。

## 7. 当前状态

- [x] L0–L3 内核、驱动、单元测试、`make check` 通过
- [x] 边界/退化用例测试（`tests/test_edge_cases.c`，24 项检查：空矩阵、零 nnz、1x1、行长 0–20、极端负载偏斜、重复/乱序列、极端长宽比、部分块行列、SELL 尾片、ELL/SELL 填充上限 -2、非法 CSR 拒绝）
- [x] 上游程序在 MinGW 下可编译运行
- [x] L4 三种格式（ELL / SELL-C / BCSR）的转换、内核、单元测试与驱动配置
- [x] STREAM 带宽基准工具与实测（`tools/bw_stream`，见资料仓库 `logs/stream-a.md`）
- [x] FMA 计算峰值微基准与实测（`tools/cpu_peak`，见资料仓库 `logs/peak-a.md`）
- [x] Python 评测脚本（`scripts/`：`gen_matrix.py`、`bench.py`、`plot_results.py`）
- [x] 正式矩阵 M1–M5 与全网格 55 次测量（A 笔记本统一测量机；55 ok / 0 error；见资料仓库 `results/raw.csv`）
- [x] Roofline 三图与报告草稿（资料仓库 `figures/`、`report/section3_6_draft.md`、`report/draft_a.md`）
