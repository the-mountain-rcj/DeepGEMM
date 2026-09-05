# GB10 的 MXFP8 × MXFP4 CSV 测试

已有可用的 GB10 / SM121 DeepGEMM `nv_dev` 库时，只需添加测试脚本，**不需要重新构建库**。
脚本调用现有 `deep_gemm.fp8_fp4_gemm_nt`，不修改任何 C++ header、内核或调度策略。
本次按 `nv_dev` 提交 `2642b326` 的 Python API 核对兼容性，沿用原 B200 分支
`codex/mxfp8-mxfp4-csv-tests`（`ebaec39`）的 CSV 输入和结果格式。

测试计算 `D = A @ B.T`：A 为 `[m,k]`，B 为 `[n,k]`，D 为 `[m,n]`。
A 使用 E4M3 FP8，B 使用打包 E2M1 FP4；两侧沿 K 每 32 个元素使用 UE8M0 scale。
配置为 `QuantConfig((32,32,False,True))`，`recipe_a = recipe_b = (1,32)`。

## 在现有 GB10 环境中运行

将 `D:\codexproject\GB10\gb10-test-overlay.tar.gz` 复制到 GB10。
包内只有测试脚本、示例 CSV 和本文档，没有库补丁。在现有 `nv_dev` 源码根目录解压：

```bash
tar -xzf /path/to/gb10-test-overlay.tar.gz
python -c "import torch, deep_gemm; print(torch.cuda.get_device_name()); print(torch.cuda.get_device_capability()); print(deep_gemm.__file__)"
```

计算能力应为 `(12,1)`。确认打印的路径是你打算测试的已安装 DeepGEMM。
脚本普通 `import deep_gemm`，不会强制切换到本地 checkout；启动时也会打印实际库路径。
测试还会导入现有 `nv_dev` 的 `tests/generators.py`，因此要在兼容的源码树中使用。

如果现有环境只有 `develop.sh` 生成的就地构建，尚未安装为 Python 包，
在仓库根目录给命令加 `PYTHONPATH`：

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python tests/test_mxfp8_mxfp4_custom.py --csv cases.csv --result-csv results/gb10.csv
```

## Excel 与 CSV

与 B200 脚本相同，先把 Excel 工作表导出为 UTF-8 CSV；不直接解析 `.xlsx`。
必需列为 `testcase_id,m,k,n`，列顺序可以改变，额外列不参与计算。例如：

```csv
testcase_id,m,k,n
decode,1,4096,4096
tail_m,17,128,128
prefill,128,4096,4096
```

M、K、N 必须为正整数；K 必须是 128 的倍数。
连续行主序输出的 TMA stride 要求 BF16 的 N 是 8 的倍数，FP32 的 N 是 4 的倍数。
M 可以为 17 等非 tile 对齐值。脚本不自动改变输入形状；量化 block size 仍是 32。

```bash
python tests/test_mxfp8_mxfp4_custom.py --csv cases.csv --dry-run
python tests/test_mxfp8_mxfp4_custom.py --csv cases.csv --result-csv results/gb10.csv
```

`--dry-run` 仅检查 CSV 和形状，不需要 PyTorch/CUDA，不产生性能结果。
自带 `tests/data/mxfp8_mxfp4_smoke.csv` 有 8 个 case，覆盖 small-M、M 尾块、
decode、prefill 和方阵；可先将 `--csv` 指向该文件。

## 参数与计时

默认 SM121、BF16 输出、`--seed 0`、`--warmup 5`、`--num-tests 30`、`--max-diff 0.01`。
FP32 输出使用 `--out-dtype fp32`。默认在每次 Kineto 采样前清 L2，
沿用上游约 8 GB 的临时清零缓冲；清零不计入所报告的内核时间。
需要保留缓存时另存结果，保证跨设备/版本比较使用相同缓存设置：

```bash
python tests/test_mxfp8_mxfp4_custom.py --csv cases.csv --result-csv results/gb10_hot_l2.csv --no-flush-l2
```

split-K 完全由现有库选择。脚本分别收集 GEMM 和 reduction 内核时间，并相加：
`elapsed_us = gemm_us + reduce_us`；未发生 reduction 时 `reduce_us = 0`。
输入生成、量化、scale 布局转换、参考计算、JIT、预热和 CPU 调用开销均不计入。
这里测预量化 GEMM 的 GPU 内核耗时，不包含从 BF16 输入开始的端到端开销。

## 输出

结果 CSV 保留原 B200 的前 11 列，末尾追加两列，便于继续导入现有 Excel：

```text
testcase_id,m,k,n,passed,diff,max_abs,elapsed_us,tflops,gbps,error,gemm_us,reduce_us
```

`diff` 沿用 DeepGEMM 指标 `1 - 2*sum(x*y)/sum(x*x+y*y)`；
参考值来自量化前的 BF16 输入，以 FP32 做矩阵乘法，因此包含 FP8/FP4 量化误差。
`tflops` 按 dense 的 `2*m*n*k` 计算；`gbps` 是输入/scale/输出名义字节数除以内核时间，
不代表实测 DRAM 带宽，也不包含 split-K workspace 流量。任意 case 失败返回非零退出码。

旁边的 `<result-stem>.metadata.json` 保存实际库路径、GPU、PyTorch/CUDA 版本、
源码 revision 和运行参数。每个 case 完成后写入 CSV，便于查看已完成的结果。
不要设置 `DG_USE_NVIDIA_TOOLS=1` 收集性能；上游此时会返回占位时间，脚本会拒绝运行。

## 尚未安装 `nv_dev` 时

首次安装是可选的独立步骤：在 GB10 Linux / aarch64 上准备支持 SM121 的驱动、
CUDA Toolkit 12.9 或更新版本、兼容的 CUDA 版 aarch64 PyTorch，然后按原版
`nv_dev` README 初始化子模块，并执行其安装或 `bash develop.sh` 流程。
已有可用环境时跳过该步骤；测试包不要求修改或重编译现有库。

Windows 目录是 Git worktree，其 `.git` 文件指向 Windows 主仓库，不能作为 Linux
Git 元数据使用。使用现有 Linux 源码树或独立克隆 `nv_dev` 即可。
本次仅在 Windows 主机完成脚本与 CPU 侧检查，尚未验证 GB10 GPU 正确性或性能。
