# P1 · T1 工具链形状参数化 —— 交付日志（tools 队友）

日期：2026-12-18 22:20–22:40（Asia/Shanghai）
工作区：`C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K`
写范围：`tools/tessera/**` + 本日志（+ `results/exp/_p1_tools_*` 验证产物）。未改 rtl/、tb/、docs/ 任何文件；未跑 xsim / Vivado；未 git commit。

## 1. 改动总览（`git diff --stat -- tools/tessera`）

```
 tools/tessera/bpe/exp_bpe_i8.py |   4 +
 tools/tessera/export_mem.py     |  60 ++++++++++---
 tools/tessera/make_hexmem.py    |   8 +-
 tools/tessera/quantize.py       |  21 ++---
 tools/tessera/ref_int.py        | 189 +++++++++++++++++++++++++---------------
 tools/tessera/run_all.py        |  96 +++++++++++---------
 tools/tessera/train.py          |   5 +-
 tools/tessera/train_distill.py  |   2 +-
 8 files changed, 246 insertions(+), 139 deletions(-)
```

### 1.1 `tools/tessera/ref_int.py`（形状参数化核心）
- 新增 `WMEM_CAPACITY_BYTES = 393216`（ROM 容量，固定）；`ALLOWED_SHAPES = ((2, 320), (4, 104))`。
- 环境变量：`TESS_LAYERS`（默认 2）、`TESS_FFN`（默认 320）；只接受 `(2,320)` 与 `(4,104)`，其余（如 `(4,320)`）在 import 时 `ValueError`。
- 新增 `_build_layout(layers, ffn)`：按 spec 的 LAYOUT 顺序构造 `LAYOUT`、`A_* / AN_* / T_*`、`GAMMA_OFFSETS`、`SH_*` 等；L2F320 与旧硬编码逐值一致。
- 新增 `configure_shape(layers=None, ffn=None)`（`configure_ffn` 保留为兼容包装）：可在 import 后、首次使用前切形状（`layers`/`ffn` 任一可省；须在 `quantize.TRAINED` 首次加载前调用，见 §4 风险）。
- 形状量：`L / FFN / TOTAL_PARAMS / WEIGHT_PARAMS / GAMMA_PARAMS / WMEM_BYTES(=容量 393216) / WMEM_PAD_BYTES / WMEM_WORDS(=98304 容量) / WMEM_DATA_BYTES / GRAM_ROWS(=GAMMA_WORDS) / G_NUM / TABLE_TOTAL / LAYER_STRIDE_BYTES / LAYER_STRIDE_WORDS(= bytes//8) / LAYER_STRIDE_32(= bytes//4)`。
- L4F104 关键值（已实测）：`WEIGHT_PARAMS=389120`，`GAMMA_PARAMS=1024`，`TOTAL_PARAMS=390144`，`WMEM_PAD_BYTES=4096`，`LAYER_STRIDE_BYTES=80896`，`LAYER_STRIDE_WORDS=10112`，`LAYER_STRIDE_32=20224`，`T_LM=2624`，`TABLE_TOTAL=3136`，`GRAM_ROWS=128`；`A_L0_WQ=65536, A_L1_WQ=146432, A_L2_WQ=227328, A_L3_WQ=308224, A_L3_DOWN=375808, A_TOTAL=393216, AN_TOTAL=98304, G_TOTAL=1024, GN_TOTAL=128`；`T_L0_WQ=0, T_L0_GATE=320, T_L1_WQ=656, T_L2_WQ=1312, T_L3_WQ=1968, T_L3_DOWN=2496`；`AN_L0_WQ=16384, AN_L1_WQ=36608, AN_L2_WQ=56832, AN_L3_WQ=77056`。
- LAYOUT 顺序：`emb(512×128)`；每层 `l`：`L{l}.wq(128×128), L{l}.wk(32×128), L{l}.wv(32×128), L{l}.wo(128×128), L{l}.gate(F×128), L{l}.up(F×128), L{l}.down(128×F)`；随后 γ：`L0.g1, L0.g2, L1.g1, L1.g2, ...` 各 `(1×128)`。L4 共 37 张量（29 权重 + 8 γ）。
- SH 键：每层 `SH_{WQ,WK,WV,WO,GATE,UP,DOWN}_L{l}` + `SH_AV_L{l}` + `SH_ADD_L{l}` + 别名 `SH_G_L{l}`/`SH_U_L{l}`/`SH_DN_L{l}`；L4 共 36 个 `SH_*`。
- 旧全局 `393728` 之类的派生量全部改为由 `TOTAL_PARAMS` 等计算。

### 1.2 `tools/tessera/quantize.py`
- `calibrate`：`SH_ADD_L0/L1` 与 `SH_AV_L0/L1` 硬编码 → `for l in range(R.L)` 通用循环（含 `SH_ADD` 的 RMS 修正逻辑），不再限定 2 层。
- `write_svh`：γ 行、`SH_ADD`/`SH_AV` 循环、`G_TOTAL`/表注释等按 `R.L`/`R.FFN`/`R.TOTAL_PARAMS` 动态生成；注释头中的形状/参数量随之变化。L4 输出 128 个 localparam、36 个 `SH_*` 键、全部 `A_*/AN_*`（非 γ）与 `T_*`。
- 默认 (2,320) 输出仍与 HEAD `rtl/params.svh` 逐字节一致（见 §2）。

### 1.3 `tools/tessera/export_mem.py`
- `pack()`：断言 `wvals.size == R.WEIGHT_PARAMS` 后**尾部补零到 `R.WMEM_BYTES`（393,216 B）**写入 `w.mem`；`gamma.mem` 为 `R.GAMMA_BYTES`（L4 1024 B）。
- `params.json` 新增形状/容量字段：`layout_version="p1"`, `layers`, `weight_params`, `gamma_params`, `wmem_capacity`, `wmem_data`, `wmem_pad`, `layer_stride_bytes`, `layer_stride_words`, `gram_words`；`packing` 文案补“+ 尾部零填充到 ROM 容量”；注释/说明行按形状生成。
- 其余：`LAYOUT` 逐张量 `*.mem`（L4：37 个）、`mul_*.mem`/`sh_*.mem`（L4：每层 7×2=14 个 ×2 层=28 个）、`gram.mem`（L4 128 行）、`mul.mem`/`sh.mem`（L4 3136 行）全部由 `R.*` 驱动。

### 1.4 `tools/tessera/make_hexmem.py`
- `gamma.mem` 行数断言由硬编码 512/64 放宽为 `R.GAMMA_BYTES` / `R.GAMMA_WORDS`；打印信息动态化。`w0..w5` 各 16,384 行×8 hex（L4 数据 + 零填充）、`gram.mem` L4 128 行×16 hex、`mul.mem`/`sh.mem` L4 3136 行均由 `w.mem/gamma.mem/表` 数据自然得到。

### 1.5 `tools/tessera/run_all.py`
- `check_params` 改为由 `R.*` 派生：`TOTAL_PARAMS`/`WEIGHT_PARAMS`/`GAMMA_PARAMS`/`WMEM_BYTES`/`LAYER_STRIDE_*`/`GRAM_ROWS` 等；L4 报 `390,144（L=4, FFN=104；w.mem 数据 389,120 B + γ 1,024 B = 390,144；ROM 容量 393,216 B）`。
- `check_i8_contract` 通用化：`w.mem` 容量 393,216（数据 `R.WEIGHT_PARAMS` + 零填充 `R.WMEM_PAD_BYTES`，并实际校验尾部全 0）；`gamma.mem` 行数 `R.GAMMA_BYTES`；per-tensor 文件数 `len(R.LAYOUT)`（L4 37）；`gram` 行数 `R.GAMMA_WORDS`（L4 128）；数组 6×16,384 字；`AN_TOTAL=A_TOTAL/4`；golden 8 步/Torch 对拍/BPE 契约沿用并随形状重算。
- `diag_resolution` 按 `range(R.L)` 取层、引用 `dbg[f"L{R.L-1}"]`；汇总打印动态化。

### 1.6 `tools/tessera/train.py`
- `meta` 增加 `layers`/`ffn` 字段；`sat_L{l}` 归因键按 `range(R.L)` 动态生成（L2 仍为 `sat_L0`/`sat_L1` 键名，值不变）。

### 1.7 `tools/tessera/train_distill.py`
- 教师日志里的参数量分母 `393728` → `R.TOTAL_PARAMS`。其余 `for layer in range(R.L)` / `f"L{layer}"` 已形状无关（已逐处核对 L0/L1/CALIB/SH_ADD）。

### 1.8 `tools/tessera/bpe/exp_bpe_i8.py`
- `import ref_int as R`；meta 增加 `"layers": R.L, "ffn": R.F, "total_params": R.TOTAL_PARAMS`（方便后续训练产物自描述形状；L2 下仅多这些字段）。

### 1.9 核对但**无需**修改
- `gen_vectors.py`（按 `R.*`/`LAYOUT` 生成 golden，L4 自动）；`check_i8_torch.py`（按 LAYOUT）；`eval_bpe_i8.py`；`train.py`/`train_distill.py` 前向循环本身已是 `range(R.L)`。

## 2. 验证 (a) 默认 (2,320)：逐字节回归

基线备份：`results/exp/_p1_tools_bak_tools/`（`mem/` 全量副本、`rtl/params.svh` 副本、`baseline_sha256.txt`）。
**改代码前**记录的 sha256（`Get-FileHash -Algorithm SHA256`）：

| 文件 | sha256（基线 = 改后默认重生成） |
|---|---|
| `rtl/params.svh` | `2C6B47A9AF8F99D4BE1634464A1C4FBFDF2A29D9EE1E90BF19D8843D5F7FE10B` |
| `mem/w.mem` | `36483128D43FA80D68325614C2E3A209923C38BF8B7B120A01B6B2A0DF5B3C1C` |
| `mem/gamma.mem` | `91C2D101D6CFDCF409B2C960FE7FF22B63A0B879570CCBB2E04B77D72880C76A` |
| `mem/hex/w0.mem` | `3A6AA78F5FCEF7003ECD6179DA689C8A1F12C1079362BBEB2A67018C2CEC9556` |
| `mem/hex/w1.mem` | `DC34D081667A632A506FC06449613BBAFA477F41E3FD98F04A9CE434DD59319F` |
| `mem/hex/w2.mem` | `110DCB031A890EC77C5657C683DE4E54DA4E141863C5A2F50F0023E20078B3DB` |
| `mem/hex/w3.mem` | `981EF44F898D805A9187F90087556F2B647C6B3DCB330869A40C847D78DE00A0` |
| `mem/hex/w4.mem` | `49DFC9304D85777B8090E7F631B215F87055349F9948C7C8051DAA4C6D601416` |
| `mem/hex/w5.mem` | `8C3691123D55C42E6B17F14E04B56D9DAC6F4DF78D04ACC95E9C2CB72201E7C2` |
| `mem/hex/gram.mem` | `26E52C109C607ACA90F774674AEB7EEFD4B226D346DD309CAB36E7DBB755B41A` |
| `mem/hex/mul.mem` | `1895AC54CCD81796447F42731053324B0176916658D08F4944FE1DE65F8624F3` |
| `mem/hex/sh.mem` | `A73FC1E943BED31A786C74F7E1BEABAA8ECE50B616AD602EE9098C3AB7D6F079` |

**改后**在默认环境（无 `TESS_LAYERS/TESS_FFN/TESS_WEIGHTS`）运行正常管线：
```
python -X utf8 tools/tessera/run_all.py
```
- 退出码 0，`结论：全部通过`，11/11 PASS，`耗时：quantize 0.12s，export 0.27s，vectors+hexmem+board 0.77s，自检 5.60s，合计 6.75s`（日志 `results/exp/_p1_tools_runall_default.log`）。
- 12 个基线文件 sha256 **全部相同**（`ALL_SAME=True`；`mem/` 文件集合与备份完全一致 `mem_file_set_diff=0`）。
- 默认自检关键数：参数量 `393,728`；fp32 对照 实数 0.9990 / 同网格 0.9986；Torch int8 对拍 10240 logits 不等 0 个；golden 8 步 argmax `[98,121,73,109,163,108,79,343]`；gram 64 行；per-tensor 19 个。
- `results/vectors/golden*.json` 无 diff（git 干净）。
- 说明：验证完成后（约 22:32）`rtl/params.svh` 被 lead/rtl 队友替换为 L4F104 临时版（当前 sha256 `2562DF256D7A941E236167BD52B313E4BDC4595DC0DFBA44BE5BDF0E5ABFC705`，首行“L4F104 临时版”）；本工具不改回它。基线同一性另有独立证据：`git cat-file --filters HEAD:rtl/params.svh` 的 sha256 = `2C6B47A9…FE10B`（与备份/基线一致；HEAD `4c9b4b5` 未变）；且备份 `_p1_tools_bak_tools/rtl_params.svh` 即该字节流。
- `mem/params.json` 是 tracked 文件，现在显示 modified：这是**预期**的——新增了 `layout_version/layers/weight_params/gamma_params/wmem_capacity/wmem_data/wmem_pad/layer_stride_bytes/layer_stride_words/gram_words` 字段及 packing 文案；数据/偏移/SH 均未变，旧读取方兼容（纯增量字段）。如要求默认 `mem/params.json` 保持原样，可 `git checkout -- mem/params.json`（L4 的 params.json 在 `results/exp/_p1_tools_l4_artifacts/params.json`）。
- `results/python_selftest.log` 仅因时间戳变动，已 `git checkout --` 还原，保持干净。
- `mem/*.mem`（tracked）与 `rtl/params.svh` 在**我的验证时刻**无 diff；之后 `rtl/params.svh` 的 diff 来自 lead/rtl 的临时 L4 版，与 tools 无关。

## 3. 验证 (b) (4,104) 冒烟

### 3.1 虚拟 ckpt 与整条管线
- 生成 `results/exp/_p1_tools_l4_dummy.npz`：37 个 float32 张量（键 = `emb`, `L0.wq`…`L3.down`, `L0.g1`…`L3.g2`；随机 N(0,0.03)，γ≈0.9+噪声）。
- 备份 `mem/`、`rtl/params.svh` 后：
```
$env:TESS_LAYERS='4'; $env:TESS_FFN='104'; $env:TESS_WEIGHTS='<abs path to dummy npz>'
python -X utf8 tools/tessera/run_all.py      # 退出码 1；10/11 PASS，唯一 FAIL 为 fp32 余弦
```
  日志 `results/exp/_p1_tools_runall_l4.log`。唯一 FAIL 是**随机未训练权重**导致，属预期：
  `[FAIL] fp32 对照：末位余弦：实数口径 0.5318、同网格口径 0.5445（阈值 0.98，未达标）；逐位最小余弦 0.4837；逐位 argmax 与 fp32 一致 12/12`
  其余全部 PASS，含：
  - `参数量 = 390,144（L=4, FFN=104；w.mem 数据 389,120 B + γ 1,024 B = 390,144；ROM 容量 393,216 B）`
  - `int8 数据契约`：`w.mem 393,216 B（数据 389,120 B + 零填充 4,096 B）`、`γ 1024 B`、`权重块 29 + γ 块 8`、`per-tensor 文件 37 个`、`gram 128 行`、`hexmem 自洽：w0..w5 各 16,384 行 × 8 hex、gram 128 行 × 16 hex`、尾部填充全 0、`AN_TOTAL=98,304`。
  - `golden 重算` 与 `Torch int8 对拍` PASS：`prefill 12×512 一致`、`后 8 步 logits 逐 logit 相等`、`比较 10240 个 logits，不等 0 个，max|diff|=0`（ref_int 与 Torch int8 在 L4 下逐位一致）。
  - `mem 回读一致`、`prefill/decode 等价`、`确定性`、`BPE 9-bit 协议` 均 PASS。
- 产物备份在 `results/exp/_p1_tools_l4_artifacts/`：`params_generated_l4f104.svh`（由 `quantize.write_svh` 生成的真实 L4 输出，含标定 SH）、`params.json`、`python_selftest_l4.log`。
- 对 L4 产物独立核对（行数/值）：
  - `mem/w.mem` 393,216 行，`[389120:]` 全 0；`mem/gamma.mem` 1,024 行；`hex/w0..w5` 各 16,384 行；`hex/gram.mem` 128 行；`hex/mul.mem`、`hex/sh.mem` 各 3,136 行；`mul.mem`/`sh.mem` 各 3,136 行；每层 `mul_L{l}_*`/`sh_L{l}_*` 14 个文件（7 表×2）；`L2_*/L3_*` 张量文件各 9 个（7 矩阵 + g1/g2）。
  - `params.svh` 值：`A_L0_WQ=65536, A_L1_WQ=146432, A_L2_WQ=227328, A_L3_WQ=308224, A_L3_DOWN=375808, A_TOTAL=393216, AN_TOTAL=98304, G_TOTAL=1024, GN_TOTAL=128, T_LM=2624, T_TOTAL=3136, T_L0_WQ=0, T_L0_GATE=320, T_L1_WQ=656, T_L2_WQ=1312, T_L3_WQ=1968, T_L3_DOWN=2496`；`AN_L1_WQ=36608, AN_L2_WQ=56832, AN_L3_WQ=77056`；128 个 localparam；36 个 `SH_*`（7×4 矩阵 + `SH_AV_L0..3` + `SH_ADD_L0..3` + `SH_G/U/DN_L0..3` 别名）。
  - `params.json`：`layers=4, ffn=104, total=390144, weight_params=389120, gamma_params=1024, wmem_capacity=393216, wmem_data=389120, wmem_pad=4096, layer_stride_bytes=80896, layer_stride_words=10112, lines=393216, gamma_lines=1024, gram_words=128, wmem_words=98304, table_total=3136`；`layout` 37 项、`per_row` 29、`notes` 7。
  - 表行偏移（每层 656 行）：`wq@0, wk@128, wv@160, wo@192, gate@320, up@424, down@528`（层基址 `l*656`）；`T_LM=2624, T_TOTAL=3136`。

### 3.2 训练入口 20 步冒烟（真实训练路径）
```
$env:TESS_LAYERS='4'; $env:TESS_FFN='104'
python -X utf8 tools/tessera/bpe/exp_bpe_i8.py --steps 20 --batch 8 --seq 64 --alpha 1 --val-every 20 --recal 0 \
       --out results\exp\_p1_tools_l4_train_smoke.npz
```
- 退出码 0；日志 `results/exp/_p1_tools_l4_train_smoke.log`；RTX 5070 Laptop 8 GB，`torch 2.11.0+cu130`，无 OOM；`20 步 / 3s`、`wall=9.1s`（含数据加载/验证）；`best_step=20`、`val8(best) loss=7.0836 acc=0.62%`、`full-val loss=7.0991 acc=0.68%`。
- 产出 ckpt：`_p1_tools_l4_train_smoke.npz` 37 个键（含 `L2.*`/`L3.*`；`L3.gate (104,128)`、`L3.down (128,104)`、`L3.g2 (1,128)`）；meta `layers=4, ffn=104, total_params=390144`。
- 结论：L4F104 的 `exp_bpe_i8.py`（`train_distill.run_distill`）可直接训练，无需再改形状硬编码。

### 3.3 进程内 API 与非法环境
- `TESS_WEIGHTS=<dummy>; import ref_int as R; R.configure_shape(4,104); import quantize as Q; Q.build_weights()` → 37 张量，`emb (512,128)`、`L3.down (128,104)`、γ 为 `L0.g1…L3.g2`。
- `TESS_LAYERS=4 TESS_FFN=320` → import 即 `ValueError`（提示仅支持 `((2,320),(4,104))`）。
- 8 个修改文件 `python -m py_compile` 全部通过（exit 0）。

### 3.4 恢复默认
- 删除 L4 冒烟留下的未跟踪 `mem/` 额外文件 46 个（`L2_*/L3_*`, `mul_L2..L3_*`, `sh_L2..L3_*`）；重跑默认 `run_all.py`（日志 `results/exp/_p1_tools_runall_default_restore.log`，exit 0，`ALL_SAME=True`）；`mem/` 文件集合与备份一致、12 个基线 sha256 全部一致；`results/python_selftest.log` 已 `git checkout --` 还原。
- 注意：默认重生成后当前工作区 `rtl/params.svh` 为 lead/rtl 的 L4 临时版（不是我的改动）；`mem/params.json` 为预期 modified。

## 4. 残余风险 / 给 lead 的注意事项
1. **L4 训练产物尚未验证 fp32 余弦**：随机虚拟 ckpt 上 cosine 仅 0.53（预期 FAIL）；真实 L4 ckpt 训练完成后重跑 `TESS_LAYERS=4 TESS_FFN=104 TESS_WEIGHTS=<ckpt> python -X utf8 tools/tessera/run_all.py` 才能确认 11/11。其余 10 项与 Torch int8 逐位对拍已过，说明形状/布局/标定/量化链路正确。
2. **形状切换时机**：`quantize.TRAINED` 在首次 `build_weights()` 时按 env/`TESS_WEIGHTS` 加载并缓存；同一进程内先 `build_weights()` 再 `configure_shape` 换形状会因缓存数组形状不符而 `ValueError`（已实测）。正常用法：每个形状独立进程（env），或 `import ref_int; ref_int.configure_shape(4,104)` 后**先** `import quantize`/首次构建。另 `quantize.TRAINED` 的路径判定发生在 import 时，`TESS_WEIGHTS` 需在 import 前设置。
3. **`quantize.write_svh()` 固定写 `rtl/params.svh`**（无输出路径参数，沿用原设计）：L4 生成会覆盖 rtl 文件（本次已备份到 `_p1_tools_l4_artifacts/params_generated_l4f104.svh` 后恢复）。当前 `rtl/params.svh` 是 lead/rtl 的 L4 临时版（SH 占位）；真实 L4 标定后请用 `TESS_LAYERS=4 TESS_FFN=104 TESS_WEIGHTS=<ckpt> python -X utf8 -c "import sys; sys.path.insert(0,'tools/tessera'); import quantize; quantize.main()"` 或 `run_all.py` 重新生成。
4. **`mem/params.json`**：默认运行后为 modified（增量 shape 字段）；若 CI 以 `git diff --exit-code mem/` 判回归，需把新 `mem/params.json` 一并提交或 `git checkout -- mem/params.json`（建议提交，因为新代码默认重生成即此内容）。`results/python_selftest.log` 每次默认 run 会刷新时间戳，CI 最好忽略或提交时用 `git checkout --` 还原。
5. **L4 产物未留在 `mem/`**：按"恢复默认"要求，`mem/` 当前为默认 (2,320) 产物；L4 生成物在 `results/exp/_p1_tools_l4_artifacts/`（仅 params.svh/params.json/selftest；mem 文件可用命令重生成）。
6. **RTL 侧**：`rtl/tess_pkg.svh`、`params.svh`（临时版）、各模块的 L4 适配由 rtl 队友/lead 负责，本工具未改；`write_svh` 已能产出 rtl 需要的全部 `SH_*`/`A_*`/`AN_*`/`T_*`，默认字节不变。
7. **`gen_vectors`**：golden 现在按 env 形状重算，L2 默认与 HEAD 一致；L4 dummy ckpt 的 golden 已由 run_all 验证自洽。真实 L4 训练后再次运行会覆盖 `results/vectors/`（tracked），建议在 lead 的统一管线里确认。
8. **训练 meta**：新增 `layers/ffn/total_params`（`train.py` 的 meta 与 `exp_bpe_i8.py` 写出的 meta）；`train_distill.py` 仅改教师日志参数分母；`exp_bpe_i8.py` 多 `import ref_int as R`（无副作用）。
9. 未执行 xsim / Vivado / `scripts/sim.ps1`（按分工由 lead 跑仿真）；`run_all.py` 的 Python 级自检已覆盖两形状。
10. 备份与验证产物（`results/exp/_p1_tools_bak_tools/`、`_p1_tools_bak/`、`_p1_tools_l4_artifacts/`、`_p1_tools_l4_dummy.npz`、`_p1_tools_*logs`、`_p1_tools_l4_train_smoke.*`、`_p1_tools_runall_*.log`）为未跟踪文件，供复核；如不需要可删（但 `_p1_tools_bak_tools/` 含基线哈希与备份，建议保留到 P1 合入）。

## 5. 关键复现命令（PowerShell）
```powershell
cd C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K
$py = "C:\Users\DUANboyang\AppData\Local\Python\pythoncore-3.14-64\python.exe"
$env:PYTHONIOENCODING='utf-8'
# 默认
& $py -X utf8 tools\tessera\run_all.py
# L4 管线（dummy ckpt）
$env:TESS_LAYERS='4'; $env:TESS_FFN='104'; $env:TESS_WEIGHTS=(Resolve-Path results\exp\_p1_tools_l4_dummy.npz).Path
& $py -X utf8 tools\tessera\run_all.py
# L4 训练冒烟
& $py -X utf8 tools\tessera\bpe\exp_bpe_i8.py --steps 20 --batch 8 --seq 64 --alpha 1 --val-every 20 --recal 0 --out results\exp\_p1_tools_l4_train_smoke.npz
```
（非 UTF-8 管道下务必 `-X utf8`/`PYTHONIOENCODING=utf-8`，否则 `run_all.py` 末尾 ✓/中文在 GBK 控制台可能 `UnicodeEncodeError`。）

---

## 附注（lead，12/18 23:59）：默认形状已切到生产 L4F104
- 本日志的“**默认 (2,320) 逐字节回归**”是在 `ref_int` 默认仍为 2/320 时跑的（即上文记录）。
- 部署收尾时 lead 把默认改为 `(4,104)`、`trained.npz`/`trained_distill.npz` 换为 L4F104 ckpt；之后：裸 `run_all.py` = v30 生产（exit 0、11/11 PASS、产物与部署逐字节一致，`_p1_tools_runall_default_l4.log`）；L2F320 回归用 `TESS_LAYERS=2 TESS_FFN=320 TESS_WEIGHTS=<v27 ckpt>`（exit 0，`_p1_tools_runall_l2_after_default.log`）。详见 `docs/90` §29.12。
