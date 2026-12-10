# 训练：把随机权重换成训练过的权重

> 目标：板上原来跑的是 `seed=20261207` 的随机权重，LM Head 的 argmax 恒落在同一个
> token（之前板上永远显示 `!`）。这个文档记录**训练脚本、数据来源、量化验收**，
> 以及为什么训练脚本必须"长得像 RTL"、以及训练完之后还剩哪些架构性的限制。

## 1. 结论（都是实测数字）

| 项 | 值 |
|---|---|
| 数据 | TinyShakespeare，**1,115,394 字节**（纯英文 ASCII：`\n` + 0x20–0x7E，65 种字节，**0 个非 ASCII 字节**） |
| 训练 / 验证切分 | 1,015,394 / 100,000 字节 |
| 训练 | AdamW lr 3e-4（cosine→3e-5），batch 32 × seq 64，**2210 步 / 1502 s**（CPU 4 线程，25 分钟上限截断） |
| 验证集 next-byte 准确率 | **27.97%**（训练口径）、**27.89%**（部署口径=整数+per-channel 表）、27.82%（同权重的 fp32 口径） |
| 对照：只用 1 个字节（bigram 基线） | 23.44% |
| 量化后 vs fp32 的 logits 余弦 | **1.0000**（run_all 四位小数口径；实测实数口径 **0.99999**，同网格 1.0000，逐位最小 0.9998） |
| 8 步 argmax 与 fp32 一致 | **8/8** |
| `run_all.py` 自检 | **7/7 PASS** |
| `pwsh -File scripts/sim.ps1` | **ALL PASS**（9 个 tb；含 `tb_model E2E PASS`：RTL 与 Python golden 的 8 步 × 512 logits **逐值相等**） |

部署口径（整数前向、per-channel 表、argmax）在演示 prompt `b"First:\n\n"` 上的输出：

```
First:

An he the the the the the the the the the the the the the the the ...
```

（8 步 golden 是 `An he th`。换英文 prompt 的原因见第 5 节最后一条。）

## 2. 与硬件对齐的 5 个关键点

`tools/tessera/train.py` 不是在"普通 float Transformer"上训练再量化，而是**一开始就
在硬件算子上下向**：

1. **Pow2-RMSNorm**：`y = x·γ / 2^k`，`k = max(0, bitlen(Σx²) − 7)`。
   `k` 用 `torch.frexp` 直接从 `Σx²` 取整数（与 `ref_int.bitlen` 逐位一致）、
   detached 当前向常数 —— 模型从第 0 步就按硬件的"2 的幂台阶"缩放，
   而不是 `1/√(ms+ε)` 的连续量。
2. **整数单位前向**：激活是 int8 值、权重是 int4 值（`q_ste` 做
   `round(w/(max|w|/7))` 的直通梯度量化，与 `quantize.quantize_tensor` 同一条公式）。
   `rs`（round-half-up）与 `sat8` 逐条复刻，因此 `TessNet(hard=True)` 与
   `ref_int.Tessera` **逐位相等**：

   ```
   $ python tools/tessera/train.py --check-ref
   [check] torch-hard vs ref_int：逐位一致 = True，最大差 = 0，argmax 一致 = True
   ```

3. **per-channel 表 / SH 直接复用标定代码**：训练每 250 步调一次
   `quantize.calibrate()`（同一份 `CALIB_PROMPT`、同一套 `row_tables`），
   把 `(MUL, SH)` 与 `SH_ADD/SH_AV` 塞回前向。训练看到的定点数 = 板上
   `rtl/params.svh` + `mem/` 里的定点数。
4. **两种口径**：`hard=False` 只饱和不取整（≈ `ref_int.TesseraFP32`，即 run_all 的
   fp32 对照口径）；`hard=True` 全取整（= 部署口径）。验收里的 cos / argmax
   就是这两者的差。
5. **权重共享**：`logits = xn @ embᵀ`，与 RTL 的 LM Head 共用 emb 存储。

## 3. 数据

* 来源：**TinyShakespeare**（Karpathy char-rnn 仓库的
  `data/tinyshakespeare/input.txt`，约 1.06 MiB），落盘在
  `tools/tessera/data/tinyshakespeare.txt`。下载失败时的兜底方案是
  `_extract/dsv4.md` + `_extract/hnlpu.md` 的英文摘要（本次**没有**用到）。
* 预处理：**零预处理** —— 词表 512 里 id 0..255 就是原始字节值，`char→id` 直接取字节
  （与 `rtl/tess_pkg.svh`/CONTRACT 的约定一致）。语料是英文 ASCII：
  `\n` + 0x20–0x7E 共 65 种字节，**没有中文、没有 0x80–0xFF**。
* **非 ASCII 行 / 256–511 行的实测状态**：它们永远不会作为输入出现，也不是 target，
  只从 LM Head 侧拿到"压低这个类"的梯度，于是变成**大幅值行**（实测
  `rms=54.0, max|·|=127`，而 ASCII 行是 `rms=38.6, max|·|=121`）。
  也就是说它们**不是稀疏/接近 0，而是被训练成"永不输出"的抑制行**；
  它们是 emb 的 int8 per-tensor scale 的来源（max=127），但 ASCII 行仍能到 121，
  所以几乎没有挤掉正常行的分辨率。**这不是 bug**；如果以后要省动态范围，
  可以在导出前把这 384 行清零（本版没做，因为收益 <5%）。
* 训练不用 `<eos>`/未知符：id 256..511 只是"永不出现"的类。

## 4. 训练流程

```powershell
$py = "C:\Users\DUANboyang\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"

# 训练（产出 trained.npz；--minutes 到点会截断并保存，本版实际跑了 2210 步）
Start-Process -FilePath $py -Wait -ArgumentList 'tools\tessera\train.py --phase float --steps 6000 --minutes 25 --out tools\tessera\trained.npz'

# 之后：重新量化 + 导出 + golden + 自检；再生成 hex；再跑仿真
Start-Process -FilePath $py -Wait -ArgumentList 'tools\tessera\run_all.py'
Start-Process -FilePath $py -Wait -ArgumentList 'tools\tessera\make_hexmem.py'
pwsh -File scripts\sim.ps1
```

* `trained.npz` 的键名与 `quantize.build_weights()` 返回的字典**完全一致**
  （`emb` / `L0.wq` … `L1.down` / `L0.g1`…`L1.g2`，形状见 `ref_int.LAYOUT`），
  值是**量化前**的 float 权重；`build_weights()` 存在 `trained.npz` 时加载它，
  再用同一套 `quantize_tensor` 落到 int4/int8。文件不存在时退回原来的随机种子逻辑
  （向后兼容，已实测 `权重来源=随机权重 seed=20261207`、参数量 393,728 不变）。
* 训练侧的小工具：
  * `--check-ref`：验证 torch 整数前向 == `ref_int`（逐位）；
  * `--eval`：打印部署口径 / fp32 口径的 val loss 与准确率、emb 分组统计、生成样例；
  * `--simple`：诊断用（关掉 SH/表），只用来定位瓶颈，产物不可上板。

loss 曲线（`results/train_float.log`，每 100 步一行；loss 是"逐 token 减均值 +
固定温度"后的 CE，起始 ≈ ln512 = 6.24）：

```
  step   100  loss 6.0897  lr 3.0e-04    24.0s (4.2 it/s)
  step   200  loss 3.1180  lr 3.0e-04    44.1s (4.5 it/s)
  [val @  500] loss 2.7519 acc 25.64%
  step  1000  loss 2.7042  lr 2.8e-04   302.9s (3.3 it/s)
  [val @ 1500] loss 2.7004 acc 27.52%
  step  2000  loss 2.7325  lr 2.3e-04  1272.7s (1.6 it/s)   ← 机器上有别的负载，速度往下掉
  step  2200  loss 2.7387  lr 2.2e-04  1487.6s (1.5 it/s)
  [time] 到 25.0 分钟上限，停在 step 2210
[val] 同温度口径 loss 2.7417 acc 27.97%
```

（上面这次跑的时候 `--out` 还是 `trained_a.npz`，交付时改名成 `trained.npz`；两者内容相同。）

## 5. 量化与验收

* emb 保持 int8（`scale=max|w|/127`）、其余 14 个矩阵 per-tensor int4
  （`scale=max|w|/7`）、γ 不量化（int8，Q7）；这些都没改，见 `quantize.py`。
* per-channel 表：`quantize.calibrate()` 在 `CALIB_PROMPT=b"tessera!"` 上跑 10 趟，
  逐行 `MUL/SH` + `SH_ADD/SH_AV` 全部按原流程重新标定；本次 `SH_ADD` 的额外右移
  是 **4**（残差 rms 压到 ≤32 的代价，分支 add 变成 ±7）。
* 验收（`results/python_selftest.log`）：
  * int vs fp32（实数口径）余弦 **1.0000**（阈值 0.99）
  * 8 步 argmax 与 fp32 一致 **8/8**
  * `run_all.py` 7 项自检全 PASS；`sim.ps1` `ALL PASS`（含 `tb_model E2E PASS`）
* 为什么把演示 prompt 从 `b"tessera!"` 改成 `b"First:\n\n"`：训练语料是英文，
  `"tessera!"` 不在分布内，训练后的模型把它当"一段话结束"，接下来连发换行
  （NGEN=48 → 屏幕上看起来是 48 个空白字符）；换成英文种子后能直接看到
  训练出来的 `An he the ...`。`prompt.mem` 是数据文件，不涉及 RTL；
  改完 `run_all.py`/`make_hexmem.py` 重新生成即可。
* 受同一个改动影响，`tb/tb_axil.sv` 里原来硬编码的"首 token == 0x21（随机权重的
  `!`）"改成了新 golden 的首 token `0x41 'A'`，tb 自己通过 AXI 写口的 prompt 也从
  `"tessera!"` 换成 `"First:\n\n"`。这是**测试期望值**跟着数据走（tb 里只有这一处
  是模型相关的断言，其余 33 项是寄存器/总线语义），`tb_model` 的逐值对拍没有放松。

## 6. 已知限制（为什么最好也就到这儿）

1. **注意力分数饱和**：`s = sat8((Q·K) >> 2)`，而 int8 的 q/k 平均 |·|≈65，
   16 维点积 ~10⁴，右移 2 位后仍然远超 127 —— 实测 **98.1% 的分数被 sat8 饱和**
   （L0 98.1%、L1 99.1%）。饱和后 `sat8` 的梯度为 0，等于**注意力分数学不动**，
   只剩"哪些位置点积为正"的 1 bit 选择。这是本模型接近 bigram 的主因
   （1 字节基线 23.44% → 64 字节上下文 27.89%，只多 4.5 个点）。
   修法在 CONTRACT/RTL 侧：把 `SCORE_SH` 加大（比如 6–8）或把 q/k 的量级压下来；
   本任务边界不动 RTL，所以没做。
2. **Pow2-RMSNorm 的 bit 预算**：`k = bitlen(Σx²) − 7` 等效于除以 ~2r²，而正常
   RMSNorm 除以 r，于是 norm 输出幅度 ≈ γ/(2r)（γ≤127）。实测残差 rms≈15–22、
   norm 输出 max|·|≈37–67，即每维 3–4 个有效电平；`RMS_TARGET=32` 把分支
   add 又压到 ±7，两个方向都紧。这也是 `k` 该取"半个指数"的原因，同样属于
   CONTRACT 级改动。
3. **logits 量纲 ~10³**：emb 是 int8（max 127）、激活也是 int8 量级，
   `logits = xn @ embᵀ` 天然是 10³。板上只取 argmax（尺度不变），不是问题；
   但直接算 cross-entropy 会 one-hot 饱和，训练时必须"减逐 token 均值 + 固定温度"
   （两者都不改变 argmax / 余弦），见 `_normed_ce`。
4. **贪心解码会掉进不动点**：即使 val 准确率 28%，argmax 自回归几十步后也会稳定
   在 `"the "` 循环（bigram 模型的最强转移）。板上是确定性 argmax、没有采样，
   所以这是预期行为；要更像人写的文本，得先修 1、2 两个架构限制。
5. 训练用 CPU（4 线程）；机器上有别的负载时速度在 1.5–7 it/s 之间波动。

---

# 7. 待改进：两处 RTL/量化参数（已定位，未实施）

> 来源：2026-12-09 训练后实测。这两条是**模型质量的天花板**，不是训练不足。
> 两条都不改结构，属参数级修改；但都要重跑量化标定 + 重新出比特流。

## 7.1 注意力分数饱和：`SCORE_SH` 2 → 6~8

**现象（实测）**

```
sat8((Q·K) >> 2) 的饱和比例：L0 = 98.1%，L1 = 99.1%
```

int8 的 q/k 平均幅值约 65，16 维点积可到 10⁴ 量级；`>>2` 后仍远超 ±127，**几乎全部被截断**。
饱和点梯度为 0 → 注意力权重学不动 → 模型退化成 bigram+（贪心解码几十步后稳定在 `"the "` 循环）。

**改哪里**

| 文件 | 位置 | 改法 |
|---|---|---|
| `rtl/sched.sv` | 注意力分数计算处（`(Q·K)` 后的右移常量） | `>> 2` → `>> 6`（先试 6，饱和率仍 >20% 再加到 8） |
| `tools/tessera/ref_int.py` | `SCORE_SH = 2` | 同步改 6 |
| `CONTRACT.md` | §2.6 注意力分数 | 更新公式与说明 |

**改完必须做的回归**

1. `python tools\tessera\run_all.py`（重新标定 SH / per-channel 表、重生成 `mem/`、`golden.json`、`params.svh`）
2. `python tools\tessera\make_hexmem.py`
3. `pwsh -File scripts\sim.ps1` → 必须 `ALL PASS`，`tb_model` 逐值相等
4. `vivado.bat -mode batch -source scripts\bd.tcl` 重出比特流

**验收指标**：注意力分数饱和率降到 20% 以下；训练准确率应显著高于 bigram 基线 23.44%。

## 7.2 Pow2-RMSNorm 的指数取半：`k = (bitlen(Σx²) − 7) / 2`

**现象**

现在的 `k = max(0, bitlen(Σx²) − 7)` 等效于**除以 r²**（r 为均方根），而正确的归一化是**除以 r**。
后果：norm 输出只剩 **3~4 个电平**（理想应 6~8），后续所有层都在极低有效位下工作；
实测 `RMS_TARGET=32` 就是为了掩盖这个问题而把残差 add 压到 ±7。

**改哪里**

| 文件 | 位置 | 改法 |
|---|---|---|
| `rtl/tess_pkg.svh` / `rtl/norm_pow2.sv` | `ksh` 的计算 | `k = (bitlen(ss) - 7) >> 1`（奇数时向上/向下取整需与 Python 严格一致） |
| `tools/tessera/ref_int.py` | `_norm()` | 同上，保持位精确 |
| `tools/tessera/quantize.py` | `calibrate()` 的 `RMS_TARGET` | 改完后可把 32 调回 128（甚至去掉），观察饱和率 |
| `CONTRACT.md` | §2.4 Pow2-RMSNorm | 更新公式 |

**风险**：γ（`A_L*_G*`）的有效范围要重新标定；`SH_ADD` 可能回到 0，需重新验证残差饱和率。

**验收指标**：norm 输出的电平数 ≥ 6；残差饱和率 < 1%；量化后与 fp32 余弦 ≥ 0.99。

## 7.3 建议的实施顺序

1. 先做 **7.1**（只改一个常量 + 重新标定），验证注意力是否真的"活"了
2. 再做 **7.2**（涉及 γ 与 SH_ADD 的连锁标定，风险更大）
3. 每步都保留 `sim.ps1 ALL PASS` 与端到端逐值相等这两条红线

## 7.4 参考：这些改动**不**涉及

- 不改模型结构（层数/维度/头数/词表）
- 不改 AXI、LCD、UART
- 不改 `sched` 的调度顺序，只改分数缩放与 norm 移位
