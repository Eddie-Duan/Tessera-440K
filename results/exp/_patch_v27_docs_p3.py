# -*- coding: utf-8 -*-
"""v27 docs patch part 3: README §3 table + Python 自检数字 + §6 items. (12/17 01:05)"""
from pathlib import Path
T = Path(__file__).resolve().parents[2]
p = T/"README.md"
s = p.read_text(encoding="utf-8")
rep = [
 ("| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144`（cycles=2192） |",
  "| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144`（cycles=1412） |"),
 ("| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=100） |",
  "| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=44） |"),
 ("| `tb_norm` | 归一化（v27 精确 RMSNorm，3 token × 128 维 + 13 个 T 边界） | `[PASS] 84/84` |",
  "| `tb_norm` | 归一化（v27 精确 RMSNorm，3 token × 128 维 + 13 个 T 边界） | `[PASS] 84/84`（cycles=387） |"),
 ("| `tb_softmax` | softmax 行 | `[PASS] 16/16` |",
  "| `tb_softmax` | softmax 行 | `[PASS] 16/16`（cycles=200） |"),
 ("| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 1,538,585） |",
  "| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 1,002,549） |"),
 ("| `tb_axil` | AXI-Lite 寄存器/FIFO/LCD/采样路径/9-bit 协议/去 token 化 | `[PASS] 113/113` |",
  "| `tb_axil` | AXI-Lite 寄存器/FIFO/LCD/采样路径/9-bit 协议/去 token 化/DBG T 槽 | `[PASS] 118/118` |"),
 ("Python 位精确参考模型（`tools/tessera/ref_int.py`）自检（`results/_run_all_v21_lead.log`，exit 0）：",
  "Python 位精确参考模型（`tools/tessera/ref_int.py`）自检（v27：`results/exp/deploy_v27_run_all.log`，exit 0）："),
 ("- 确定性：两次运行 logits md5 一致（`baaadab5e89a`）✓",
  "- 确定性：两次运行 logits md5 一致（`6fe6eb4b0c2f`）✓"),
 ("- 与 fp32 模型余弦 **0.9997 / 0.9998（同网格）**、末步 argmax 一致 **11/12** ✓（BPE-int8 权重 `trained.npz`）",
  "- 与 fp32 模型余弦 **0.9990 / 0.9986（同网格）**、末步 argmax 一致 **10/12** ✓（v27 BPE-int8 权重 `trained.npz`）"),
 ("1. **流水化到 load/run 对齐即止**：v22 后 gemm_row 每 8 MAC 1 拍（峰值 8 MAC/cycle）；v23 双缓冲后 K=128 行 load 32 拍 = run 32 拍；只剩 LM Head 仍 3 拍/组未流水。换来的是每个模块都能被逐字节验证。",
  "1. **流水化到瓶颈即止**：v22 后 gemm_row 每 8 MAC 1 拍（峰值 8 MAC/cycle）；v23 双缓冲后 K=128 行 load 32 拍 = run 32 拍；v25 后 LM Head 2 拍/切片；v26 后 softmax 流水。v27 decode 109.6k 拍/token ≈ GEMM 76% + LM Head 15% + attn 6%；GEMM 已到 32-bit 权重口下限（98,432 拍）的 90%，再上台阶要 64-bit 权重口（C）。换来的是每个模块都能被逐字节验证。"),
 ("   这是规模上限而非 bug，下一轮方向见 `docs/90_experiment_report.md` §13.9 / §20）。",
  "   这是规模上限而非 bug；v27 已按结构消融把数值结构主因修掉（精确 RMSNorm，bpb −0.14~−0.17），下一步见 `docs/90` §21–§22）。"),
 ("8. **吞吐仍可再上台阶**：v26 decode 108.1k 拍/token（2.16 ms @50 MHz，实测 456 tok/s）、prefill(12) 244.5k 拍（4.89 ms）、prefill(32) 13.4 ms；E6 双缓冲/LM Head 流水/softmax 流水",
  "8. **吞吐仍可再上台阶**：v27 decode 109.6k 拍/token（2.19 ms @50 MHz，实测 456 tok/s）、prefill(12) 245.4k 拍（4.91 ms）、prefill(32) 13.44 ms（较 v21 提速 decode 2.6×、prefill 8.9×）；E6 双缓冲/LM Head 流水/softmax 流水已做"),
]
n = 0
for a, b in rep:
    if a in s:
        s = s.replace(a, b, 1); n += 1
p.write_text(s, encoding="utf-8")
print("README p3 replacements:", n, "/", len(rep))
