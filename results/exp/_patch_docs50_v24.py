import io, os
p = "docs/50_technique.md"
s = io.open(p, encoding="utf-8").read()
old1 = "1. **吞吐**：v23 后 prefill 每 token 59.9k 拍（权重流下限 49,216 拍 ×1.22）、decode 117.7k 拍/token（GEMM 70% + LM Head 21.8% + attn 5.5%）；decode 已是 load/run 对齐后的固定成本，比 systolic 阵列仍低一个数量级；prefill 要再上台阶只能靠跨 token 复用（E5）。"
new1 = "1. **吞吐**：v24 后 prefill 每 token 22,498 拍（GEMM 12,685 + attn 4,857 + LM Head 2,137 + SwiGLU 1,680 + 其余 ~960；GEMM 已到“每拍 4 行 × 8 MAC”的激活读口上限，下一台阶是 attn 行并行 4 行与 LM Head 流水）、decode 117.7k 拍/token（GEMM 70% + LM Head 21.8% + attn 5.5%）；decode 仍是 load-bound 固定成本，比 systolic 阵列低一个数量级。"
assert old1 in s
s = s.replace(old1, new1)
old2 = "4. **时序余量**：v23 实现后 WNS +2.691 ns（post-synth +5.819）；时序/资源见 docs/20_verify.md §12、`results/bd_vivado_v23.log`。"
new2 = "4. **时序余量**：v24 实现后余量见 docs/20_verify.md §13 与 `results/bd_vivado_v24.log`（v23 为 WNS +2.691 ns / post-synth +5.819）。"
assert old2 in s
s = s.replace(old2, new2)
old3 = "剩余：E5（4-token prefill，预期 prefill 再 ~2.5–3×）、LM Head 流水（~8%）、E7 合并。"
new3 = "**E5 已做完**（v24 行并行 4 行/拍：prefill 2.65× → 269,977 拍；decode 不变）；剩余：attn 行并行 / LM Head 流水（~8%）、E7 合并。"
assert old3 in s
s = s.replace(old3, new3)
tmp = p + ".tmp"
io.open(tmp, "w", encoding="utf-8").write(s)
os.replace(tmp, p)
print("patched ok", len(s))
