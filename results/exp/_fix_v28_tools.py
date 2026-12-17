# -*- coding: utf-8 -*-
"""v28 工具自检/常量对齐：6×16,384×32 ROM 数组约定（ref_int / export_mem / run_all）。12/17"""
from pathlib import Path

T = Path(__file__).resolve().parents[2]
def patch(rel, reps):
    p = T / rel
    s = p.read_text(encoding="utf-8")
    n = 0
    for a, b in reps:
        if a in s:
            s = s.replace(a, b, 1)
            n += 1
        else:
            print(f"  MISS {rel}: {a[:60]!r}")
    p.write_text(s, encoding="utf-8")
    print(f"{rel}: {n}/{len(reps)} replacements")

patch("tools/tessera/ref_int.py", [
    ("# 32-bit 字个数（= AN_TOTAL）；3 个 32,768 深的数组恰好铺满 98,304 字",
     "# 32-bit 字个数（= AN_TOTAL）；6 个 16,384 深的数组恰好铺满 98,304 字"),
    ("WROM_DEPTH = 32768                                       # 每个 32-bit 数组的深度",
     "WROM_DEPTH = 16384                                       # 每个 32-bit 数组的深度（v28+ 6 数组同址拼 64-bit）"),
    ("N_ARRAYS = 3                                             # 3 个 32-bit 平铺 ROM 数组\n"
     "ARRAY_DEPTH = WROM_DEPTH                                 # 每数组 32,768 字",
     "N_ARRAYS = 6                                             # 6 个 32-bit 平铺 ROM 数组（v28+ 64-bit 权重口）\n"
     "ARRAY_DEPTH = WROM_DEPTH                                 # 每数组 16,384 字"),
])

patch("tools/tessera/export_mem.py", [
    ("    \"32-bit 字（mem/hex/w0..w2.mem）：w32[k] = {b[4k+3],b[4k+2],b[4k+1],b[4k]}（小端），\"\n"
     "    \"共 98,304 字；数组 a = k>>15（0/1/2）、地址 addr = k[14:0]，各 32,768 行 × 8 hex。\",",
     "    \"64-bit 权重口（v28+）：w0..w5 六个 16,384×32 数组，同址读 w_{2p}/w_{2p+1} 拼 64-bit 字\"\n"
     "    \"（低 32 = w_{2p}，高 32 = w_{2p+1}）；64-bit 字下标 k → pair = k>>14（0/1/2）、\"\n"
     "    \"off = k&0x3fff；各 16,384 行 × 8 hex。\","),
    ("        \"n_arrays\": 3, \"array_depth\": int(R.WROM_DEPTH), \"word_bits\": 32,",
     "        \"n_arrays\": 6, \"array_depth\": int(R.WROM_DEPTH), \"word_bits\": 32,"),
])

patch("tools/tessera/run_all.py", [
    (" 边界（AN_TOTAL=98,304，每数组 32,768 字，k>>15=a、k&0x7fff=addr）、A/AN 单位",
     " 边界（AN_TOTAL=98,304，6 数组 × 16,384 字，k>>14=pair、k&0x3fff=addr）、A/AN 单位"),
    ("hexmem（w0/w1/w2/gram）打包自洽", "hexmem（w0..w5/gram）打包自洽"),
    ("    # ---- 数组边界：3 个 32-bit 数组 × 32,768 字 = 98,304 字；k>>15=a、k&0x7fff=addr\n"
     "    req(R.N_ARRAYS == 3 and R.ARRAY_DEPTH == 32768\n"
     "        and R.N_ARRAYS * R.ARRAY_DEPTH == R.AN_TOTAL,\n"
     "        f\"数组 {R.N_ARRAYS}×{R.ARRAY_DEPTH:,} 字 = {R.N_ARRAYS * R.ARRAY_DEPTH:,} 字 = AN_TOTAL\"\n"
     "        \"（字下标 k → a=k>>15∈{0,1,2}、addr=k&0x7fff∈[0,32768)）\")",
     "    # ---- 数组边界：6 个 32-bit 数组 × 16,384 字 = 98,304 字；k>>14=pair、k&0x3fff=addr\n"
     "    req(R.N_ARRAYS == 6 and R.ARRAY_DEPTH == 16384\n"
     "        and R.N_ARRAYS * R.ARRAY_DEPTH == R.AN_TOTAL,\n"
     "        f\"数组 {R.N_ARRAYS}×{R.ARRAY_DEPTH:,} 字 = {R.N_ARRAYS * R.ARRAY_DEPTH:,} 字 = AN_TOTAL\"\n"
     "        \"（字下标 k → pair=k>>14∈{0,1,2}、addr=k&0x3fff∈[0,16384)；v28+ 同址拼 64-bit）\")"),
    ("        if w0 // R.ARRAY_DEPTH not in (0, 1, 2) or (w1 - 1) // R.ARRAY_DEPTH not in (0, 1, 2):",
     "        if w0 // R.ARRAY_DEPTH not in (0, 1, 2, 3, 4, 5) or (w1 - 1) // R.ARRAY_DEPTH not in (0, 1, 2, 3, 4, 5):"),
    ("        \"  * 32-bit 平铺 ROM：3 个数组 × 32,768 字（4 权重/字，小端 {b[4k+3..4k]}），\"\n"
     "        \"共 98,304 字 = AN_TOTAL = A_TOTAL/4；字下标 k → 数组 a=k>>15、地址 addr=k&0x7fff；\"\n"
     "        \"A_*=字节偏移、AN_*=A_*/4。\",",
     "        \"  * 64-bit 权重口（v28+）：w0..w5 六个 16,384×32 数组，同址读 w_{2p}/w_{2p+1} 拼 64-bit 字\"\n"
     "        \"（低 32 = w_{2p}、高 32 = w_{2p+1}），共 49,152 个 64-bit 字 = 393,216 B；\"\n"
     "        \"64-bit 字下标 k → pair=k>>14（0/1/2）、off=k&0x3fff；A_*=字节偏移、AN_*=A_*/4。\","),
    ("        f\"  * 总字节 393,216 + 512 = 393,728；数组边界 3×32,768 字；AN = A/4；\"",
     "        f\"  * 总字节 393,216 + 512 = 393,728；数组边界 6×16,384 字；AN = A/4；\""),
    ("        f\"输出：mem/w.mem {buf.size:,} 行、mem/gamma.mem 512 行、mem/hex/w0..w2 各 32,768 行 + \"",
     "        f\"输出：mem/w.mem {buf.size:,} 行、mem/gamma.mem 512 行、mem/hex/w0..w5 各 16,384 行 + \""),
])

# ---- hexmem 自检块整体替换（从注释行到 req 结束） ----
p = T / "tools/tessera/run_all.py"
s = p.read_text(encoding="utf-8")
start = s.index("    # ---- hexmem 打包自洽：w0/w1/w2")
end = s.index("    return ok, \"；\".join(msgs)", start)
new = '''    # ---- hexmem 打包自洽：w0..w5（6 数组 × 16,384 行 × 8 hex 小端；同址拼 64-bit 字）+ gram
    bad5 = []
    hexdir = ROOT / "mem" / "hex"
    arrs = []
    for ai in range(6):
        f = hexdir / f"w{ai}.mem"
        if not f.exists():
            bad5.append(f"缺 {f.name}")
            continue
        lines = [ln for ln in f.read_text(encoding="ascii").splitlines() if ln.strip()]
        if len(lines) != 16384 or any(not re.fullmatch(r"[0-9a-f]{8}", ln) for ln in lines):
            bad5.append(f"{f.name}: {len(lines)} 行/格式错")
            continue
        arrs.append(np.array([int(ln, 16) for ln in lines], dtype=np.uint32))
    if len(arrs) == 6:
        w64 = np.frombuffer(buf.tobytes(), dtype="<u8")
        if w64.size != 49152:
            bad5.append(f"w.mem 64-bit 字数 {w64.size} != 49,152")
        else:
            lo = (w64 & np.uint64(0xFFFFFFFF)).astype(np.uint32).reshape(3, 16384)
            hi = (w64 >> np.uint64(32)).astype(np.uint32).reshape(3, 16384)
            for pp in range(3):
                if not np.array_equal(arrs[2 * pp], lo[pp]) or not np.array_equal(arrs[2 * pp + 1], hi[pp]):
                    bad5.append(f"w{2 * pp}/w{2 * pp + 1} 还原字节流 != w.mem")
    gpath = hexdir / "gram.mem"
    if not gpath.exists():
        bad5.append("缺 gram.mem")
    else:
        glines = [ln for ln in gpath.read_text(encoding="ascii").splitlines() if ln.strip()]
        if len(glines) != 64 or any(not re.fullmatch(r"[0-9a-f]{16}", ln) for ln in glines):
            bad5.append(f"gram.mem: {len(glines)} 行/格式错")
        else:
            gw = np.array([int(ln, 16) for ln in glines], dtype=np.uint64)
            g8 = np.empty(R.GAMMA_BYTES, dtype=np.uint8)
            for j in range(8):
                g8[j::8] = ((gw >> np.uint64(8 * j)) & np.uint64(0xFF)).astype(np.uint8)
            if not np.array_equal(g8.astype(np.int64), gbuf.astype(np.int64)):
                bad5.append("gram.mem 还原字节流 != gamma.mem")
    # 旧 hex/w.mem 不应再存在
    if (hexdir / "w.mem").exists():
        bad5.append("旧的 mem/hex/w.mem 仍存在（int8 不再使用）")
    req(not bad5, "hexmem 自洽：w0..w5 各 16,384 行×8 hex（32-bit 小端；同址拼 64-bit 字）、gram 64 行×16 hex"
        "（64-bit 小端），还原字节流 == w.mem/gamma.mem；旧 hex/w.mem 已删"
        + ("" if not bad5 else "；" + "; ".join(bad5[:3])))
'''
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8")
print("run_all hexmem block replaced")
