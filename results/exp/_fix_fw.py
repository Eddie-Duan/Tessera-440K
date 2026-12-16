import io, os
p = "sw/tess_main.c"
s = io.open(p, encoding="utf-8").read()
old = """        /* ---------------- 3. \u542f\u52a8\uff08TTFT \u4ece START \u5199\u5165\u524d\u5f00\u59cb\u8ba1\u65f6\uff09 ---------------- */
        XTime_GetTime(&t_start);
        /* start \u524d\u5148\u6392\u7a7a TOKEN FIFO\uff08\u4e0a\u4e00\u6b21\u8fd0\u884c\u6b8b\u7559\u4f1a\u88ab\u8bef\u5f53\u6210\u672c\u6b21\u524d\u51e0\u4e2a token\uff09\uff1b
         * v21\uff1abit9=1 \u8868\u793a\u7a7a */
        for (i = 0; i < 64u; i++) {
            if (tess_rd(TESS_TOKEN) & TOKEN_EMPTY) { break; }
        }
        tess_wr(TESS_CTRL, TESS_GEN_CTRL);
        xil_printf("[4] start, CTRL=0x%08x mode=%s\\r\\n",
                   (unsigned)tess_rd(TESS_CTRL), TESS_GEN_MODE);
"""
new = """        /* ---------------- 3. \u542f\u52a8\uff08TTFT \u4ece START \u5199\u5165\u524d\u5f00\u59cb\u8ba1\u65f6\uff09 ---------------- */
        /* start \u524d\u5148\u6392\u7a7a TOKEN FIFO\uff08\u4e0a\u4e00\u6b21\u8fd0\u884c\u6b8b\u7559\u4f1a\u88ab\u8bef\u5f53\u6210\u672c\u6b21\u524d\u51e0\u4e2a token\uff09\uff1b
         * v21\uff1abit9=1 \u8868\u793a\u7a7a */
        for (i = 0; i < 64u; i++) {
            if (tess_rd(TESS_TOKEN) & TOKEN_EMPTY) { break; }
        }
        /* \u8fd9\u884c\u6253\u5370\u653e\u5728 t_start \u4e4b\u524d\uff1axil_printf \u963b\u585e\u5f0f\u5199 UART\uff08~2 ms\uff09\uff0c\u82e5\u653e\u5728
         * t_start \u4e4b\u540e\u4f1a\u88ab\u7b97\u8fdb TTFT\uff08\u89c1 docs/90 \u00a718.4 \u7684\u201c\u6253\u5370\u74f6\u9888\u201d\uff09\u3002 */
        xil_printf("[4] start, CTRL=0x%08x mode=%s\\r\\n",
                   (unsigned)TESS_GEN_CTRL, TESS_GEN_MODE);
        XTime_GetTime(&t_start);
        tess_wr(TESS_CTRL, TESS_GEN_CTRL);
"""
assert old in s, "old block not found"
s2 = s.replace(old, new)
tmp = "sw/tess_main.c.tmp"
io.open(tmp, "w", encoding="utf-8", newline="\n").write(s2)
os.replace(tmp, p)
print("patched ok; len", len(s), "->", len(s2))
