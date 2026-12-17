# v28 / C 方案：64-bit 权重口（6×16,384×32 权重 ROM）——接口与数据格式契约

状态：probe4 已证明 6 个 16,384×32 数组（不同内容）→ **96 RAMB36 + 64 LUT**（同现 3×32,768×32 的 96 块）。
`results/synth_int8rom4/util.rpt`：`RAMB36=96`。目标：decode ~108k → ~58k 拍/token（1.86×），prefill −4.3%。

## 1. 数据格式（唯一真值仍是 mem/w.mem 的 393,216 字节 int8 平铺流）

64-bit 字 k = 0..49,151（**k = 字节偏移 b >> 3**）。字内字节 lane i = b[2:0]（小端）：
`word64[k] = {b[8k+7],…,b[8k]}`，即 `lo32 = {b[8k+3..8k]}`, `hi32 = {b[8k+7..8k+4]}`。

映射到 6 个 32-bit 数组 `w0..w5`（各 16,384 字）：
```
pair = k >> 14 (0..2)      off = k & 0x3FFF (0..16,383)
w[2*pair  ][off] = lo32    w[2*pair+1][off] = hi32
```
等价：数组 j ∈ {0..5} 的第 i 行 = 32-bit 字 = `b[8*((j>>1)*16384+i) + 4*(j&1) .. +3]` 小端。
文件 `mem/hex/w0.mem..w5.mem`：各 16,384 行 × 8 hex（32-bit 字，小端字节）。旧的 w0/w1/w2.mem 写法废弃（同文件名，内容变了）。

## 2. 读口（tess_axil / tess_top）
- `waddr` = **[15:0]**（= k 本身：`pair=waddr[15:14]`, `off=waddr[13:0]`），`wdata` = **[63:0]**。
- 6 个数组声明 `(* rom_style = "block" *) logic [31:0] wm0..wm5 [0:16383];`，各自 `$readmemh("mem/hex/wN.mem", wmN)`。
- 同步读（**禁止**在一个表达式里直接三选一；用寄存选择位）：
  ```
  always_ff @(posedge clk) begin
    wq0 <= wm0[waddr[13:0]]; ... wq5 <= wm5[waddr[13:0]];
    wsel_r <= waddr[15:14];
  end
  assign wdata_r = (wsel_r==2'd0) ? {wq1,wq0} : (wsel_r==2'd1) ? {wq3,wq2} : {wq5,wq4};
  assign wdata = wdata_r;   // 1 拍延迟（与旧 32-bit 口相同：地址拍 → 数据下一拍）
  ```
- sched 的 `c_waddr`（emb/LM 直读）与 `gemm_row.waddr` 都改成 16/64-bit；sched 的 `waddr` 输出 16-bit、`wdata` 输入 64-bit。

## 3. 权重基址：64-bit 字偏移 = A_*/8（= AN_*/2）
`localparam logic [15:0] AEW = A_EMB/8;` 其余同理：WQ0=8192, WK0=10240, WV0=10752, WO0=11264, GATE0=13312, UP0=18432, DOWN0=23552, WQ1=28672, WK1=30720, WV1=31232, WO1=31744, GATE1=33792, UP1=38912, DOWN1=44032, total=49152。
- 行基址单位 = 64-bit 字：行 = K/8 字（128→16，320→40）。
- FFN 分块（每块 ≤128 行，128×16=2048 字）：`wb_gate_ch = wb_gate + gch*2048`，`wb_up_ch = wb_up + gch*2048`。
- `gemm_row` 参数 `wbase` = 64-bit 字地址 [15:0]；`KMAXW` 仍是"行缓冲条目数"（条目=64-bit 字），`TROWS` 不变。
- `sched.g_wbase` → [15:0]；`gemm_waddr` → [15:0]；`waddr` mux：`4'd1: gemm_waddr; 4'd5: c_waddr; default 16'd0`。

## 4. gemm_row（载入 1 条目/拍）
- 端口：`output logic [15:0] waddr; input logic [63:0] wdata; input logic [15:0] wbase;`
- `kw8 = klen[9:3]`（= K/8 = 每行 64-bit 字数 = 条目数）不变；删除 `rw32`（不再需要）。
- 载入器：每拍把 `wdata` 整字写入 `wb{ld_r[1:0]}[{ld_r[2], ld_j[5:0]}]`（wb0..wb3 各 [0:2*KMAXW-1] 未变；`{parity, entry}` 7 位）；`ld_j` 0..kw8−1；行完成条件 `ld_j == kw8-1`：`ld_j<=0; ld_base<=ld_base+kw8; rdy_cnt++; if (ld_r+1<nrows_r) ld_r++ else ld_arm<=0;`
- `ld_base`、`wbase_r` → [15:0]；`waddr` 组合：
  ```
  st==S_IDLE: if (start) waddr = wbase;
  else if (ld_arm):
    if (ld_stall) waddr = wbase_r + ld_base + {8'd0, ld_j};
    else if ((ld_j + 8'd1 < kw8) || ({2'b0,ld_r}+9'd1 < nrows_r)) waddr = wbase_r + ld_base + {8'd0, ld_j} + 16'd1;
    else waddr = wbase_r + ld_base + {8'd0, ld_j};
  ```
- `mul_b/shn_b` 仍在 `ld_j==0` 锁存（不变：`mulrom[trow_r + ld_r]`）。
- runner（S_RUN/S_WR/双缓冲/4 行并行/反压）**逐位不变**（`kw8` 等不变；`rb_idx={n[2], t-2}` 不变）。
- 新拍数公式（`E = klen/8 = kw8`，`nq = ceil(nrows/4)`）：
  - 一般：`4*E + (nq-1)*max(4*E, nt*(E+4)) + nt*(E+4)`
  - nt==1：`4*E*nq + (E+4)`
  - 例：K=128,nt=1,nrows=128 → 4*16*32+20 = 2068；K=128,nt=1,nrows=32 → 64*8+20 = 532；K=320,nt=1,nrows=128 → 160*32+44 = 5164；rand 相位 klen=320,nrows=16(nq=4),nt=3 → 160+3*160+132 = 772。

## 5. sched / emb / LM Head
- emb 载入（每 token 16 个 64-bit 字，X 区每 token 16 字）：新流程（2 拍/字）：
  - `S_E0` 不变（`if (ei==nt) → S_NEXT else paddr<=ei; st<=S_E1`）
  - `S_E1`：`etok <= (gen_cnt==0)?pdata:tok_cur; if (gen_cnt==0) lfsr <= lfsr ^ {23'd0,pdata}; c_waddr <= AEW + etok*16; ew <= '0; st <= S_E2;`
  - `S_E2`：空拍 `st <= S_E3;`（让 wdata 到位：c_waddr 在 E1 登记 → E2+1 拍后有效）
  - `S_E3`：`c_wraddr <= xb15 + ei*16 + ew; c_wrdata <= wdata; c_wrsel <= 8'hFF; c_wr_en <= 1'b1; c_waddr <= AEW + etok*16 + ew + 16'd1; if (ew==15) begin ew<=0; ei<=ei+1; st<=S_E0; end else begin ew<=ew+1; st<=S_E2; end`
  - S_E4/S_E5 不再使用（保留 enum 无妨）。`ewr` 可不再用。
- LM Head（1 轮 8 乘积/64-bit 字；每行 17 拍）：
  - 声明：`mp[0:7]` 仍 `logic signed [15:0]`；`msum = mp[0]+…+mp[7]`（`logic signed [19:0] msum`，替代 msum_lo/msum_hi）。
  - `S_M0/S_M1/S_M1B` 不变（取 xl[0..15]）。
  - `S_M2`：`if (mn==512) …采样/FIN… else begin mk<=0; macc<=0; for i 0..7 mp[i]<=0; c_waddr <= AEW + mn*16; st<=S_M3; end`
  - `S_M3`：`mk<=0; macc<=0; for i 0..7 mp[i]<=0; c_waddr <= AEW + mn*16 + 16'd1; st<=S_M4;`
  - `S_M4`（每拍处理 wdata = 第 k 个 64-bit 权重字，`k = mk[3:0]`）：
    ```
    for (int i=0;i<8;i++) mp[i] <= $signed(xl[mk[3:0]][i*8 +: 8]) * $signed(wdata[i*8 +: 8]);
    macc <= macc + msum;
    mk <= mk + 1'b1;
    c_waddr <= AEW + mn*16 + ((mk >= 7'd13) ? 16'd16 : ({9'd0, mk} + 16'd2));
    if (mk == 7'd15) st <= S_M4B;   // 否则留在 S_M4
    ```
  - `S_M4B`：`automatic logic signed [31:0] la = macc + msum;` 其余（lg/PB/argmax/perf）不变；`mn <= mn+1; macc<=0; for i 0..7 mp[i]<=0; if (mn==511) st<=S_M2; else begin mk<=0; c_waddr <= AEW + (mn+1)*16 + 16'd1; st<=S_M4; end`
  - 说明：行首 `S_M2/S_M3` 只在第一步（mn=0）走；之后 `S_M4B` 直接回 `S_M4`（word0 已由上一行 S_M4(k=15) 预取，word1 由 S_M4B 发）。
- `c_waddr` → 16-bit；`AEW = A_EMB/8`。
- DBG（tess_axil，`ifdef TESS_DBG`）：`f_wmem(a)` 改为 16-bit 地址 → 64-bit：`f_wmem(k) = {wm_{2p+1}[off], wm_{2p}[off]}`；`f_wmem64(e)` = `f_wmem(e)`（保留名字，tb 用）；`dbg_waddr_d` → [15:0]；槽 0..15 仍存 `{waddr[15:0], wdata_r[15:0]}`（waddr 现在 16-bit；首条 WQ 地址 0x2000，wdata_r 低 16 位）。`dq_pd = {dbg_waddr_d[15:0], wdata_r[15:0]}` 不变。
- `tess_top.sv` 同 tess_axil 的 ROM/读口改法（waddr[15:0]、wdata[63:0]、6 数组）。
- `rtl/mem_probe.sv` 仅 `scripts/synth_mem.tcl` 用（独立旧探针）→ 改成 wm0..wm5/16 位或保持不参与构建；不参与 bd 构建。

## 6. tools / bd.tcl / tbs
- `tools/tessera/make_hexmem.py`：w 段改为 6×16,384×32（`write_hex32(OUT/w{a}.mem, arr[a])` a=0..5）；其它（gram/rope/silu/prompt/detok/mul/sh）不变；打印新格式说明。
- `scripts/bd.tcl`：`stage_mem_all_runs` 两处文件列表改为 `{w0.mem w1.mem w2.mem w3.mem w4.mem w5.mem gram.mem detok.mem}`（`src_w` 检查 w0.mem 可留）；注释更新。
- tb：
  - `tb_gemm_row.sv`：`WW`→ 6 数组各 16,384；`wbase`=64-bit 字偏移（默认 0x... 可仍 70000？不：>49151 越界 → 改小如 `wbase=17'd0` 或 `17'd8`；建议 `wbase=16'd0` 或测试跨 pair 的地址，如 `wbase=16'd16376`（跨 pair0→pair1 边界）；权重模型：`wm[0..5][0:16383]`，读 `wdata_r <= {wm[2p+1][off], wm[2p][off]}`，`waddr[15:14]=pair, [13:0]=off`；`wrd64(k)` 返回 64-bit 字，字节 lane = (k*8 + b)；参考模型用字节权重 `byte(k,b)`；`exp_cycles` 用新公式；其余（随机/定向/饱和/写法）不变。amem 写模型不变（wrdata/wrsel）。
  - `tb_gemm_simple.sv`：同权重模型（小数组）。
  - `tb_model.sv` / `tb_sample.sv` / `tb_cycles.sv`：`$readmemh` 6 文件、6 数组 16,384；`wdata 64-bit`；`wdata_r <= {wm[2p+1][off],wm[2p][off]}`；`waddr[15:0]`。
  - `tb_axil.sv`：DBG ROM 槽检查：`rom_a`/`f_wmem` 改 16-bit/64-bit；首条 WQ 地址 0x2000（RAM 首 16 字 = 0x2000..0x200F）；emb 槽 16/17 = `f_wmem64(36*16)[63:0]`（仍 16 字/行 → `EMB_E_F = 36*16` 不变，但语义从"32-bit 字对的 64-bit 索引"变为"64-bit 字索引"，数值相同 ✓）；检查 `{addr, data[15:0]}` 与 `f_wmem(addr)[15:0]`。
  - tb 不改的部分：`tb_model`/`tb_sample` 金标（v27 权重不变，逐位一致）、tb_norm/softmax/kv/uart/lcd/cycles 的幅度断言（周期数断言若存在：`tb_axil` CYCLES 范围下限/上限按 v28 会变小 → 需检查 tb_axil 的 CYCLES 断言范围（旧 0.2M–2M）仍成立；`tb_gemm_row`/`tb_gemm_simple` 的 exp_cycles 断言必须更新）。

## 7. 预期时钟/面积
- ROM 96 RAMB36 + 其它 ~20.5 → ~116.5/140（与 v27 相当）；LUT 预计 +0.3k（wdata mux 64-bit 2 级 mux + gemm_row 64-bit 写入 mux）；WNS 主要看 64-bit `wdata_r` 的 mux → 8:1? 实际 3:1 64-bit mux，前后加寄存（wq/wsel_r 后 mux 进 reg? 现在 mux 是组合输出 wdata_r? 原为 assign wdata_r = mux(wq0..2, wsel_r) → 组合；wdata 到 gemm_row 的 S_RUN 乘法/写 wbuf 路径。64-bit 3:1 mux 约 2 级 LUT；应仍满足 50 MHz（WNS 2.381）。若时序差可在 mux 后加一拍（会改延迟 → 不建议；先看结果）。

## 8. 验证清单
1. `make_hexmem.py` → w0..w5（16,384 行）；`check_wmem.py`（新写，results/exp/）从 w0..w5 还原 393,216 字节与 mem/w.mem 逐字节相等 + 随机抽查 word k 的字节序。
2. `python tools/tessera/check_i8_torch.py`（Python 参考不变）：PASS（金标无关）。
3. `pwsh -File scripts/sim.ps1`：10 个 tb ALL PASS；记录新周期（tb_gemm_row cycles=772；tb_gemm_simple=?；tb_model 总拍/步拍；tb_sample 金标同 v27 [61,98,121,73,109,163,108,79]；tb_axil 113/113+）。
4. cycles 直方图：改 `tb_cycles` 后跑 `run_cycles.ps1` → 新 prefill/decode 分解。
5. Vivado 构建 → WNS/资源；上板 5/5 48/48 + 采样 + E1/E2；文档 + commit/push。
