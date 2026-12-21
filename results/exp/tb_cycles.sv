`timescale 1ns/1ps
// ============================================================================
//  tb_model.sv —— 整模型端到端对拍（RTL 版顶层，无 LCD）—— int8 权重格式
//
//  用与 tess_top 相同的存储模型载入 mem/hex/*.mem，跑 prompt（默认 12 token，
//  v21 BPE：mem/hex/prompt.mem = 9-bit token，一行一个 hex，默认 prompt
//  "It was the best of times, it was" = [39,93,162,121,62,409,149,287,355,170,83,135]）的
//  prefill，把 LM Head 的 512 个 logits 写 results/exp/_cyc_logits.txt；给出 +ng=N 时
//  继续 decode N 个 token，全部步骤的 logits 写 results/exp/_cyc_logits_all.txt。
//  之后由 tools/tessera/compare_e2e.py 与 results/vectors/golden.json 逐值比对，
//  结论写 results/e2e_compare.log。
//
//  运行：xsim snap_model -R [-testplusarg ng=7]
//
//  v28 权重格式（64-bit 权重口，results/exp/C_spec.md §1/§2）：
//    * 权重 = 393,216 B int8 平铺 → 49,152 个 64-bit 字 → 6 个 16,384 深的 32-bit 数组
//      wm0..wm5（mem/hex/w0.mem..w5.mem，8 hex/行）；64-bit 字 k：pair=k[15:14]、off=k[13:0]，
//      word64[k] = {wm[2*pair+1][off], wm[2*pair][off]}；
//    * waddr 16-bit = k（waddr[15:14]=pair, waddr[13:0]=off）；wdata 64-bit（1 拍延迟）；
//    * γ = mem/hex/gram.mem（GRAM_W 行×16 hex）；gaddr[6:0]（行 r*16+q，r=0..2*NLAYER-1 依次
//      L0_G1,L0_G2,...），gdata 64-bit（1 拍延迟）；AW/GRAM_W 由 tess_pkg 的形状参数推出。
//  v21 协议：token 9-bit（0=EOS，0..511）；prompt_rom/pdata 均为 9-bit。
// ============================================================================
`include "tess_pkg.svh"

module tb_cycles;
  `include "tess_pkg.svh"
  logic clk = 0;
  logic rst_n = 0;
  always #10 clk = ~clk;                 // 50 MHz

  localparam int WW = 16384;             // 每个 32-bit 权重数组的字数（6 个数组 = 98,304 字）
  localparam int AW = 1024 + 2*NLAYER*TMAX*4 + TMAX*16 + 64*(FFN/8);  // amem 字数（sched AMAX）
  localparam int MAXSTEP = 72;           // 最多记录 72 步（默认跑 8 步；长上下文验证用）

  // ---------------------------------------------------------------- 存储模型
  logic [31:0] wm0 [0:WW-1];
  logic [31:0] wm1 [0:WW-1];
  logic [31:0] wm2 [0:WW-1];
  logic [31:0] wm3 [0:WW-1];
  logic [31:0] wm4 [0:WW-1];
  logic [31:0] wm5 [0:WW-1];
  logic [63:0] gram [0:GRAM_W-1];
  logic [63:0] amem [0:AW-1];
  logic [63:0] cos_rom [0:255];
  logic [63:0] sin_rom [0:255];
  logic [63:0] silu_rom [0:31];
  logic [8:0]  prompt_rom [0:127];

  initial begin
    $readmemh("mem/hex/w0.mem", wm0);
    $readmemh("mem/hex/w1.mem", wm1);
    $readmemh("mem/hex/w2.mem", wm2);
    $readmemh("mem/hex/w3.mem", wm3);
    $readmemh("mem/hex/w4.mem", wm4);
    $readmemh("mem/hex/w5.mem", wm5);
    $readmemh("mem/hex/gram.mem", gram);
    $readmemh("mem/hex/rope_cos.mem", cos_rom);
    $readmemh("mem/hex/rope_sin.mem", sin_rom);
    $readmemh("mem/hex/silu_lut.mem", silu_rom);
    $readmemh("mem/hex/prompt.mem", prompt_rom);
    for (int i = 0; i < AW; i++) amem[i] = 64'd0;
  end

  // ---------------------------------------------------------------- sched 接口
  logic        start = 0, busy, done, token_valid;
  logic [8:0]  token_out;
  logic [6:0]  n_prompt;
  logic [7:0]  n_gen;
  logic [15:0] waddr;
  logic [63:0] wdata, wdata_r;
  logic [6:0]  gaddr;
  logic [63:0] gdata, gdata_r;
  logic [14:0] araddr, wraddr;
  logic [63:0] ardata, ardata_r, wrdata;
  logic [7:0]  wrsel;
  logic        wr_en;
  logic [7:0]  caddr, saddr;
  logic [63:0] cdata, sdata;
  logic [4:0]  silu_addr;
  logic [63:0] silu_data;
  logic [6:0]  paddr;
  logic [8:0]  pdata;
  logic        lg_we;
  logic [8:0]  lg_addr;
  logic signed [31:0] lg_data;
  logic [31:0] perf_cycle, perf_wbytes, perf_macs;

  // v28：16-bit waddr = 64-bit 字索引 k（pair=k[15:14], off=k[13:0]）；
  //      wdata = {wm[2*pair+1][off], wm[2*pair][off]}，地址拍后 1 拍有效。
  wire [1:0]  w_pair = waddr[15:14];
  wire [13:0] w_off  = waddr[13:0];
  always_ff @(posedge clk)
    wdata_r <= (w_pair == 2'd0) ? {wm1[w_off], wm0[w_off]} :
               (w_pair == 2'd1) ? {wm3[w_off], wm2[w_off]} :
                                  {wm5[w_off], wm4[w_off]};
  assign wdata = wdata_r;

  // γ 读：gaddr 后 1 拍有效
  always_ff @(posedge clk) gdata_r <= gram[gaddr];
  assign gdata = gdata_r;

  always_ff @(posedge clk) ardata_r <= amem[araddr];
  assign ardata = ardata_r;

  always_ff @(posedge clk) begin
    if (wr_en) begin
      if (wrsel[0]) amem[wraddr][ 7: 0] <= wrdata[ 7: 0];
      if (wrsel[1]) amem[wraddr][15: 8] <= wrdata[15: 8];
      if (wrsel[2]) amem[wraddr][23:16] <= wrdata[23:16];
      if (wrsel[3]) amem[wraddr][31:24] <= wrdata[31:24];
      if (wrsel[4]) amem[wraddr][39:32] <= wrdata[39:32];
      if (wrsel[5]) amem[wraddr][47:40] <= wrdata[47:40];
      if (wrsel[6]) amem[wraddr][55:48] <= wrdata[55:48];
      if (wrsel[7]) amem[wraddr][63:56] <= wrdata[63:56];
    end
  end

  always_ff @(posedge clk) cdata     <= cos_rom[caddr];
  always_ff @(posedge clk) sdata     <= sin_rom[saddr];
  always_ff @(posedge clk) silu_data <= silu_rom[silu_addr];
  assign pdata = prompt_rom[paddr];

  sched dut (
    .clk(clk), .rst_n(rst_n), .start(start),
    .n_prompt(n_prompt), .n_gen(n_gen),
    .tok_ready(1'b1),
    .sample_en(1'b0), .sample_t2(1'b0),
    .busy(busy), .done(done), .token_out(token_out), .token_valid(token_valid),
    .waddr(waddr), .wdata(wdata),
    .gaddr(gaddr), .gdata(gdata),
    .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrdata(wrdata), .wrsel(wrsel), .wr_en(wr_en),
    .caddr(caddr), .cdata(cdata), .saddr(saddr), .sdata(sdata),
    .silu_addr(silu_addr), .silu_data(silu_data),
    .paddr(paddr), .pdata(pdata),
    .lg_we(lg_we), .lg_addr(lg_addr), .lg_data(lg_data),
    .perf_cycle(perf_cycle), .perf_wbytes(perf_wbytes), .perf_macs(perf_macs)
  );

  // ---------------------------------------------------------------- 采数
  localparam int NMAX = MAXSTEP * 512;
  logic signed [31:0] lg_all [0:NMAX-1];
  integer lg_cnt = 0;
  integer step_cnt = 0;
  integer step_tok [0:MAXSTEP-1];
  integer cyc = 0;
  integer st_pre[0:127]; integer st_dec[0:127];
  integer step_cyc[0:MAXSTEP-1];
  initial begin for (int j=0;j<128;j++) begin st_pre[j]=0; st_dec[j]=0; end end
  integer gm_pre[0:31]; integer gm_dec[0:31]; integer nw_pre=0, nw_dec=0, rw_pre=0, rw_dec=0;
  initial begin for (int j=0;j<32;j++) begin gm_pre[j]=0; gm_dec[j]=0; end end
  logic   finished = 0;

  always_ff @(posedge clk) begin
    if (lg_we) begin
      if (lg_cnt < NMAX) lg_all[lg_cnt] <= lg_data;
      lg_cnt <= lg_cnt + 1;
    end
  end

  always @(posedge clk) begin
    if (rst_n && !finished) begin
      cyc <= cyc + 1;
      if (step_cnt == 0) st_pre[int'(dut.st)] <= st_pre[int'(dut.st)] + 1;
      else               st_dec[int'(dut.st)] <= st_dec[int'(dut.st)] + 1;
      if (dut.st == 7'd6) begin
        if (dut.sel == 4'd1) begin
          if (step_cnt == 0) gm_pre[int'(dut.seq)] <= gm_pre[int'(dut.seq)] + 1;
          else               gm_dec[int'(dut.seq)] <= gm_dec[int'(dut.seq)] + 1;
        end else if (dut.sel == 4'd2) begin
          if (step_cnt == 0) nw_pre <= nw_pre + 1; else nw_dec <= nw_dec + 1;
        end else if (dut.sel == 4'd4) begin
          if (step_cnt == 0) rw_pre <= rw_pre + 1; else rw_dec <= rw_dec + 1;
        end
      end
    end
    if (token_valid) begin
      if (step_cnt < MAXSTEP) begin step_tok[step_cnt] = int'(token_out); step_cyc[step_cnt] = cyc; end
      $display("[STEP %0d] token=%0d  cycle=%0d  logits=%0d",
               step_cnt, token_out, cyc, lg_cnt);
      step_cnt <= step_cnt + 1;
    end
    // 进度打印（每 50 万拍一次）
    if (cyc % 500000 == 499999)
      $display("[PROG] cyc=%0d st=%0d seq=%0d pos=%0d nt=%0d layer=%0d",
               cyc, dut.st, dut.seq, dut.pos0, dut.nt, dut.layer);
  end

  // ---------------------------------------------------------------- 主流程
  integer fd, i, ng, np, r;
  initial begin
    n_prompt = 7'd12;
    n_gen    = 8'd0;
    if (!$value$plusargs("np=%d", np)) np = 12;
    if (!$value$plusargs("ng=%d", ng)) ng = 0;
    n_prompt = np[6:0];
    n_gen    = ng[7:0];
    $display("[TB] n_prompt=%0d n_gen=%0d", n_prompt, n_gen);

    repeat (8) @(posedge clk);
    rst_n = 1;
    repeat (4) @(posedge clk);
    // 非阻塞驱动 start（寄存器输出语义，避免与 DUT 组合 waddr 同拍竞争）
    @(posedge clk) start <= 1'b1;
    @(posedge clk) start <= 1'b0;

    r = 0;
    while (!done && r < 60_000_000) begin @(posedge clk); r = r + 1; end
    if (!done) begin
      $display("[FAIL] timeout（%0d 拍未完）", r);
      $fatal;
    end
    repeat (20) @(posedge clk);
    finished = 1;

    // 第 0 步（prefill 末位）的 512 个 logits
    fd = $fopen("results/exp/_cyc_logits.txt", "w");
    for (i = 0; i < 512; i++) $fdisplay(fd, "%0d", lg_all[i]);
    $fclose(fd);

    // 全部步骤的 logits + 步骤摘要
    fd = $fopen("results/exp/_cyc_logits_all.txt", "w");
    for (i = 0; i < step_cnt * 512 && i < NMAX; i++) $fdisplay(fd, "%0d", lg_all[i]);
    $fclose(fd);

    fd = $fopen("results/exp/_cyc_steps.txt", "w");
    $fdisplay(fd, "STEPS %0d", step_cnt);
    for (i = 0; i < step_cnt; i++) $fdisplay(fd, "TOKEN %0d %0d", i, step_tok[i]);
    $fdisplay(fd, "PERF cycle=%0d wbytes=%0d macs=%0d",
              perf_cycle, perf_wbytes, perf_macs);
    $fclose(fd);

    fd = $fopen("results/cycles_hist.log", "w");
    $fdisplay(fd, "PREFILL_CYC %0d", step_cyc[0]);
    for (i = 1; i < step_cnt; i++) $fdisplay(fd, "STEP_CYC %0d %0d", i, step_cyc[i] - step_cyc[i-1]);
    $fdisplay(fd, "STATE IDX PRE DEC");
    for (i = 0; i < 128; i++) if (st_pre[i] != 0 || st_dec[i] != 0) $fdisplay(fd, "ST %0d %0d %0d", i, st_pre[i], st_dec[i]);
    for (i = 0; i < 32; i++) if (gm_pre[i] != 0 || gm_dec[i] != 0) $fdisplay(fd, "GM %0d %0d %0d", i, gm_pre[i], gm_dec[i]);
    $fdisplay(fd, "NW %0d %0d", nw_pre, nw_dec);
    $fdisplay(fd, "RW %0d %0d", rw_pre, rw_dec);
    $fclose(fd);
    $display("[TB] 步数=%0d  logits=%0d  cycle=%0d  权重读字节=%0d  MAC=%0d",
             step_cnt, lg_cnt, perf_cycle, perf_wbytes, perf_macs);
    if (lg_cnt >= 512 && step_cnt >= 1)
      $display("[TB-DONE] 已写 results/exp/_cyc_logits.txt（512 值）");
    else
      $display("[TB-FAIL] logits 采到 %0d 个（应 ≥512）", lg_cnt);
    $finish;
  end
endmodule
