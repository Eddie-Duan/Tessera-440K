`timescale 1ns/1ps
// ============================================================================
//  tb_sample.sv —— 采样（CTRL[2]=SAMPLE_EN / CTRL[3]=SAMPLE_T2）在 sched 层的验证
//
//  v28 权重格式（64-bit 权重口，results/exp/C_spec.md §1/§2）：6 个 16,384×32 权重数组
//  wm0..wm5（注 w0.mem..w5.mem）+ gram；waddr 16-bit = 64-bit 字索引 k，
//  wdata 64-bit = {wm[2*pair+1][off], wm[2*pair][off]}（pair=k[15:14], off=k[13:0]）。
//  v21 BPE 9-bit token：prompt = 8×'z'（id 86，与板上 zzzzzzzz 场景一致）；n_gen=8。
//  依次跑 4 次：贪心(sample_en=0) / 采样 T=1 / 采样 T=1 重跑 / 采样 T=2，
//  检查：
//    1) 贪心 8 token == results/vectors/golden_board_prompts.json['zzzzzzzz'] 前 8 个
//       （证明新增采样逻辑不改变 SAMPLE_EN=0 的逐位行为；v21 为 9-bit BPE id，
//        由 py 的 gen_board_prompts.py 用参考模型生成；本 tb 采用 2026-12-16 08:37
//        冻结版 sha16 725BDEC26BA6329B：zzzzzzzz 前 8 = [108,95,1,121,73,109,67,90]）
//    2) 采样 T=1 两次结果完全相同（确定性；LFSR 种子按 start 重置 + prompt 混入）
//    3) 采样 T=1 与贪心不同、token 不全相同（不再死循环）
//    4) 采样 T=2 与贪心不同、token 不全相同、token 在 0..511
//
//  运行：xsim snap_sample -R
//  P1 L4F104：gram 深度 GRAM_W、gaddr[6:0] 已同步。贪心 golden 常量
//  （GOLD_G0..G7 / GOLD_READY）在 L4F104 真实权重导出前是占位值（GOLD_READY=0：只打印不判 FAIL）；
//  lead 导出后把 golden_board_prompts.json['zzzzzzzz'] 前 8 token 填入 G0..G7 并置 GOLD_READY=1。
//  L2F320 回归（-d TESS_L2F320）用旧 golden [61,98,121,73,109,163,108,79] 且照常判 FAIL。
// ============================================================================
`include "tess_pkg.svh"

module tb_sample;
  logic clk = 0;
  logic rst_n = 0;
  always #10 clk = ~clk;                 // 50 MHz

  localparam int WW = 16384;             // 每个 32-bit 权重数组的字数（6 个数组 = 98,304 字）
  // amem 字数（64-bit）：与 sched.AMAX / tess_top.AW 同一公式；L4F104 8,000，L2F320 7,680。
  // （原为 18,432 的"大数组"模型，对两种形状都是超集；改为精确值以便与顶层一致。）
  localparam int AW = 1024 + 2*NLAYER*TMAX*4 + TMAX*16 + 64*(FFN/8);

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
    for (int i = 0; i < 128; i++) prompt_rom[i] = 9'd0;
    for (int i = 0; i < 8; i++)  prompt_rom[i] = 9'd86;    // 'z'（BPE 解码表中 'z'=86）
    for (int i = 0; i < AW; i++) amem[i] = 64'd0;
  end

  // ---------------------------------------------------------------- sched 接口
  logic        start = 0, busy, done, token_valid;
  logic [8:0]  token_out;
  logic [6:0]  n_prompt;
  logic [7:0]  n_gen;
  logic        sample_en = 0, sample_t2 = 0;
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
    .sample_en(sample_en), .sample_t2(sample_t2),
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

  // ---------------------------------------------------------------- 采 token
  integer run = 0;
  integer tok_cnt = 0;
  integer toks [0:3][0:15];

  always @(posedge clk) begin
    if (token_valid) begin
      if (tok_cnt < 16) toks[run][tok_cnt] <= int'(token_out);
      tok_cnt <= tok_cnt + 1;
    end
  end

  // ---------------------------------------------------------------- 主流程
  integer k, i, r;
  integer greedy [0:7];
  integer s1     [0:7];
  integer s1b    [0:7];
  integer s2     [0:7];
`ifdef TESS_L2F320
  localparam bit        GOLD_READY = 1'b1;
  localparam logic [8:0] GOLD_G0 = 9'd61,  GOLD_G1 = 9'd98,  GOLD_G2 = 9'd121, GOLD_G3 = 9'd73;
  localparam logic [8:0] GOLD_G4 = 9'd109, GOLD_G5 = 9'd163, GOLD_G6 = 9'd108, GOLD_G7 = 9'd79;
`elsif TESS_L3F176
  // L3F176（实验，未部署）：真实权重导出后由 results/exp/_fill_v31_tb_golden.py 填入
  //   results/vectors/golden_v31_board.json['zzzzzzzz'] 前 8 token，并把 GOLD_READY 置 1。
  localparam bit        GOLD_READY = 1'b0;
  localparam logic [8:0] GOLD_G0 = 9'd0, GOLD_G1 = 9'd0, GOLD_G2 = 9'd0, GOLD_G3 = 9'd0;
  localparam logic [8:0] GOLD_G4 = 9'd0, GOLD_G5 = 9'd0, GOLD_G6 = 9'd0, GOLD_G7 = 9'd0;
`else
  // L4F104 默认权重（v34：q15 尾数 + 长标定；v30–v33 曾为同一 golden 来源）：
  //   golden 来自 results/vectors/golden_v34_board.json['zzzzzzzz'] 前 8 token
  localparam bit        GOLD_READY = 1'b1;
  localparam logic [8:0] GOLD_G0 = 9'd69, GOLD_G1 = 9'd179, GOLD_G2 = 9'd107, GOLD_G3 = 9'd79;
  localparam logic [8:0] GOLD_G4 = 9'd120, GOLD_G5 = 9'd118, GOLD_G6 = 9'd1, GOLD_G7 = 9'd121;
`endif
  integer fails = 0;
  integer cyc_g = 0, cyc_s = 0;

  task automatic chk(input string name, input logic ok);
    if (ok) $display("[PASS] %s", name);
    else begin $display("[FAIL] %s", name); fails = fails + 1; end
  endtask

  initial begin
    n_prompt = 7'd8;
    n_gen    = 8'd8;
    run      = 0;
    sample_en = 0;
    sample_t2 = 0;
    repeat (8) @(posedge clk);
    rst_n = 1;
    repeat (4) @(posedge clk);

    for (k = 0; k < 4; k++) begin
      case (k)
        0: begin sample_en = 0; sample_t2 = 0; end   // 贪心
        1: begin sample_en = 1; sample_t2 = 0; end   // T=1
        2: begin sample_en = 1; sample_t2 = 0; end   // T=1 重跑（确定性）
        default: begin sample_en = 1; sample_t2 = 1; end  // T=2
      endcase
      run = k;
      tok_cnt = 0;
      // 非阻塞驱动 start（寄存器输出语义，避免与 DUT 组合 waddr 同拍竞争）
      @(posedge clk) start <= 1'b1;
      @(posedge clk) start <= 1'b0;
      r = 0;
      while (!done && r < 20_000_000) begin @(posedge clk); r = r + 1; end
      if (!done) begin $display("[FAIL] run %0d timeout", k); $fatal; end
      repeat (20) @(posedge clk);
      $display("[RUN %0d] sample_en=%0d sample_t2=%0d ntok=%0d cycles=%0d",
               k, sample_en, sample_t2, tok_cnt, perf_cycle);
      $display("        tokens: %0d %0d %0d %0d %0d %0d %0d %0d",
               toks[k][0], toks[k][1], toks[k][2], toks[k][3],
               toks[k][4], toks[k][5], toks[k][6], toks[k][7]);
      for (i = 0; i < 8; i++) begin
        case (k)
          0: greedy[i] = toks[k][i];
          1: s1[i]     = toks[k][i];
          2: s1b[i]    = toks[k][i];
          default: s2[i] = toks[k][i];
        endcase
      end
      if (k == 0) cyc_g = perf_cycle;
      if (k == 1) cyc_s = perf_cycle;
    end

    // 1) 贪心 == golden zzzzzzzz[0..7]
    //    v27 精确 RMSNorm 重导后（临时旧权重）：golden [108,95,207,68,187,93,106,207]；
    //    重训新权重后再同步本常量。
    if (GOLD_READY) begin
      chk("greedy tokens == golden zzzzzzzz[0..7]",
          greedy[0] == GOLD_G0 && greedy[1] == GOLD_G1 && greedy[2] == GOLD_G2 && greedy[3] == GOLD_G3 &&
          greedy[4] == GOLD_G4 && greedy[5] == GOLD_G5 && greedy[6] == GOLD_G6 && greedy[7] == GOLD_G7);
    end else begin
      $display("[INFO] L4F104 golden 未就绪（GOLD_G0..G7 占位/GOLD_READY=0）：greedy = %0d %0d %0d %0d %0d %0d %0d %0d（不判 FAIL）",
               greedy[0], greedy[1], greedy[2], greedy[3], greedy[4], greedy[5], greedy[6], greedy[7]);
    end

    // 2) T=1 两次完全一致（确定性）
    chk("T=1 deterministic (two runs equal)",
        s1[0] == s1b[0] && s1[1] == s1b[1] && s1[2] == s1b[2] && s1[3] == s1b[3] &&
        s1[4] == s1b[4] && s1[5] == s1b[5] && s1[6] == s1b[6] && s1[7] == s1b[7]);

    // 3) T=1 与贪心不同、token 不全相同
    chk("T=1 differs from greedy",
        s1[0] != greedy[0] || s1[1] != greedy[1] || s1[2] != greedy[2] || s1[3] != greedy[3] ||
        s1[4] != greedy[4] || s1[5] != greedy[5] || s1[6] != greedy[6] || s1[7] != greedy[7]);
    chk("T=1 not all identical (no repeat loop)",
        !(s1[0] == s1[1] && s1[1] == s1[2] && s1[2] == s1[3] &&
          s1[3] == s1[4] && s1[4] == s1[5] && s1[5] == s1[6] && s1[6] == s1[7]));

    // 4) T=2 与贪心不同、token 不全相同、范围合法
    chk("T=2 differs from greedy",
        s2[0] != greedy[0] || s2[1] != greedy[1] || s2[2] != greedy[2] || s2[3] != greedy[3] ||
        s2[4] != greedy[4] || s2[5] != greedy[5] || s2[6] != greedy[6] || s2[7] != greedy[7]);
    chk("T=2 not all identical (no repeat loop)",
        !(s2[0] == s2[1] && s2[1] == s2[2] && s2[2] == s2[3] &&
          s2[3] == s2[4] && s2[4] == s2[5] && s2[5] == s2[6] && s2[6] == s2[7]));
    begin
      logic ok_range;
      ok_range = 1'b1;
      for (i = 0; i < 8; i++)
        if (s2[i] < 0 || s2[i] > 511 || s1[i] < 0 || s1[i] > 511) ok_range = 1'b0;
      chk("sampled tokens in 0..511", ok_range);
    end

    $display("[INFO] greedy cycles=%0d  sample cycles=%0d", cyc_g, cyc_s);
    if (fails == 0) $display("[PASS] tb_sample: all checks passed");
    else begin
      $display("[FAIL] tb_sample: %0d check(s) failed", fails);
      $fatal;
    end
    $finish;
  end
endmodule
