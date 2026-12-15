`timescale 1ns/1ps
// ============================================================================
//  tb_model.sv —— 整模型端到端对拍（RTL 版顶层，无 LCD）
//
//  用与 tess_top 相同的存储模型载入 mem/hex/*.mem，跑 prompt（默认 8 token）的
//  prefill，把 LM Head 的 512 个 logits 写 results/rtl_logits.txt；给出 +ng=N 时
//  继续 decode N 个 token，全部步骤的 logits 写 results/rtl_logits_all.txt。
//  之后由 tools/tessera/compare_e2e.py 与 results/vectors/golden.json 逐值比对，
//  结论写 results/e2e_compare.log。
//
//  运行：xsim snap_model -R [-testplusarg ng=7]
//
//  说明：mem/*.mem 是十进制文本，$readmemh 不认，故用 make_hexmem.py 生成的
//  mem/hex/*.mem（同一份数据源的 64 位字打包）。
// ============================================================================
`include "tess_pkg.svh"

module tb_model;
  logic clk = 0;
  logic rst_n = 0;
  always #10 clk = ~clk;                 // 50 MHz

  localparam int WW = 28736;             // wmem 字数（emb int8 + 其余 int4）
  localparam int AW = 18432;             // amem 字数
  localparam int MAXSTEP = 72;           // 最多记录 72 步（默认跑 8 步；长上下文验证用）

  // ---------------------------------------------------------------- 存储模型
  logic [63:0] wmem [0:WW-1];
  logic [63:0] amem [0:AW-1];
  logic [63:0] cos_rom [0:255];
  logic [63:0] sin_rom [0:255];
  logic [63:0] silu_rom [0:31];
  logic [8:0]  prompt_rom [0:127];

  initial begin
    $readmemh("mem/hex/w.mem", wmem);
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

  always_ff @(posedge clk) wdata_r <= wmem[waddr];
  assign wdata = wdata_r;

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
    .sample_en(1'b0), .sample_t2(1'b0),
    .busy(busy), .done(done), .token_out(token_out), .token_valid(token_valid),
    .waddr(waddr), .wdata(wdata),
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
  logic   finished = 0;

  always_ff @(posedge clk) begin
    if (lg_we) begin
      if (lg_cnt < NMAX) lg_all[lg_cnt] <= lg_data;
      lg_cnt <= lg_cnt + 1;
    end
  end

  always @(posedge clk) begin
    if (rst_n && !finished) cyc <= cyc + 1;
    if (token_valid) begin
      if (step_cnt < MAXSTEP) step_tok[step_cnt] = int'(token_out);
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
    n_prompt = 7'd8;
    n_gen    = 8'd0;
    if (!$value$plusargs("np=%d", np)) np = 8;
    if (!$value$plusargs("ng=%d", ng)) ng = 0;
    n_prompt = np[6:0];
    n_gen    = ng[7:0];
    $display("[TB] n_prompt=%0d n_gen=%0d", n_prompt, n_gen);

    repeat (8) @(posedge clk);
    rst_n = 1;
    repeat (4) @(posedge clk);
    @(posedge clk) start = 1;
    @(posedge clk) start = 0;

    r = 0;
    while (!done && r < 60_000_000) begin @(posedge clk); r = r + 1; end
    if (!done) begin
      $display("[FAIL] timeout（%0d 拍未完）", r);
      $fatal;
    end
    repeat (20) @(posedge clk);
    finished = 1;

    // 第 0 步（prefill 末位）的 512 个 logits
    fd = $fopen("results/rtl_logits.txt", "w");
    for (i = 0; i < 512; i++) $fdisplay(fd, "%0d", lg_all[i]);
    $fclose(fd);

    // 全部步骤的 logits + 步骤摘要
    fd = $fopen("results/rtl_logits_all.txt", "w");
    for (i = 0; i < step_cnt * 512 && i < NMAX; i++) $fdisplay(fd, "%0d", lg_all[i]);
    $fclose(fd);

    fd = $fopen("results/rtl_steps.txt", "w");
    $fdisplay(fd, "STEPS %0d", step_cnt);
    for (i = 0; i < step_cnt; i++) $fdisplay(fd, "TOKEN %0d %0d", i, step_tok[i]);
    $fdisplay(fd, "PERF cycle=%0d wbytes=%0d macs=%0d",
              perf_cycle, perf_wbytes, perf_macs);
    $fclose(fd);

    $display("[TB] 步数=%0d  logits=%0d  cycle=%0d  权重读字节=%0d  MAC=%0d",
             step_cnt, lg_cnt, perf_cycle, perf_wbytes, perf_macs);
    if (lg_cnt >= 512 && step_cnt >= 1)
      $display("[TB-DONE] 已写 results/rtl_logits.txt（512 值）");
    else
      $display("[TB-FAIL] logits 采到 %0d 个（应 ≥512）", lg_cnt);
    $finish;
  end
endmodule
