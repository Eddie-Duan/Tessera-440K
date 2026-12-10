`timescale 1ns/1ps
// softmax_row 自检（整字比对，参考函数与 RTL 共用 tess_pkg.svh）
`include "tess_pkg.svh"
module tb_softmax;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [7:0]  rows = 4; logic [5:0] stride_w = 4;
  logic [13:0] base = 14'd64;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [63:0] wrdata; logic [7:0] wrsel; logic wr_en;
  logic [63:0] amem [0:255]; logic [63:0] ardata_r;
  logic [63:0] xin [0:15];
  assign ardata = ardata_r;
  always_ff @(posedge clk) ardata_r <= amem[araddr];
  always_ff @(posedge clk) if (wr_en) begin
    if (wrsel[0]) amem[wraddr][ 7: 0] <= wrdata[ 7: 0];
    if (wrsel[1]) amem[wraddr][15: 8] <= wrdata[15: 8];
    if (wrsel[2]) amem[wraddr][23:16] <= wrdata[23:16];
    if (wrsel[3]) amem[wraddr][31:24] <= wrdata[31:24];
    if (wrsel[4]) amem[wraddr][39:32] <= wrdata[39:32];
    if (wrsel[5]) amem[wraddr][47:40] <= wrdata[47:40];
    if (wrsel[6]) amem[wraddr][55:48] <= wrdata[55:48];
    if (wrsel[7]) amem[wraddr][63:56] <= wrdata[63:56];
  end
  softmax_row dut(.clk(clk),.rst_n(rst_n),.start(start),.rows(rows),.stride_w(stride_w),
    .base(base),.busy(busy),.done(done),.araddr(araddr),.ardata(ardata),
    .wraddr(wraddr),.wrdata(wrdata),.wrsel(wrsel),.wr_en(wr_en));
  always #5 clk = ~clk;

  integer i, q, r, j, errs, checks, cyc, seed;
  int mx, S, R;
  logic [63:0] ev, expw, gotw;

  initial begin
    seed = 7; errs = 0; checks = 0;
    for (i = 0; i < 256; i++) amem[i] = '0;
    for (i = 0; i < 16; i++) begin
      for (q = 0; q < 8; q++) begin
        seed = seed * 1103515245 + 12345;
        xin[i][q*8 +: 8] = $signed(seed[15:8]) >>> 2;   // -32..31
      end
      amem[base + i] = xin[i];
    end

    rst_n = 0; repeat (3) @(posedge clk); rst_n = 1;
    @(posedge clk); start = 1; @(posedge clk); start = 0;
    cyc = 0;
    while (!done && cyc < 20000) begin @(posedge clk); cyc = cyc + 1; end
    if (cyc >= 20000) begin $display("[FAIL] timeout"); $fatal; end
    repeat (3) @(posedge clk);

    for (r = 0; r < rows; r++) begin
      mx = -128;
      for (j = 0; j < stride_w; j++) begin
        automatic int m8 = int'(f_max8(xin[r*stride_w + j]));
        if (m8 > mx) mx = m8;
      end
      S = 0;
      for (j = 0; j < stride_w; j++) S = S + f_esum8(xin[r*stride_w + j], mx);
      R = (32'd1 << 30) / S;
      for (j = 0; j < stride_w; j++) begin
        ev   = f_exp8(xin[r*stride_w + j], mx);
        expw = f_prob8(ev, R[31:0]);
        gotw = amem[base + r*stride_w + j];
        checks++;
        if (gotw !== expw) begin
          errs++;
          if (errs < 5) $display("[FAIL] r=%0d j=%0d got=%h exp=%h mx=%0d S=%0d", r, j, gotw, expw, mx, S);
        end
      end
    end
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule
