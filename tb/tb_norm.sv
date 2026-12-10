`timescale 1ns/1ps
// norm_pow2 自检（整字比对，参考函数与 RTL 共用 tess_pkg.svh）
`include "tess_pkg.svh"
module tb_norm;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0]  nt = 3;
  logic [13:0] base = 14'd32;
  logic [5:0]  stride_w = 6'd16;
  logic [15:0] gam_base = 16'd0;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [63:0] wrdata; logic [7:0] wrsel; logic wr_en;
  logic [15:0] gaddr;  logic [63:0] gdata;
  logic [63:0] amem [0:255], wmem [0:127];
  logic [63:0] ardata_r, gdata_r, xin [0:47];
  assign ardata = ardata_r;
  assign gdata  = gdata_r;
  always_ff @(posedge clk) ardata_r <= amem[araddr];
  always_ff @(posedge clk) gdata_r  <= wmem[gaddr];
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
  norm_pow2 dut(.clk(clk),.rst_n(rst_n),.start(start),.nt(nt),.base(base),
    .stride_w(stride_w),.gam_base(gam_base),.busy(busy),.done(done),
    .araddr(araddr),.ardata(ardata),.wraddr(wraddr),.wrdata(wrdata),
    .wrsel(wrsel),.wr_en(wr_en),.gaddr(gaddr),.gdata(gdata));
  always #5 clk = ~clk;

  integer i, m, j, errs, checks, cyc, seed;
  int ss, bl, ksh;
  logic [63:0] expw, gotw;

  initial begin
    seed = 99; errs = 0; checks = 0;
    for (i = 0; i < 256; i++) amem[i] = '0;
    for (i = 0; i < 128; i++) wmem[i] = {8{8'sd100}};
    for (i = 0; i < 48; i++) begin
      for (int q = 0; q < 8; q++) begin
        seed = seed * 1103515245 + 12345;
        xin[i][q*8 +: 8] = $signed(seed[15:8]) >>> 2;
      end
      amem[base + i] = xin[i];
    end

    rst_n = 0; repeat (3) @(posedge clk); rst_n = 1;
    @(posedge clk); start = 1; @(posedge clk); start = 0;
    cyc = 0;
    while (!done && cyc < 20000) begin @(posedge clk); cyc = cyc + 1; end
    if (cyc >= 20000) begin $display("[FAIL] timeout"); $fatal; end
    repeat (3) @(posedge clk);

    for (m = 0; m < nt; m++) begin
      ss = 0;
      for (j = 0; j < stride_w; j++) ss = ss + f_sq8(xin[m*stride_w + j]);
      bl  = f_bitlen(ss);
      ksh = (bl > 7) ? ((bl - 7) >> 1) : 0;   // 指数取半（向下取整），与 RTL/ref_int 一致
      for (j = 0; j < stride_w; j++) begin
        expw = f_norm8(xin[m*stride_w + j], {8{8'sd100}}, ksh);
        gotw = amem[base + m*stride_w + j];
        checks++;
        if (gotw !== expw) begin
          errs++;
          if (errs < 5) $display("[FAIL] m=%0d j=%0d got=%h exp=%h k=%0d", m, j, gotw, expw, ksh);
        end
      end
    end
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule
