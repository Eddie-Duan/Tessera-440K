`timescale 1ns/1ps
// norm_rms 自检（整字比对，参考函数与 RTL 共用 tess_pkg.svh）
//   v27：精确 RMSNorm。先查 f_rms_T 边界值（与 norm_exact.t_of_ss 对拍），
//   再查整字 norm = f_norm8(x, γ=100, T)。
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
  norm_rms dut(.clk(clk),.rst_n(rst_n),.start(start),.nt(nt),.base(base),
    .stride_w(stride_w),.gam_base(gam_base),.busy(busy),.done(done),
    .araddr(araddr),.ardata(ardata),.wraddr(wraddr),.wrdata(wrdata),
    .wrsel(wrsel),.wr_en(wr_en),.gaddr(gaddr),.gdata(gdata));
  always #5 clk = ~clk;

  integer i, m, j, errs, checks, cyc, seed;

  // 回归：f_sat8 边界语义（越界必须钳到 ±127，不能回绕；下界是 -127 不是 -128）
  task automatic chk_sat(input logic signed [31:0] x, input logic signed [7:0] e, input string nm);
    logic signed [7:0] g;
    g = f_sat8(x);
    checks++;
    if (g !== e) begin
      errs++;
      if (errs < 10) $display("[FAIL] f_sat8(%0d)=%0d exp %0d [%s]", x, g, e, nm);
    end
  endtask
  int ss, bl;
  logic [21:0] T;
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
      T = f_rms_T(ss[20:0]);
      for (j = 0; j < stride_w; j++) begin
        expw = f_norm8(xin[m*stride_w + j], {8{8'sd100}}, T);
        gotw = amem[base + m*stride_w + j];
        checks++;
        if (gotw !== expw) begin
          errs++;
          if (errs < 5) $display("[FAIL] m=%0d j=%0d got=%h exp=%h T=%0d", m, j, gotw, expw, T);
        end
      end
    end
    // ---------------- 回归：f_rms_T 边界值（norm_exact.t_of_ss 对拍） ----------------
    // 期望值由 tools/tessera/norm_exact.py 的 t_of_ss_scalar() 生成
    begin
      automatic logic [21:0] t;
      t = f_rms_T(21'd0);       checks++; if (t !== 22'd0)       begin errs++; $display("[FAIL] T(0)=%0d", t); end
      t = f_rms_T(21'd1);       checks++; if (t !== 22'd1480024) begin errs++; $display("[FAIL] T(1)=%0d", t); end
      t = f_rms_T(21'd7);       checks++; if (t !== 22'd559862)  begin errs++; $display("[FAIL] T(7)=%0d", t); end
      t = f_rms_T(21'd127);     checks++; if (t !== 22'd131457)  begin errs++; $display("[FAIL] T(127)=%0d", t); end
      t = f_rms_T(21'd128);     checks++; if (t !== 22'd130816)  begin errs++; $display("[FAIL] T(128)=%0d", t); end
      t = f_rms_T(21'd129);     checks++; if (t !== 22'd130310)  begin errs++; $display("[FAIL] T(129)=%0d", t); end
      t = f_rms_T(21'd255);     checks++; if (t !== 22'd92772)   begin errs++; $display("[FAIL] T(255)=%0d", t); end
      t = f_rms_T(21'd256);     checks++; if (t !== 22'd92501)   begin errs++; $display("[FAIL] T(256)=%0d", t); end
      t = f_rms_T(21'd1000);    checks++; if (t !== 22'd46846)   begin errs++; $display("[FAIL] T(1000)=%0d", t); end
      t = f_rms_T(21'd10176);   checks++; if (t !== 22'd14677)   begin errs++; $display("[FAIL] T(10176)=%0d", t); end
      t = f_rms_T(21'd155894);  checks++; if (t !== 22'd3752)    begin errs++; $display("[FAIL] T(155894)=%0d", t); end
      t = f_rms_T(21'd630750);  checks++; if (t !== 22'd1870)    begin errs++; $display("[FAIL] T(630750)=%0d", t); end
      t = f_rms_T(21'd2097151); checks++; if (t !== 22'd1025)    begin errs++; $display("[FAIL] T(2097151)=%0d", t); end
    end
    // ---------------- 回归：f_sat8 负向/正向饱和边界 ----------------
    // 锁住 v15 板上暴露的 bug：负向溢出不能回绕成低 8 位，必须钳到 -127。
    // 注意 f_sat8 的下界是 -127（不是 -128）：-128 也要钳到 -127。
    chk_sat(-32'sd128, -8'sd127, "-128->-127");
    chk_sat(-32'sd129, -8'sd127, "-129->-127");
    chk_sat(-32'sd200, -8'sd127, "-200->-127");
    chk_sat(-32'sd256, -8'sd127, "-256->-127");
    chk_sat(-32'sd32768, -8'sd127, "-32768->-127");
    chk_sat(32'sh8000_0000, -8'sd127, "INT_MIN->-127");
    chk_sat(32'shFFFF_FF81, -8'sd127, "-127->-127");
    chk_sat(-32'sd126, -8'sd126, "-126");
    chk_sat(-32'sd1, -8'sd1, "-1");
    chk_sat(32'sd0, 8'sd0, "0");
    chk_sat(32'sd126, 8'sd126, "126");
    chk_sat(32'sd127, 8'sd127, "127");
    chk_sat(32'sd128, 8'sd127, "128->127");
    chk_sat(32'sd200, 8'sd127, "200->127");
    chk_sat(32'sd255, 8'sd127, "255->127");
    chk_sat(32'sd32768, 8'sd127, "32768->127");
    chk_sat(32'sh7FFF_FFFF, 8'sd127, "INT_MAX->127");
    // 重量化路径 f_sat8(f_rsh(x, s))：模拟 acc*MUL 之后"移位再饱和"的溢出场景
    //   f_rsh(-25600, 7) = -200 -> -127；f_rsh(25600, 7) = 200 -> 127
    begin
      automatic logic signed [31:0] q;
      q = f_rsh(-32'sd25600, 7);  chk_sat(q, -8'sd127, "rs(-25600,7)=-200");
      q = f_rsh( 32'sd25600, 7);  chk_sat(q,  8'sd127, "rs(25600,7)=200");
      q = f_rsh(-32'sd16384, 7);  chk_sat(q, -8'sd127, "rs(-16384,7)=-128");
      q = f_rsh( 32'sd16384, 7);  chk_sat(q,  8'sd127, "rs(16384,7)=128");
      q = f_rsh(-32'sd16256, 7);  chk_sat(q, -8'sd127, "rs(-16256,7)=-127");
      q = f_rsh(-32'sd16256 * 32'sd64, 13); chk_sat(q, -8'sd127, "acc*mul 溢出负端");
    end
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule

