`timescale 1ns/1ps
// gemm_row 随机对拍：与"同语义整数参考"逐字节比对
`include "tess_pkg.svh"
module tb_gemm_row;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0]  nt      = 3;
  logic [8:0]  nrows   = 16;
  logic [9:0]  klen    = 32;
  logic [15:0] wbase   = 16'd0;
  logic [13:0] abase   = 14'd100;
  logic [13:0] ybase   = 14'd200;
  logic [5:0]  ystride = 6'd2;
  logic [4:0]  sh      = 5'd2;

  logic [11:0] trow = 12'd0;
  logic [15:0] waddr;  logic [63:0] wdata;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [7:0] wrbyte; logic [7:0] wrsel; logic wr_en;

  logic [63:0] wmem [0:1023];
  logic [63:0] amem [0:1023];
  logic [63:0] wdata_r, ardata_r;

  always_ff @(posedge clk) wdata_r  <= wmem[waddr];
  always_ff @(posedge clk) ardata_r <= amem[araddr];
  assign wdata  = wdata_r;
  assign ardata = ardata_r;

  always_ff @(posedge clk) if (wr_en) begin
    if (wrsel[0]) amem[wraddr][ 7: 0] <= wrbyte;
    if (wrsel[1]) amem[wraddr][15: 8] <= wrbyte;
    if (wrsel[2]) amem[wraddr][23:16] <= wrbyte;
    if (wrsel[3]) amem[wraddr][31:24] <= wrbyte;
    if (wrsel[4]) amem[wraddr][39:32] <= wrbyte;
    if (wrsel[5]) amem[wraddr][47:40] <= wrbyte;
    if (wrsel[6]) amem[wraddr][55:48] <= wrbyte;
    if (wrsel[7]) amem[wraddr][63:56] <= wrbyte;
  end

  // 注：原来用 NOTAB(1)+未初始化的 tmul/tsh，导致 DUT 与参考都读到 X、!== 判等恒真（空转 PASS）。
  // 现在读真实表（NOTAB=0），参考用同一份表；另加负向/正向溢出定向相位。
  gemm_row #(.KMAXW(64), .TROWS(2688), .NOTAB(0)) dut (
    .clk(clk), .rst_n(rst_n), .start(start),
    .nt(nt), .nrows(nrows), .klen(klen),
    .wbase(wbase), .trow(trow), .abase(abase), .ybase(ybase), .ystride(ystride), .sh(sh),
    .busy(busy), .done(done),
    .waddr(waddr), .wdata(wdata),
    .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrbyte(wrbyte), .wrsel(wrsel), .wr_en(wr_en)
  );

  always #5 clk = ~clk;

  // per-channel 表：tb 自己灌（MUL 64..127、SH 0..3），参考模型用同一份数值
  logic [7:0] tmul [0:2687], tsh [0:2687];

  integer m, n, k, i, q, errs, checks, cyc, seed;
  logic signed [31:0] sacc;
  logic signed [7:0]  got, exp;

  initial begin
    errs = 0; checks = 0; seed = 32'h1234_5678;
    $readmemh("mem/hex/mul.mem", tmul);
    $readmemh("mem/hex/sh.mem", tsh);
    for (i = 0; i < 1024; i++)
      for (q = 0; q < 8; q++) begin
        seed = seed * 1103515245 + 12345;
        wmem[i][q*8 +: 8] = seed[15:8];
        seed = seed * 1103515245 + 12345;
        amem[i][q*8 +: 8] = seed[15:8] >>> 3;
      end

    rst_n = 0; repeat (4) @(posedge clk); rst_n = 1;
    @(posedge clk); start = 1; @(posedge clk); start = 0;

    cyc = 0;
    while (!done && cyc < 200000) begin @(posedge clk); cyc = cyc + 1; end
    if (cyc >= 200000) begin $display("[FAIL] timeout"); $fatal; end
    repeat (4) @(posedge clk);   // 等最后一次字节写落地

    for (m = 0; m < nt; m++)
      for (n = 0; n < nrows; n++) begin
        sacc = 0;
        for (k = 0; k < klen; k++) begin
          automatic logic signed [7:0] av = amem[abase + m*(klen/8) + k/8][(k%8)*8 +: 8];
          // 权重：每字 16 个 int4（低半字节在前），第 k 个 = 第 k/16 字的第 k%16 个 nibble
          automatic logic [3:0] nq = wmem[wbase + n*(klen/16) + k/16][(k%16)*4 +: 4];
          automatic logic signed [7:0] wv = {{4{nq[3]}}, nq};
          sacc = sacc + av * wv;
        end
        exp = f_sat8(f_rsh(sacc * $signed({1'b0, tmul[n]}), 7 + int'(tsh[n])));
        got = amem[ybase + m*ystride + n/8][(n%8)*8 +: 8];
        checks++;
        if (got !== exp) begin
          errs++;
          if (errs < 6) $display("[FAIL] m=%0d n=%0d got=%0d exp=%0d", m, n, got, exp);
        end
      end


    // ================= 定向相位 1：负向溢出必须饱和到 -127（不能回绕成低 8 位） =================
    // 权重全 -8（nibble 0x8）+ 激活全 +127 → sacc = 32*127*(-8) = -32512（强负值）
    for (i = 0; i < 1024; i++) begin
      wmem[i] = 64'h8888_8888_8888_8888;
      amem[i] = 64'h7F7F_7F7F_7F7F_7F7F;
    end
    @(posedge clk); start = 1; @(posedge clk); start = 0;
    cyc = 0;
    while (!done && cyc < 200000) begin @(posedge clk); cyc = cyc + 1; end
    if (cyc >= 200000) begin $display("[FAIL] timeout(directed neg)"); $fatal; end
    repeat (4) @(posedge clk);
    begin
      int nsat;
      nsat = 0;
      for (m = 0; m < nt; m++)
        for (n = 0; n < nrows; n++) begin
          sacc = 0;
          for (k = 0; k < klen; k++) begin
            automatic logic signed [7:0] av = amem[abase + m*(klen/8) + k/8][(k%8)*8 +: 8];
            automatic logic [3:0] nq = wmem[wbase + n*(klen/16) + k/16][(k%16)*4 +: 4];
            automatic logic signed [7:0] wv = {{4{nq[3]}}, nq};
            sacc = sacc + av * wv;
          end
          exp = f_sat8(f_rsh(sacc * $signed({1'b0, tmul[n]}), 7 + int'(tsh[n])));
          got = amem[ybase + m*ystride + n/8][(n%8)*8 +: 8];
          checks++;
          if (got !== exp) begin
            errs++;
            if (errs < 10) $display("[FAIL] neg m=%0d n=%0d got=%0d exp=%0d", m, n, got, exp);
          end
          if (got === 8'h81) nsat++;
        end
      $display("[INFO] 负向溢出定向相位: %0d/%0d 输出 = 0x81(-127)", nsat, nt*nrows);
      if (nsat == 0) begin errs++; $display("[FAIL] 负向溢出相位没有触发饱和（测试无效）"); end
    end

    // ================= 定向相位 2：正向溢出必须饱和到 +127 =================
    for (i = 0; i < 1024; i++) begin
      wmem[i] = 64'h7777_7777_7777_7777;
      amem[i] = 64'h7F7F_7F7F_7F7F_7F7F;
    end
    @(posedge clk); start = 1; @(posedge clk); start = 0;
    cyc = 0;
    while (!done && cyc < 200000) begin @(posedge clk); cyc = cyc + 1; end
    if (cyc >= 200000) begin $display("[FAIL] timeout(directed pos)"); $fatal; end
    repeat (4) @(posedge clk);
    begin
      int psat;
      psat = 0;
      for (m = 0; m < nt; m++)
        for (n = 0; n < nrows; n++) begin
          sacc = 0;
          for (k = 0; k < klen; k++) begin
            automatic logic signed [7:0] av = amem[abase + m*(klen/8) + k/8][(k%8)*8 +: 8];
            automatic logic [3:0] nq = wmem[wbase + n*(klen/16) + k/16][(k%16)*4 +: 4];
            automatic logic signed [7:0] wv = {{4{nq[3]}}, nq};
            sacc = sacc + av * wv;
          end
          exp = f_sat8(f_rsh(sacc * $signed({1'b0, tmul[n]}), 7 + int'(tsh[n])));
          got = amem[ybase + m*ystride + n/8][(n%8)*8 +: 8];
          checks++;
          if (got !== exp) begin
            errs++;
            if (errs < 10) $display("[FAIL] pos m=%0d n=%0d got=%0d exp=%0d", m, n, got, exp);
          end
          if (got === 8'h7F) psat++;
        end
      $display("[INFO] 正向溢出定向相位: %0d/%0d 输出 = 0x7F(+127)", psat, nt*nrows);
      if (psat == 0) begin errs++; $display("[FAIL] 正向溢出相位没有触发饱和（测试无效）"); end
    end
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule


