`timescale 1ns/1ps
// kv_cache 自检：
//   ① DEPTH 字全量写入（wrsel=FF）→ 1 拍延迟读回，逐字比对
//   ② 随机字节使能再写一遍 → 读回，按"使能的字节才更新"逐字节比对
// P1 L4F104：KV 槽数 = NLAYER*TMAX*4 字（每层 TMAX*4=512 字；L2F320 → 1024，L4F104 → 2048），
//   由 tess_pkg 的 NLAYER 推导；kv_cache 地址仍 11-bit（2048 字 = 0..2047 刚好用满）。
`include "tess_pkg.svh"
module tb_kv;
  localparam int DEPTH = (NLAYER*TMAX*KVHEAD*HDIM)/8;
  logic clk = 0, rst_n = 0;
  always #10 clk = ~clk;

  logic        k_we, v_we, k_re, v_re;
  logic [10:0] k_waddr, v_waddr, k_raddr, v_raddr;
  logic [63:0] k_wdata, v_wdata, k_rdata, v_rdata;
  logic [7:0]  k_wsel, v_wsel;

  kv_cache dut (
    .clk(clk), .rst_n(rst_n),
    .k_we(k_we), .k_waddr(k_waddr), .k_wdata(k_wdata), .k_wsel(k_wsel),
    .v_we(v_we), .v_waddr(v_waddr), .v_wdata(v_wdata), .v_wsel(v_wsel),
    .k_re(k_re), .k_raddr(k_raddr), .k_rdata(k_rdata),
    .v_re(v_re), .v_raddr(v_raddr), .v_rdata(v_rdata)
  );

  integer seed = 32'h1234_5678;
  integer i, b, errs, checks;
  logic [63:0] exp_k [0:DEPTH-1];
  logic [63:0] exp_v [0:DEPTH-1];
  logic [63:0] dk, dv;
  logic [7:0]  sel;
  logic [10:0] a;

  task automatic rd_check(input int a);
    checks = checks + 1;
    if (k_rdata !== exp_k[a]) begin
      errs = errs + 1;
      if (errs < 6) $display("[FAIL] K a=%0d got=%016h exp=%016h", a, k_rdata, exp_k[a]);
    end
    if (v_rdata !== exp_v[a]) begin
      errs = errs + 1;
      if (errs < 6) $display("[FAIL] V a=%0d got=%016h exp=%016h", a, v_rdata, exp_v[a]);
    end
  endtask

  initial begin
    k_we = 0; v_we = 0; k_re = 0; v_re = 0;
    k_waddr = 0; v_waddr = 0; k_wdata = 0; v_wdata = 0; k_wsel = 0; v_wsel = 0;
    k_raddr = 0; v_raddr = 0;
    rst_n = 0; repeat (4) @(posedge clk); rst_n = 1;
    errs = 0; checks = 0;

    // ---- ① 全量写 ----
    for (i = 0; i < DEPTH; i++) begin
      @(posedge clk);
      seed = seed * 1103515245 + 12345; dk = {seed, 32'hA5A5_0000 + i};
      seed = seed * 1103515245 + 12345; dv = {seed, 32'h5A5A_0000 + i};
      k_waddr <= i[10:0]; k_wdata <= dk; k_wsel <= 8'hFF; k_we <= 1;
      v_waddr <= i[10:0]; v_wdata <= dv; v_wsel <= 8'hFF; v_we <= 1;
      exp_k[i] = dk;
      exp_v[i] = dv;
    end

    // ---- ② 随机字节使能再写 ----
    for (i = 0; i < 256; i++) begin
      @(posedge clk);
      seed = seed * 1103515245 + 12345;
      a  = seed[20:10];
      dk = {seed, 32'hDEAD_0000 + i};
      dv = {seed, 32'hBEEF_0000 + i};
      sel = seed[15:8];
      k_waddr <= a[10:0]; v_waddr <= a[10:0];
      k_wdata <= dk; v_wdata <= dv;
      k_wsel <= sel; v_wsel <= sel; k_we <= 1; v_we <= 1;
      for (b = 0; b < 8; b++) begin
        if (sel[b]) exp_k[a][b*8 +: 8] = dk[b*8 +: 8];
        if (sel[b]) exp_v[a][b*8 +: 8] = dv[b*8 +: 8];
      end
    end
    @(posedge clk); k_we <= 0; v_we <= 0;
    repeat (4) @(posedge clk);

    // ---- 读回（同步读，1 拍延迟）----
    for (i = 0; i < DEPTH; i++) begin
      @(posedge clk);
      k_raddr <= i[10:0]; v_raddr <= i[10:0]; k_re <= 1; v_re <= 1;
      @(posedge clk);
      @(negedge clk);           // 等同步读结果落地
      rd_check(i);
    end

    if (errs == 0) $display("[PASS] %0d/%0d（DEPTH 字全量 + 256 次随机字节使能）",
                            checks * 2, checks * 2);
    else           $display("[FAIL] %0d/%0d", checks * 2 - errs, checks * 2);
    $finish;
  end
endmodule
