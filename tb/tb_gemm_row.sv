`timescale 1ns/1ps
// ============================================================================
//  tb_gemm_row.sv —— gemm_row（int8 权重新格式）随机 + 定向对拍
//
//  权重格式（docs/66_int8.md §2/§3）：
//    * ROM 是 3 个 32,768 深的 32-bit 数组（共 98,304 字 = 393,216 B）；
//      17-bit 字地址 waddr = {arr[1:0], addr[14:0]}，arr=waddr[16:15]。
//    * 每字 4 个 int8 权重（小端：字节 4k 在 bit[7:0]）；wbase 是 32-bit 字偏移，
//      第 n 行、第 k 个权重在 字 = wbase + n*(klen/4) + k/4，字节 lane = k%4。
//    * 行缓冲条目 = 2 个 32-bit 字（lo 先读、hi 后到）→ {hi, lo}；lane i 权重 = f_byte(条目, i)。
//    * klen 仍为字节/权重数（8 的倍数）；每行 load = 2*(klen/8) 拍（2 拍/条目）；
//      run（v22 流水化）每拍 8 个 MAC（每 token 每行 E+3 拍 + 1 拍写，E=klen/8）；
//
//  参考模型与 DUT 独立自洽：参考用同一份 amem/wmem 数据按语义逐字节重算。
//  定向相位（klen=320 满载，sacc 幅值 10× 于 klen=32）：
//    * 负向溢出：全 -8（0xF8）× 激活 +127 → sacc = 320*127*(-8) = -325,120，
//      MUL/SH 归一化后必须被 f_sat8 钳到 -127（0x81），不能回绕成低 8 位；
//    * 正向溢出：全 +7（0x07）× 激活 +127 → sacc = +284,480，必须钳到 +127（0x7F）。
//    饱和判据（MUL∈[64,127]）：|sacc|*MUL/2^(7+SH) ≥ 127 ⇔ 负向 SH≤11、正向 SH≤10。
//    为使定向相位在 MUL/SH 表重训后仍然有效，tb 运行时在表里挑 16 行连续且全部 SH≤10 的
//    行基址作为 trow（例如第 2176..2687 行是 MUL=127/SH=0 的 LM 恒等行；找不到则回退 trow=0）；
//    参考模型与 DUT 用同一 trow、同一份 mem/hex 表独立重算，逐字节相等仍是硬断言。
//    期望 48/48 全饱和；任何表下仍要求 nsat>0（否则报“测试无效”），不弱化。
//  另断言拍数 == 8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)（E=klen/8，nq=ceil(nrows/4)），把
//  "每拍 1 个 32-bit 字载入 + 每拍 4 行 × 8-MAC" 的吞吐与 quad 间隔钉死（v24 行并行）。
// ============================================================================
`include "tess_pkg.svh"

module tb_gemm_row;
  localparam int WW = 98304;              // 3 × 32,768 个 32-bit 字（= 393,216 B）

  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0]  nt      = 3;
  logic [8:0]  nrows   = 16;
  logic [9:0]  klen    = 10'd320;         // 主相位：FFN 宽度 320 B = 40 条目（满载 KMAXW）
  logic [16:0] wbase   = 17'd70000;       // 32-bit 字偏移，落在第 3 个数组（arr=2, addr=4464）
  logic [13:0] abase   = 14'd100;
  logic [13:0] ybase   = 14'd300;
  logic [5:0]  ystride = 6'd2;
  logic [4:0]  sh      = 5'd2;

  logic [11:0] trow = 12'd0;
  logic [16:0] waddr;  logic [31:0] wdata;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [63:0] wrdata; logic [7:0] wrsel; logic wr_en;

  // ---------------------------------------------------------------- 存储模型
  // 按契约把 17-bit waddr 拆成 {arr[1:0], addr[14:0]} 查 3 个数组，验证 DUT 的地址编码。
  logic [31:0] wm0 [0:32767];
  logic [31:0] wm1 [0:32767];
  logic [31:0] wm2 [0:32767];
  logic [63:0] amem [0:1023];
  logic [31:0] wdata_r;
  logic [63:0] ardata_r;

  wire [1:0] w_arr = waddr[16:15];
  always_ff @(posedge clk)
    wdata_r <= (w_arr == 2'd0) ? wm0[waddr[14:0]] :
               (w_arr == 2'd1) ? wm1[waddr[14:0]] : wm2[waddr[14:0]];
  assign wdata = wdata_r;

  always_ff @(posedge clk) ardata_r <= amem[araddr];
  assign ardata = ardata_r;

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

  // 参考模型：按 32-bit 字偏移从 3 个数组取字
  function automatic logic [31:0] wrd(input int idx);
    if (idx < 32768)      wrd = wm0[idx];
    else if (idx < 65536) wrd = wm1[idx - 32768];
    else                  wrd = wm2[idx - 65536];
  endfunction

  // 注：原版用 NOTAB(1)+未初始化 tmul/tsh，DUT 与参考都读 X、!== 恒真（空转 PASS）。
  // 现在读真实表（NOTAB=0），参考用同一份表；另加负向/正向溢出定向相位。
  gemm_row #(.KMAXW(64), .TROWS(2688), .NOTAB(0)) dut (
    .clk(clk), .rst_n(rst_n), .start(start),
    .nt(nt), .nrows(nrows), .klen(klen),
    .wbase(wbase), .trow(trow), .abase(abase), .ybase(ybase), .ystride(ystride), .sh(sh),
    .busy(busy), .done(done),
    .waddr(waddr), .wdata(wdata),
    .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrdata(wrdata), .wrsel(wrsel), .wr_en(wr_en)
  );

  always #5 clk = ~clk;

  // per-channel 表：tb 自己灌（MUL/SH），参考模型用同一份数值
  logic [7:0] tmul [0:2687], tsh [0:2687];

  integer m, n, k, i, q, errs, checks, cyc, seed;
  logic signed [31:0] sacc;
  logic signed [7:0]  got, exp;
  logic [31:0]        wa, wb;

  // 生成 4 个 int8 字节（范围 [-127,127]，与量化 qmin=-127 一致；不产生 -128）
  task automatic next_word(output logic [31:0] w);
    logic signed [7:0] v;
    for (int bi = 0; bi < 4; bi++) begin
      seed = seed * 1103515245 + 12345;
      v = seed[15:8];
      if (v == -8'sd128) v = -8'sd127;
      w[bi*8 +: 8] = v;
    end
  endtask

  // 期望拍数（v24 行并行 4 行/拍 + 双缓冲，见 rtl/gemm_row.sv 头注）：
  //   E = klen/8；nq = ceil(nr/4) 个 quad；每 quad 载入 4 行 = 8E 拍、运行 nt*(E+4) 拍；
  //   载入器与 runner 并行，quad 间隔 = max(8E, nt*(E+4))；
  //   总拍数 = 8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)
  function automatic int exp_cycles(input int nr, input int ntt, input int kl);
    int e, nq, gap;
    e = kl / 8;
    nq = (nr + 3) / 4;
    gap = (8 * e > ntt * (e + 4)) ? (8 * e) : (ntt * (e + 4));
    exp_cycles = 8 * e + (nq - 1) * gap + ntt * (e + 4);
  endfunction

  // 选定向相位的 trow：找 16 行连续且全部 SH<=10 的表行（MUL∈[64,127] → 正/负向必饱和）。
  // 表重训后 LM 恒等行（MUL=127/SH=0）若仍在尾部，这里会选到它们；找不到则回退 0。
  function automatic int pick_dir_trow();
    int b, j, ok;
    for (b = 0; b + 16 <= 2688; b++) begin
      ok = 1;
      for (j = 0; j < 16; j++) if (tsh[b + j] > 8'd10) ok = 0;
      if (ok) return b;
    end
    return 0;
  endfunction

  // 全空间随机数据（权重 + 激活）
  task automatic fill_random();
    for (i = 0; i < 32768; i++) begin
      next_word(wm0[i]); next_word(wm1[i]); next_word(wm2[i]);
    end
    for (i = 0; i < 1024; i++) begin
      next_word(wa); next_word(wb);
      amem[i] = {wb, wa};
    end
  endtask

  // 全空间定向 pattern：weight = 统一字节 wpat；激活 = 统一字节 apat
  task automatic fill_directed(input logic [7:0] wpat, input logic [7:0] apat);
    logic [31:0] ww;
    logic [63:0] aa;
    ww = {4{wpat}};
    aa = {8{apat}};
    for (i = 0; i < 32768; i++) begin wm0[i] = ww; wm1[i] = ww; wm2[i] = ww; end
    for (i = 0; i < 1024; i++) amem[i] = aa;
  endtask

  // 一次运行的通用对拍：参考逐字节重算，返回饱和计数（got==0x81 / got==0x7F 由调用者统计）
  task automatic check_all(input int phase_id, input string tag, output int nsat_neg, output int nsat_pos);
    nsat_neg = 0; nsat_pos = 0;
    for (m = 0; m < nt; m++)
      for (n = 0; n < nrows; n++) begin
        sacc = 0;
        for (k = 0; k < klen; k++) begin
          automatic logic signed [7:0] av = amem[abase + m*(klen/8) + k/8][(k%8)*8 +: 8];
          automatic logic [31:0] ww = wrd(wbase + n*(klen/4) + k/4);
          automatic logic signed [7:0] wv = ww[(k%4)*8 +: 8];
          sacc = sacc + av * wv;
        end
        // per-channel 表：DUT 用 mulrom[trow + n]/shrom[trow + n]（行基址 trow），参考同源
        exp = f_sat8(f_rsh(sacc * $signed({1'b0, tmul[trow + n]}), 7 + int'(tsh[trow + n])));
        got = amem[ybase + m*ystride + n/8][(n%8)*8 +: 8];
        checks++;
        if (got !== exp) begin
          errs++;
          if (errs < 10) $display("[FAIL] %s m=%0d n=%0d got=%0d exp=%0d (sacc=%0d mul=%0d sh=%0d)",
                                  tag, m, n, got, exp, sacc, tmul[trow + n], tsh[trow + n]);
        end
        if (got === 8'h81) nsat_neg++;
        if (got === 8'h7F) nsat_pos++;
      end
  endtask

  task automatic run_dut(input int phase_id, input string tag);
    int ecyc;
    // 非阻塞驱动：start 是寄存器输出（tess_axil 里就是 FF），避免与 DUT 组合 waddr 在同一拍竞争
    @(posedge clk); start <= 1'b1; @(posedge clk); start <= 1'b0;
    cyc = 0;
    // #1：等本拍 NBA 落地后再采样 done，数的是“start 被采样拍 → done 拉高拍”的周期数
    while (!done && cyc < 200000) begin @(posedge clk); #1; cyc = cyc + 1; end
    if (cyc >= 200000) begin $display("[FAIL] timeout(%s)", tag); $fatal; end
    repeat (4) @(posedge clk);   // 等最后一次字节写落地
    // 拍数断言：load 2 拍/条目
    ecyc = exp_cycles(nrows, nt, klen);
    if (cyc != ecyc) begin
      errs++;
      $display("[FAIL] %s cycles=%0d exp=%0d（v24 行并行：quad 间隔 max(8E, nt*(E+4))）", tag, cyc, ecyc);
    end
  endtask

  initial begin
    int trow_dir;
    errs = 0; checks = 0; seed = 32'h1234_5678;
    $readmemh("mem/hex/mul.mem", tmul);
    $readmemh("mem/hex/sh.mem", tsh);
    trow_dir = pick_dir_trow();
    $display("[INFO] 定向相位 trow=%0d (MUL[0]=%0d SH[0]=%0d)，随机相位 trow=0", trow_dir, tmul[trow_dir], tsh[trow_dir]);

    rst_n = 0; repeat (4) @(posedge clk); rst_n = 1;
    @(posedge clk);

    // ================= 相位 0：随机对拍（klen=320，满载 40 条目，wbase 在 arr=2） =================
    klen = 10'd320;
    fill_random();
    run_dut(0, "rand");
    begin
      int nn, np;
      check_all(0, "rand", nn, np);
      $display("[INFO] 随机相位 klen=%0d: checks=%0d errs=%0d cycles=%0d", klen, checks, errs, cyc);
    end

    // ================= 定向相位 1：负向溢出必须饱和到 -127（不能回绕成低 8 位） =================
    // 权重全 -8（int8 字节 0xF8）+ 激活全 +127 + klen=320（满载，sacc 放大 10×）
    // → sacc = 320*127*(-8) = -325,120；trow_dir 选出的行 SH≤10 → 必被钳到 -127。
    klen = 10'd320;
    trow = trow_dir[11:0];
    fill_directed(8'hF8, 8'h7F);
    run_dut(1, "neg");
    begin
      int nsat, pignore;
      check_all(1, "neg", nsat, pignore);
      $display("[INFO] 负向溢出定向相位(trow=%0d): %0d/%0d 输出 = 0x81(-127)", trow, nsat, nt*nrows);
      if (nsat == 0) begin errs++; $display("[FAIL] 负向溢出相位没有触发饱和（测试无效）"); end
    end

    // ================= 定向相位 2：正向溢出必须饱和到 +127 =================
    // 权重全 +7（int8 字节 0x07）+ 激活全 +127 + klen=320 → sacc = +284,480（强正值）
    klen = 10'd320;
    fill_directed(8'h07, 8'h7F);
    run_dut(2, "pos");
    begin
      int nsat, pignore;
      check_all(2, "pos", pignore, nsat);
      $display("[INFO] 正向溢出定向相位(trow=%0d): %0d/%0d 输出 = 0x7F(+127)", trow, nsat, nt*nrows);
      if (nsat == 0) begin errs++; $display("[FAIL] 正向溢出相位没有触发饱和（测试无效）"); end
    end

    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule
