`timescale 1ns/1ps
// ============================================================================
//  tb_gemm_row.sv —— gemm_row（v28：64-bit 权重口）随机 + 定向对拍
//
//  权重格式（results/exp/C_spec.md §1/§4）：
//    * ROM 是 6 个 16,384 深的 32-bit 数组 wm0..wm5（共 98,304 字 = 393,216 B）；
//      64-bit 字索引 k = 0..49,151：pair = k[15:14]（0..2）、off = k[13:0]（0..16,383）；
//      word64[k] = {wm[2*pair+1][off], wm[2*pair][off]}（小端：低字节在 bit[7:0]）。
//    * waddr 16-bit = k 本身（waddr[15:14]=pair, waddr[13:0]=off），wdata 64-bit；
//      地址拍发 waddr，下一拍 wdata 有效（wdata_r <= word64[waddr]）。
//    * 每字 8 个 int8 权重（lane i 在 bits[8*i +: 8]）；wbase 是 64-bit 字偏移，
//      第 n 行、第 i 个权重在 字 = wbase + n*(klen/8) + i/8，字节 lane = i%8。
//    * 行缓冲条目 = 1 个 64-bit 字；每行 load = E = klen/8 拍（1 拍/条目，v27 为 2 拍/条目）；
//      run（v24 流水化）每拍 8 个 MAC（每 token 每行 E+3 拍 + 1 拍写，E=klen/8）。
//    * 本 tb 取 wbase = 16'd16376：第 0 行从 pair0 的 off=16376 起、跨到 pair1（16384=0x4000），
//      专门测试 pair/off 地址编码跨界；最大索引 = 16376+15*40+39 = 17015 < 49,152。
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
//  P1 L4F104 适配：per-channel 表行数 TROWS = 512 + NLAYER*(448 + 2*FFN)（L4F104 → 3,136；
//  L2F320 → 2,688），从 tess_pkg 推导；表由 mem/hex/mul.mem、sh.mem 灌入（BIST 导出后行数
//  与 TROWS 一致；表文件比 TROWS 短时尾部留默认恒等值，定向相位只会在真实行里选 trow）。
//  末尾追加两个"FFN 形状相位"（nt=3，随机对拍 + 拍数断言）：
//    * ffn_gateup：klen=FFN、nrows=min(FFN,128)。L4F104：klen=104（E=13）、nrows=104（nq=13）；
//      L2F320：klen=320（E=40）、nrows=128（nq=16；原设计 gate/up 按 128 行分块，nrows=320 的
//      单次调用超出 gemm_row 的 nq 位宽，不是合法形状）。
//    * ffn_down：klen=FFN、nrows=128。L4F104：down = 128×104（nq=16）；L2F320：klen=320、nrows=128。
//  另断言拍数（v29，E=klen/8，nq=ceil(nrows/8)）：
//    一般  : 8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)
//    nt==1 : 8E*nq + (E+4)
//  把"每拍 1 个 64-bit 字载入 + 每拍 8 行 × 8-MAC"的吞吐与 oct 间隔钉死（v29 行并行 8 行 + 64-bit 口）。
//  算例（随机相位/定向相位同参数）：klen=320 (E=40)、nrows=16 (nq=2)、nt=3
//    → 8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)
//    = 320 + 1*max(320, 3*44=132) + 132 = 320 + 320 + 132 = 772 拍（与 v28 同值：nq 减半、每 oct 载入翻倍）。
// ============================================================================
`include "tess_pkg.svh"

module tb_gemm_row;
  localparam int WW = 16384;              // 每个 32-bit 权重数组的字数（6 个数组 = 98,304 字 = 393,216 B）
  // per-channel 表行数：emb 512 + NLAYER 层 × (448 + 2*FFN)。L4F104 → 3,136；L2F320 → 2,688。
  localparam int TROWS = 512 + NLAYER*(448 + 2*FFN);

  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0]  nt      = 3;
  logic [8:0]  nrows   = 16;
  logic [9:0]  klen    = 10'd320;         // 主相位：FFN 宽度 320 B = 40 条目（满载 KMAXW）
  logic [15:0] wbase   = 16'd16376;       // 64-bit 字偏移 0x3FF8：跨 pair0→pair1 边界（16384）
  logic [13:0] abase   = 14'd100;
  logic [13:0] ybase   = 14'd300;
  logic [5:0]  ystride = 6'd2;
  logic [4:0]  sh      = 5'd2;

  logic [11:0] trow = 12'd0;
  logic [15:0] waddr;  logic [63:0] wdata;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [63:0] wrdata; logic [7:0] wrsel; logic wr_en;

  // ---------------------------------------------------------------- 存储模型
  // 按契约把 16-bit waddr 拆成 {pair[1:0], off[13:0]} 查 6 个数组，验证 DUT 的地址编码：
  //   pair=0 → {wm1,wm0}；pair=1 → {wm3,wm2}；pair=2 → {wm5,wm4}；各数组按 off 读取。
  logic [31:0] wm0 [0:WW-1];
  logic [31:0] wm1 [0:WW-1];
  logic [31:0] wm2 [0:WW-1];
  logic [31:0] wm3 [0:WW-1];
  logic [31:0] wm4 [0:WW-1];
  logic [31:0] wm5 [0:WW-1];
  logic [63:0] amem [0:1023];
  logic [63:0] wdata_r;
  logic [63:0] ardata_r;

  wire [1:0]  w_pair = waddr[15:14];
  wire [13:0] w_off  = waddr[13:0];
  always_ff @(posedge clk)
    wdata_r <= (w_pair == 2'd0) ? {wm1[w_off], wm0[w_off]} :
               (w_pair == 2'd1) ? {wm3[w_off], wm2[w_off]} :
                                  {wm5[w_off], wm4[w_off]};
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

  // 参考模型：16-bit 64-bit 字索引 idx → {wm[2p+1][off], wm[2p][off]}（p=idx[15:14], off=idx[13:0]）
  function automatic logic [63:0] wrd64(input int idx);
    int p, o;
    p = (idx >> 14) & 3;
    o = idx & 16383;
    case (p)
      0:       wrd64 = {wm1[o], wm0[o]};
      1:       wrd64 = {wm3[o], wm2[o]};
      default: wrd64 = {wm5[o], wm4[o]};
    endcase
  endfunction

  // 注：原版用 NOTAB(1)+未初始化 tmul/tsh，DUT 与参考都读 X、!== 恒真（空转 PASS）。
  // 现在读真实表（NOTAB=0），参考用同一份表；另加负向/正向溢出定向相位。
  gemm_row #(.KMAXW(64), .TROWS(TROWS), .NOTAB(0)) dut (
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
  logic [15:0] tmul [0:TROWS-1];
  logic [7:0]  tsh  [0:TROWS-1];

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

  // 期望拍数（v29 行并行 8 行/oct + 双缓冲，见 rtl/gemm_row.sv 头注）：
  //   E = klen/8（= 每行 64-bit 条目数）；nq = ceil(nr/8) 个 oct；
  //   每 oct 载入 8 行 = 8E 拍（1 拍/条目）、运行 nt*(E+4) 拍；载入器与 runner 并行，
  //   oct 间隔 = max(8E, nt*(E+4))；
  //     一般  : 总拍数 = 8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)
  //     nt==1 : 总拍数 = 8E*nq + (E+4)
  //   算例：klen=320 (E=40)、nrows=16 (nq=2)、nt=3
  //     → 320 + 1*max(320, 3*44=132) + 132 = 320 + 320 + 132 = 772。
  function automatic int exp_cycles(input int nr, input int ntt, input int kl);
    int e, nq, gap;
    e = kl / 8;
    nq = (nr + 7) / 8;
    if (ntt == 1)
      exp_cycles = 8 * e * nq + (e + 4);
    else begin
      gap = (8 * e > ntt * (e + 4)) ? (8 * e) : (ntt * (e + 4));
      exp_cycles = 8 * e + (nq - 1) * gap + ntt * (e + 4);
    end
  endfunction

  // 选定向相位的 trow：找 16 行连续、且满足饱和条件 |sacc|·MUL/2^(7+SH) ≥ 127 的表行
  // （sacc 幅度 325,120；Q7 时等价于 SH≤10，Q15 时等价于表值 tsh≤18）。
  // 表重训后 LM 恒等行（MUL=127/SH=0）若仍在尾部，这里会选到它们；找不到则回退 0。
  function automatic int pick_dir_trow();
    int b, j, ok;
    for (b = 0; b + 16 <= TROWS; b++) begin
      ok = 1;
      for (j = 0; j < 16; j++)
        if (longint'(tmul[b + j]) * 44'sd325120 <
            44'sd127 * (44'sd1 << (7 + int'(tsh[b + j])))) ok = 0;
      if (ok) return b;
    end
    return 0;
  endfunction

  // 全空间随机数据（权重 + 激活）
  task automatic fill_random();
    for (i = 0; i < WW; i++) begin
      next_word(wm0[i]); next_word(wm1[i]); next_word(wm2[i]);
      next_word(wm3[i]); next_word(wm4[i]); next_word(wm5[i]);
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
    for (i = 0; i < WW; i++) begin
      wm0[i] = ww; wm1[i] = ww; wm2[i] = ww;
      wm3[i] = ww; wm4[i] = ww; wm5[i] = ww;
    end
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
          // v28：行内第 k 个权重在 64-bit 字 = wbase + n*(klen/8) + k/8，字节 lane = k%8
          automatic logic [63:0] ww = wrd64(wbase + n*(klen/8) + k/8);
          automatic logic signed [7:0] wv = ww[(k%8)*8 +: 8];
          sacc = sacc + av * wv;
        end
        // per-channel 表：DUT 用 mulrom[trow + n]/shrom[trow + n]（行基址 trow），参考同源
        exp = f_sat8(f_rshmul(sacc, tmul[trow + n], 7 + int'(tsh[trow + n])));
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
    // 拍数断言：v29 每拍 1 个 64-bit 条目（load E 拍/行 = 8E 拍/oct）
    ecyc = exp_cycles(nrows, nt, klen);
    if (cyc != ecyc) begin
      errs++;
      $display("[FAIL] %s cycles=%0d exp=%0d（v29：oct 间隔 max(8E, nt*(E+4))，E=klen/8；算例 320/16/3 → 772）",
               tag, cyc, ecyc);
    end
  endtask

  initial begin
    int trow_dir;
    errs = 0; checks = 0; seed = 32'h1234_5678;
    // 默认恒等行（MUL=127, SH=0）：表文件比 TROWS 短时（例如 L4F104 RTL 跑旧 L2F320 hex 表）尾部不会留 X
    for (int ti = 0; ti < TROWS; ti++) begin tmul[ti] = 16'd127; tsh[ti] = 8'd0; end
    $readmemh("mem/hex/mul.mem", tmul);
    $readmemh("mem/hex/sh.mem", tsh);
    trow_dir = pick_dir_trow();
    $display("[INFO] 定向相位 trow=%0d (MUL[0]=%0d SH[0]=%0d)，随机相位 trow=0", trow_dir, tmul[trow_dir], tsh[trow_dir]);

    rst_n = 0; repeat (4) @(posedge clk); rst_n = 1;
    @(posedge clk);

    // ================= 相位 0：随机对拍（klen=320，满载 40 条目，wbase=16376 跨 pair0→pair1） =================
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

    // ============ 相位 3：FFN 形状 —— gate/up 块（klen=FFN；nrows=min(FFN,128)） ============
    // L4F104：klen=104（E=13）、nrows=104（nq=13，正好 13 个满 oct）；L2F320：klen=320（E=40）、
    // nrows=128（nq=16；原设计 gate/up 按 128 行分块，nrows=320 的单次调用超出 gemm_row 的 nq 位宽，
    // 不是合法形状，故取 128）。ystride=ceil(nrows/8)（L4 13、L2 16）字/token，避免 3 个 token 行覆盖。
    klen = FFN[9:0];
    nrows = (FFN < 128) ? FFN[8:0] : 9'd128;
    ystride = (nrows + 7) / 8;
    trow = 12'd0;
    fill_random();
    run_dut(3, "ffn_gateup");
    begin
      int nn, np;
      check_all(3, "ffn_gateup", nn, np);
      $display("[INFO] FFN gate/up 形状相位 klen=%0d nrows=%0d: checks=%0d errs=%0d cycles=%0d (exp=%0d)",
               klen, nrows, checks, errs, cyc, exp_cycles(nrows, nt, klen));
    end

    // ============ 相位 4：FFN 形状 —— down 矩阵（klen=FFN, nrows=128） ============
    // L4F104：down = 128×104（klen=104, nrows=128 → nq=16）；L2F320：klen=320, nrows=128。
    nrows = 9'd128;
    ystride = (nrows + 7) / 8;
    trow = 12'd0;
    fill_random();
    run_dut(4, "ffn_down");
    begin
      int nn, np;
      check_all(4, "ffn_down", nn, np);
      $display("[INFO] FFN down 形状相位 klen=%0d nrows=%0d: checks=%0d errs=%0d cycles=%0d (exp=%0d)",
               klen, nrows, checks, errs, cyc, exp_cycles(nrows, nt, klen));
    end

    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule
