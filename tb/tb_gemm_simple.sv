`timescale 1ns/1ps
// ============================================================================
//  tb_gemm_simple.sv —— gemm_row 确定性简单用例（v28：64-bit 权重口）
//    * 权重全 1（每个 int8 字节 = 0x01 → 32-bit 字 0x0101_0101），激活全 1
//    * klen=16 字节 = 2 个 64-bit 行条目（每行 2 个 64-bit 字）；nt=2、nrows=8
//    * 权重 ROM：6 个 32-bit 数组 wm0..wm5；waddr[15:14]=pair、waddr[13:0]=off，
//      wdata（64-bit，地址拍后 1 拍有效）= {wm[2*pair+1][off], wm[2*pair][off]}；
//      wbase=0（64-bit 字偏移）。行 n 的基址 = n*(klen/8) = 2n 字 → 覆盖 0..15 字，
//      全在 pair0：lo32=wm0[0..15]、hi32=wm1[0..15]。
//    * per-channel 表：MUL=127、SH=1 → 期望每个输出 = (16*127+128)>>8 = 8
//    * 拍数公式（v28，E=klen/8=2，nq=ceil(nrows/4)=2，nt=2）：
//        一般式 4E + (nq-1)*max(4E, nt*(E+4)) + nt*(E+4)
//        = 8 + 1*max(8, 2*6=12) + 12 = 8 + 12 + 12 = 32 拍
//      （nt==1 时为 4E*nq + (E+4)；本 tb nt=2 走一般式）
// ============================================================================
module tb_gemm_simple;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0] nt = 2;  logic [8:0] nrows = 8;  logic [9:0] klen = 16;
  logic [15:0] wbase = 16'd0; logic [13:0] abase = 100, ybase = 200;
  logic [5:0] ystride = 1; logic [4:0] sh = 2;

  logic [11:0] trow = 12'd0;
  logic [15:0] waddr;  logic [63:0] wdata;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [63:0] wrdata; logic [7:0] wrsel; logic wr_en;

  // 6 个 32-bit 数组（tb 缩小到 512 深；读映射与契约一致：pair=waddr[15:14], off=waddr[13:0]）
  logic [31:0] wm0 [0:511], wm1 [0:511], wm2 [0:511];
  logic [31:0] wm3 [0:511], wm4 [0:511], wm5 [0:511];
  logic [63:0] amem [0:511];
  logic [63:0] wdata_r;
  logic [63:0] ardata_r;

  wire [1:0]  w_pair = waddr[15:14];
  wire [13:0] w_off  = waddr[13:0];
  always_ff @(posedge clk)
    wdata_r <= (w_pair == 2'd0) ? {wm1[w_off], wm0[w_off]} :
               (w_pair == 2'd1) ? {wm3[w_off], wm2[w_off]} :
                                  {wm5[w_off], wm4[w_off]};
  always_ff @(posedge clk) ardata_r <= amem[araddr];
  assign wdata  = wdata_r;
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

  gemm_row #(.TROWS(64), .NOTAB(1)) dut (
    .clk(clk), .rst_n(rst_n), .start(start), .nt(nt), .nrows(nrows), .klen(klen),
    .wbase(wbase), .trow(trow), .abase(abase), .ybase(ybase), .ystride(ystride), .sh(sh),
    .busy(busy), .done(done), .waddr(waddr), .wdata(wdata), .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrdata(wrdata), .wrsel(wrsel), .wr_en(wr_en)
  );

  always #5 clk = ~clk;
  always @(posedge clk) if (wr_en) $display("W wraddr=%0d sel=%b", wraddr, wrsel);

  integer i, m, n, errs, checks, cyc, ecyc;
  logic signed [7:0] got, exp;

  initial begin
    for (i = 0; i < 512; i++) begin
      wm0[i] = '0; wm1[i] = '0; wm2[i] = '0;
      wm3[i] = '0; wm4[i] = '0; wm5[i] = '0;
      amem[i] = '0;
    end
    // 每 32-bit 字 4 个 int8 = 1；每 64-bit 条目 = 8 个 1（lo32=wm0、hi32=wm1，pair0）；
    // row n 的基址 = n*(klen/8) = 2n 字 → 覆盖 64-bit 字 0..15（各数组下标 0..15）
    for (i = 0; i < 16; i++) begin wm0[i] = 32'h0101_0101; wm1[i] = 32'h0101_0101; end
    // 2 token × 16 字节 = 4 个 64-bit 字，每字节 = 1
    for (i = 0; i < 4; i++) amem[100+i] = {8{8'sd1}};
    for (i = 0; i < 64; i++) begin                  // per-channel 表：MUL=127、SH=1
      dut.mulrom[i] = 8'd127; dut.shrom[i] = 8'd1;
    end

    rst_n = 0; repeat (3) @(posedge clk); rst_n = 1;
    // 非阻塞驱动 start（寄存器输出语义，避免与 DUT 组合 waddr 同拍竞争）
    @(posedge clk); start <= 1'b1; @(posedge clk); start <= 1'b0;

    cyc = 0;
    // #1：等本拍 NBA 落地后再采样 done（数 start 采样拍 → done 拉高拍）
    while (!done && cyc < 100000) begin @(posedge clk); #1; cyc = cyc + 1; end
    if (cyc >= 100000) begin $display("[FAIL] timeout"); $fatal; end
    repeat (4) @(posedge clk);

    $display("DBG amem200=%h amem201=%h", amem[200], amem[201]);
    errs = 0; checks = 0;
    for (m = 0; m < nt; m++)
      for (n = 0; n < nrows; n++) begin
        got = amem[ybase + m*ystride + n/8][(n%8)*8 +: 8];
        exp = 8'sd8;              // 16 次乘加 ×127 >> 8 = 8
        checks++;
        if (got !== exp) begin
          errs++;
          if (errs < 6) $display("[FAIL] m=%0d n=%0d got=%0d exp=%0d", m, n, got, exp);
        end
      end
    // 拍数断言（v28 64-bit 权重口 + v24 行并行 4 行/拍 + 双缓冲）：E=klen/8；nq=ceil(nrows/4)；
    // 每 quad 载入 4 行 = 4E 拍（1 拍/条目）、运行 nt*(E+4) 拍，二者并行；
    //   一般  : 总拍数 = 4E + (nq-1)*max(4E, nt*(E+4)) + nt*(E+4)
    //   nt==1 : 总拍数 = 4E*nq + (E+4)
    // 本 tb：E=2、nq=2、nt=2 → 8 + 1*max(8, 12) + 12 = 32 拍。
    begin
      int e2, nq2, gap2;
      e2 = klen / 8;
      nq2 = (nrows + 3) / 4;
      if (nt == 1)
        ecyc = 4*e2*nq2 + (e2 + 4);
      else begin
        gap2 = (4*e2 > nt*(e2 + 4)) ? (4*e2) : (nt*(e2 + 4));
        ecyc = 4*e2 + (nq2 - 1)*gap2 + nt*(e2 + 4);
      end
    end
    if (cyc != ecyc) begin
      errs++;
      $display("[FAIL] cycles=%0d exp=%0d（v28：quad 间隔 max(4E, nt*(E+4))，E=klen/8；本 tb 16/8/2 → 32）", cyc, ecyc);
    end
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule
