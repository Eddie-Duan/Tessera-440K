`timescale 1ns/1ps
// ============================================================================
//  tb_gemm_simple.sv —— gemm_row 确定性简单用例（int8 权重新格式）
//    * 权重全 1（每个 int8 字节 = 0x01 → 32-bit 字 0x0101_0101），激活全 1
//    * klen=16 字节 = 4 个 32-bit 字 = 2 个 64-bit 行条目；nt=2、nrows=8
//    * wbase 单位是 32-bit 字；17-bit waddr = {arr[1:0], addr[14:0]}（arr=waddr[16:15]）
//    * per-channel 表：MUL=127、SH=1 → 期望每个输出 = (16*127+128)>>8 = 8
//    * 断言拍数 = 2E+(nr-1)*max(2E,nt*(E+4))+nt*(E+4)（v23 双缓冲：load 2E/行、run nt*(E+4)/行，两路并行）
// ============================================================================
module tb_gemm_simple;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0] nt = 2;  logic [8:0] nrows = 8;  logic [9:0] klen = 16;
  logic [16:0] wbase = 17'd0; logic [13:0] abase = 100, ybase = 200;
  logic [5:0] ystride = 1; logic [4:0] sh = 2;

  logic [11:0] trow = 12'd0;
  logic [16:0] waddr;  logic [31:0] wdata;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [63:0] wrdata; logic [7:0] wrsel; logic wr_en;

  // 3 个 32-bit 数组（按契约 {arr[1:0], addr[14:0]} 选数组）
  logic [31:0] wm0 [0:511], wm1 [0:511], wm2 [0:511];
  logic [63:0] amem [0:511];
  logic [31:0] wdata_r;
  logic [63:0] ardata_r;

  wire [1:0] w_arr = waddr[16:15];
  always_ff @(posedge clk)
    wdata_r <= (w_arr == 2'd0) ? wm0[waddr[14:0]] :
               (w_arr == 2'd1) ? wm1[waddr[14:0]] : wm2[waddr[14:0]];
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
    for (i = 0; i < 512; i++) begin wm0[i] = '0; wm1[i] = '0; wm2[i] = '0; amem[i] = '0; end
    // 每字 4 个 int8 = 1；row n 的基址 = n*(klen/4) = 4n 字 → 覆盖 0..31 字
    for (i = 0; i < 32; i++) wm0[i] = 32'h0101_0101;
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
    // 拍数断言（v24 行并行 4 行/拍 + 双缓冲）：E=klen/8；nq=ceil(nrows/4) 个 quad；
    // 每 quad 载入 4 行 = 8E 拍、运行 nt*(E+4) 拍，二者并行；
    // 总拍数 = 8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)
    begin
      int e2, nq2, gap2;
      e2 = klen / 8;
      nq2 = (nrows + 3) / 4;
      gap2 = (8*e2 > nt*(e2 + 4)) ? (8*e2) : (nt*(e2 + 4));
      ecyc = 8*e2 + (nq2 - 1)*gap2 + nt*(e2 + 4);
    end
    if (cyc != ecyc) begin
      errs++;
      $display("[FAIL] cycles=%0d exp=%0d（v24 行并行：quad 间隔 max(8E, nt*(E+4))）", cyc, ecyc);
    end
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule
