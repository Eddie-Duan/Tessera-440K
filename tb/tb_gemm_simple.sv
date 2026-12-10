`timescale 1ns/1ps
// 确定性简单用例：权重全 1（int4 打包成 0x1111...）、激活全 1，检查数据通路与半字选择
module tb_gemm_simple;
  logic clk = 0, rst_n = 0, start = 0, busy, done;
  logic [6:0] nt = 2;  logic [8:0] nrows = 8;  logic [9:0] klen = 16;
  logic [15:0] wbase = 0; logic [13:0] abase = 100, ybase = 200;
  logic [5:0] ystride = 1; logic [4:0] sh = 2;

  logic [11:0] trow = 12'd0;
  logic [15:0] waddr;  logic [63:0] wdata;
  logic [13:0] araddr; logic [63:0] ardata;
  logic [13:0] wraddr; logic [7:0] wrbyte; logic [7:0] wrsel; logic wr_en;

  logic [63:0] wmem [0:511], amem [0:511];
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

  gemm_row #(.TROWS(64), .NOTAB(1)) dut (
    .clk(clk), .rst_n(rst_n), .start(start), .nt(nt), .nrows(nrows), .klen(klen),
    .wbase(wbase), .trow(trow), .abase(abase), .ybase(ybase), .ystride(ystride), .sh(sh),
    .busy(busy), .done(done), .waddr(waddr), .wdata(wdata), .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrbyte(wrbyte), .wrsel(wrsel), .wr_en(wr_en)
  );

  always #5 clk = ~clk;
  always @(posedge clk) if (wr_en) $display("W n=%0d m=%0d word=%0d sel=%b st=%0d", dut.n, dut.m, wraddr, wrsel, dut.st);

  integer i, m, n, errs, checks, cyc;
  logic signed [7:0] got, exp;

  initial begin
    for (i = 0; i < 512; i++) begin wmem[i] = '0; amem[i] = '0; end
    for (i = 0; i < 16; i++) wmem[i] = 64'h1111_1111_1111_1111;  // 每字 16 个 int4 = 1
    for (i = 0; i < 4; i++) amem[100+i] = {8{8'sd1}};// 2 token × 16 字节
    for (i = 0; i < 64; i++) begin                  // per-channel 表：MUL=127、SH=1
      dut.mulrom[i] = 8'd127; dut.shrom[i] = 8'd1;
    end

    rst_n = 0; repeat (3) @(posedge clk); rst_n = 1;
    @(posedge clk); start = 1; @(posedge clk); start = 0;

    cyc = 0;
    while (!done && cyc < 100000) begin @(posedge clk); cyc = cyc + 1; end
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
    if (errs == 0) $display("[PASS] %0d/%0d cycles=%0d", checks, checks, cyc);
    else           $display("[FAIL] %0d/%0d", checks-errs, checks);
    $finish;
  end
endmodule




