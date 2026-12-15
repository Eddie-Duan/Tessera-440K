// probe3：验证「3 个 32-bit 数组并行同步读 + 寄存选择位 mux」能否被 Vivado 映射成 block ROM。
// v20 首跑里三元表达式三选一（waddr[16] ? wm2[...] : wm1[...] : wm0[...]）被映射成 LUT
// （32768x32 × 3 → LUT，LUT 69,775 爆掉）；本探针验证拆开后是否 = 3×32 = 96 块 RAMB36。
module rom3_probe (
  input  logic        clk,
  input  logic [16:0] waddr,
  output logic [31:0] wdata
);
  (* rom_style = "block" *) logic [31:0] wm0 [0:32767];
  (* rom_style = "block" *) logic [31:0] wm1 [0:32767];
  (* rom_style = "block" *) logic [31:0] wm2 [0:32767];

  initial begin
    $readmemh("mem/hex/w0.mem", wm0);
    $readmemh("mem/hex/w1.mem", wm1);
    $readmemh("mem/hex/w2.mem", wm2);
  end

  logic [31:0] wq0, wq1, wq2;
  logic [1:0]  wsel_r;
  always_ff @(posedge clk) begin
    wq0    <= wm0[waddr[14:0]];
    wq1    <= wm1[waddr[14:0]];
    wq2    <= wm2[waddr[14:0]];
    wsel_r <= waddr[16:15];
  end
  assign wdata = (wsel_r == 2'd0) ? wq0 : (wsel_r == 2'd1) ? wq1 : wq2;
endmodule
