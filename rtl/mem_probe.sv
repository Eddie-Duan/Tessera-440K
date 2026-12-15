`timescale 1ns/1ps
// 只综合存储体的探针：拿到 3×32-bit wmem（int8 ROM 数组）+ amem 的真实 BRAM 数量
// int8：wm0/wm1/wm2 各 32,768 × 32-bit（字地址 {arr[1:0], addr[14:0]}，1 拍读）；
//       amem 仍是 8 bank × 8-bit（AW = 5120 + 64*(FFN/8)，FFN=320 → 7680）。
module mem_probe #(parameter int WW = 32768, AW = 7680) (
  input  logic clk, we,
  input  logic [16:0] waddr,
  input  logic [13:0] aaddr,
  input  logic [63:0] wdata,
  output logic [31:0] wq,
  output logic [63:0] aq
);
  (* rom_style = "block" *) logic [31:0] wm0 [0:WW-1];
  (* rom_style = "block" *) logic [31:0] wm1 [0:WW-1];
  (* rom_style = "block" *) logic [31:0] wm2 [0:WW-1];
  logic [7:0] b0[0:AW-1], b1[0:AW-1], b2[0:AW-1], b3[0:AW-1];
  logic [7:0] b4[0:AW-1], b5[0:AW-1], b6[0:AW-1], b7[0:AW-1];
  initial begin
    $readmemh("mem/hex/w0.mem", wm0);
    $readmemh("mem/hex/w1.mem", wm1);
    $readmemh("mem/hex/w2.mem", wm2);
  end
  always_ff @(posedge clk)
    wq <= waddr[16] ? wm2[waddr[14:0]] :
          waddr[15] ? wm1[waddr[14:0]] : wm0[waddr[14:0]];
  always_ff @(posedge clk) begin
    if (we) begin
      b0[aaddr] <= wdata[ 7: 0]; b1[aaddr] <= wdata[15: 8];
      b2[aaddr] <= wdata[23:16]; b3[aaddr] <= wdata[31:24];
      b4[aaddr] <= wdata[39:32]; b5[aaddr] <= wdata[47:40];
      b6[aaddr] <= wdata[55:48]; b7[aaddr] <= wdata[63:56];
    end
    aq <= {b7[aaddr],b6[aaddr],b5[aaddr],b4[aaddr],b3[aaddr],b2[aaddr],b1[aaddr],b0[aaddr]};
  end
endmodule
