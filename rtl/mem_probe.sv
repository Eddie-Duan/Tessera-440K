`timescale 1ns/1ps
// 只综合存储体的探针：拿到 wmem/amem 的真实 BRAM 数量
module mem_probe #(parameter int WW = 49216, AW = 9216) (
  input  logic clk, we,
  input  logic [15:0] waddr,
  input  logic [13:0] aaddr,
  input  logic [63:0] wdata,
  output logic [63:0] wq, aq
);
  (* rom_style = "block" *) logic [63:0] wmem [0:WW-1];
  logic [7:0] b0[0:AW-1], b1[0:AW-1], b2[0:AW-1], b3[0:AW-1];
  logic [7:0] b4[0:AW-1], b5[0:AW-1], b6[0:AW-1], b7[0:AW-1];
  initial $readmemh("mem/hex/w.mem", wmem);
  always_ff @(posedge clk) wq <= wmem[waddr];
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

