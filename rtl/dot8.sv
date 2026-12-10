`timescale 1ns/1ps
// 8 路 int8 点积：单周期组合输出（可选寄存）
`include "tess_pkg.svh"
module dot8 (
  input  logic signed [63:0] a,
  input  logic signed [63:0] b,
  output logic signed [31:0] acc
);
  logic signed [31:0] s;
  integer i;
  always_comb begin
    s = 32'sd0;
    for (i = 0; i < 8; i++)
      s = s + $signed(a[i*8 +: 8]) * $signed(b[i*8 +: 8]);
    acc = s;
  end
endmodule

