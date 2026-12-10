`timescale 1ns/1ps
// ============================================================================
//  kv_cache.sv —— K/V 两块 BRAM（每块 8 位 one-hot 字节使能写口 + 1 拍延迟读口）
//
//  布局（CONTRACT 第 4 节）：K[layer][pos][kvh][HD]，HD=16 字节
//    地址(字) = layer*LSTR + pos*4 + kvh*2 + w      （4 字 = 2 kv 头 × 2 字）
//      LSTR = TMAX*4 = 512 字/层            → 2 层 = 1024 字 = 8192 字节
//      HD 的 16 字节 = 2 个 64 位字
//
//  写 K / 写 V / 读 K / 读 V 是四组独立端口：
//    * 写口带 8 位 one-hot 字节使能（wrsel[i] 选 wrdata 的第 i 字节）；
//    * 读口同步读，rdata 比 raddr 滞后 1 拍（与 amem/wmem 的 BRAM 模型一致）。
//
//  说明：sched 按给定内存映射把 KV 放在 amem 的 KVK/KVV 区（4096..6143），
//  本模块是"把 KV 拆成独立 BRAM"的等价实现，供顶层按资源情况替换。
// ============================================================================
`include "tess_pkg.svh"

module kv_cache #(
  parameter int NL    = NLAYER,   // 层数
  parameter int TMAXP = TMAX,     // 位置上限
  parameter int KVHP  = KVHEAD,   // KV 头数
  parameter int HDP   = HDIM      // 头维（字节）
) (
  input  logic        clk,
  input  logic        rst_n,

  // ---- K 写口 ----
  input  logic        k_we,
  input  logic [10:0] k_waddr,
  input  logic [63:0] k_wdata,
  input  logic [7:0]  k_wsel,
  // ---- V 写口 ----
  input  logic        v_we,
  input  logic [10:0] v_waddr,
  input  logic [63:0] v_wdata,
  input  logic [7:0]  v_wsel,
  // ---- K 读口（1 拍延迟）----
  input  logic        k_re,
  input  logic [10:0] k_raddr,
  output logic [63:0] k_rdata,
  // ---- V 读口（1 拍延迟）----
  input  logic        v_re,
  input  logic [10:0] v_raddr,
  output logic [63:0] v_rdata
);
  localparam int WT    = KVHP * HDP / 8;         // 每 token 字数 = 4
  localparam int LSTR  = TMAXP * WT;             // 每层字数 = 512
  localparam int DEPTH = NL * LSTR;              // 1024

  logic [63:0] kmem [0:DEPTH-1];
  logic [63:0] vmem [0:DEPTH-1];

  // 字节写入辅助：wrsel 的每一位选一个字节
  function automatic logic [63:0] f_wrbytes(input logic [63:0] old,
                                            input logic [63:0] neu,
                                            input logic [7:0]  sel);
    logic [63:0] o;
    for (int i = 0; i < 8; i++)
      o[i*8 +: 8] = sel[i] ? neu[i*8 +: 8] : old[i*8 +: 8];
    return o;
  endfunction

  // 地址拼装辅助（给上层用）：addr = layer*512 + pos*4 + kvh*2 + w
  function automatic logic [10:0] f_kv_addr(input int layer, input int pos,
                                            input int kvh,   input int w);
    f_kv_addr = layer * LSTR + pos * WT + kvh * (HDP / 8) + w;
  endfunction

  // ---- 写口（BRAM 无复位：上电内容由写入决定）----
  always_ff @(posedge clk) begin
    if (k_we) kmem[k_waddr] <= f_wrbytes(kmem[k_waddr], k_wdata, k_wsel);
    if (v_we) vmem[v_waddr] <= f_wrbytes(vmem[v_waddr], v_wdata, v_wsel);
  end

  // ---- 读口（同步读 1 拍延迟；re 无效时保持上一次的值）----
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      k_rdata <= '0;
      v_rdata <= '0;
    end else begin
      if (k_re) k_rdata <= kmem[k_raddr];
      if (v_re) v_rdata <= vmem[v_raddr];
    end
  end
endmodule
