`timescale 1ns/1ps
// ============================================================================
//  tok_detok.sv —— BPE token → 文本字节 的解码器（v21）
//
//  BPE 词表 512 个 token（9-bit，0..511）：
//    0      = EOS（空串，len=0，不产生任何字节）
//    1..89  = 基础字节（len=1）
//    90..511= 合并串（len=2..7；实际词表最长 7 字节）
//  反查表 mem/hex/detok.mem（512 × 64-bit，每行 16 个 hex）由
//  tools/tessera/make_hexmem.py 从词表生成，格式：
//    word = {b6, b5, b4, b3, b2, b1, b0, len}
//      len   = word[7:0]            （0..7）
//      byte i= word[8*(i+1) +: 8]   （i = 0..len-1，i=0 最先输出；len>4 时低字节在前）
//
//  时序（T0 = 采样到 start=1 的 posedge；start 只在 IDLE 被接受）：
//    T0+1      : busy=1，out_valid=0
//    T0+2      : busy=1，out_valid=0
//    T0+3      : out_valid=1，out_byte=byte0（首字节；此后逐拍背靠背，
//                共 len 拍，中间不插空拍）
//    len>=1    : busy 在最后一字节那一拍之后一拍落下（T0+3+len 处 busy=0）
//    len==0    : 无 out_valid；T0+1 busy=1、T0+2 busy=0
//
//  out_valid/out_byte 为寄存器输出；busy 在整个读表+输出期间保持 1，调用方
//  以"busy 由 1 变 0"作为该 token 完成的标志。
// ============================================================================
module tok_detok (
  input  logic       clk,
  input  logic       rst_n,
  input  logic       start,      // 单拍启动脉冲（仅 IDLE 有效）
  input  logic [8:0] tok,        // 9-bit token id（start 拍采样）
  output logic [7:0] out_byte,   // 当前输出字节
  output logic       out_valid,  // 字节有效（每字节 1 拍）
  output logic       busy,       // 解码进行中
  output logic       done        // 解码完成单拍（忙→闲那拍）
);

  // 512 × 64-bit 反查表：同步读（block ROM，1 拍读延迟 → 首字节总延迟 3 拍）
  (* rom_style = "block" *) logic [63:0] detok_rom [0:511];

  initial begin
    `ifndef NO_ROM
    $readmemh("mem/hex/detok.mem", detok_rom);
    `endif
  end

  localparam logic [1:0] S_IDLE = 2'd0,
                         S_LOAD = 2'd1,
                         S_EMIT = 2'd2,
                         S_DONE = 2'd3;

  logic [1:0]  st;
  logic [63:0] word_q;
  logic [63:0] sh;      // 剩余字节（低 8 位 = 下一个要输出的字节）
  logic [7:0]  rem;     // 剩余字节数

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st        <= S_IDLE;
      word_q    <= 64'd0;
      sh        <= 64'd0;
      rem       <= 8'd0;
      out_byte  <= 8'd0;
      out_valid <= 1'b0;
      busy      <= 1'b0;
      done      <= 1'b0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: begin
          out_valid <= 1'b0;
          if (start) begin
            word_q <= detok_rom[tok];   // 同步读：下一拍可用
            busy   <= 1'b1;
            st     <= S_LOAD;
          end else begin
            busy   <= 1'b0;
          end
        end
        S_LOAD: begin
          if (word_q[7:0] == 8'd0) begin
            // 空串（EOS）：不产生字节，直接结束
            busy <= 1'b0;
            st   <= S_IDLE;
          end else begin
            sh  <= word_q[63:8];
            rem <= word_q[7:0];
            st  <= S_EMIT;
          end
        end
        S_EMIT: begin
          out_byte  <= sh[7:0];
          out_valid <= 1'b1;
          sh        <= {8'd0, sh[63:8]};
          if (rem == 8'd1) begin
            rem <= 8'd0;
            st  <= S_DONE;
          end else begin
            rem <= rem - 8'd1;
          end
        end
        S_DONE: begin
          out_valid <= 1'b0;
          busy      <= 1'b0;
          done      <= 1'b1;
          st        <= S_IDLE;
        end
        default: begin
          out_valid <= 1'b0;
          busy      <= 1'b0;
          st        <= S_IDLE;
        end
      endcase
    end
  end

endmodule
