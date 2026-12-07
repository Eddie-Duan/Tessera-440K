`timescale 1ns/1ps
// RoPE：对 Q[nt][8][16] 与 K[nt][2][16] 就地旋转
//   cos/sin LUT：每 (pos, head) 2 个字，每字 4 对（4 × int16）
//   索引 = pos*16 + head*2 + w
`include "tess_pkg.svh"
module rope (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [6:0]  nt,
  input  logic [7:0]  pos0,        // 第一个 token 的位置
  input  logic [13:0] qbase,       // Q 首字地址
  input  logic [13:0] kbase,       // K 首字地址（每 token 4 字：2 kv 头 × 2 字）
  output logic        busy,
  output logic        done,
  output logic [13:0] araddr,
  input  logic [63:0] ardata,
  output logic [13:0] wraddr,
  output logic [63:0] wrdata,
  output logic [7:0]  wrsel,
  output logic        wr_en,
  output logic [11:0] caddr,
  input  logic [63:0] cdata,
  output logic [11:0] saddr,
  input  logic [63:0] sdata
);
  localparam logic [2:0] S_IDLE=0, S_RA=1, S_RB=2, S_RC=3, S_W=4, S_DONE=5;

  logic [2:0]  st;
  logic [7:0]  m, j;               // m: token, j: 0..15 (Q) 或 0..3 (K)
  logic [7:0]  pos0_r;
  logic [13:0] qbase_r, kbase_r;
  logic [6:0]  nt_r;
  logic        phase;              // 0 = Q, 1 = K

  wire [7:0] pos = pos0_r + m;
  wire [7:0] head_q = {2'b0, j[3:1]};             // j/2 = head
  wire [11:0] idx_q = pos * 12'd16 + {4'b0, j};   // pos*16 + j
  wire [11:0] idx_k = pos * 12'd16 + {9'b0, j[1:0]}; // 用 head0 的 LUT
  wire [11:0] cidx  = phase ? idx_k : idx_q;

  assign caddr = cidx;
  assign saddr = cidx;

  wire [63:0] rot = f_rope8(ardata, cdata, sdata);
  wire [13:0] cur = phase ? (kbase_r + m * 14'd4 + {9'b0, j[1:0]})
                          : (qbase_r + (m << 4) + {8'b0, j});
  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 0; wr_en <= 0;
      m <= 0; j <= 0; phase <= 0;
      araddr <= 0; wraddr <= 0; wrdata <= 0; wrsel <= 0;
    end else begin
      done <= 1'b0; wr_en <= 1'b0;
      if (start && st == S_IDLE) begin
        nt_r <= nt; pos0_r <= pos0; qbase_r <= qbase; kbase_r <= kbase;
        m <= 0; j <= 0; phase <= 0; st <= S_RA;
      end else begin
        case (st)
          S_RA: begin araddr <= cur; st <= S_RB; end
          S_RB: st <= S_RC;                       // cos/sin 也在此刻就绪
          S_RC: begin
            wraddr <= cur; wrdata <= rot; wrsel <= 8'hFF; wr_en <= 1'b1;
            if (!phase) begin
              if (j == 8'd15) begin j <= 0; m <= m + 1'b1;
                if (m == nt_r - 1) begin phase <= 1'b1; m <= 0; end
                st <= S_RA;
              end else begin j <= j + 1'b1; st <= S_RA; end
            end else begin
              if (j == 8'd3) begin
                j <= 0; m <= m + 1'b1;
                if (m == nt_r - 1) begin st <= S_DONE; done <= 1'b1; end
                else st <= S_RA;
              end else begin j <= j + 1'b1; st <= S_RA; end
            end
          end
          S_DONE: st <= S_IDLE;
          default: st <= S_IDLE;
        endcase
      end
    end
  end
endmodule
