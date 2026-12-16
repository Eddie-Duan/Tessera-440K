`timescale 1ns/1ps
// 单行 softmax（三遍法，全部字节操作；v26：三遍均流水化）
//   m = max(s) ; d = clamp(m - s, 0..15) ; e = EXP_LUT[d] (u8)
//   S = Σe ; R = floor(2^30 / S) ; p = sat8( (e*R) >> 23 )
//
// 流水化：每遍连续每拍发一个地址（共 stride_r 个），amem 读出有 2 拍延迟
// （地址寄存 1 拍 + 存储体寄存 1 拍），数据到达后按序处理（每拍一词）。
// 每遍 16 词 ≈ 18 拍（原 48 拍：每词 3 拍的 M1/M2/M3 三态）。
// 每行：max 18 + exp 18 + 除法 32 + prob 18 = 86 拍（原 176 拍）。
// 数值逐位不变（处理顺序、最大值比较、e/sum/R/p 公式与串行版完全相同）。
`include "tess_pkg.svh"
module softmax_row (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [7:0]  rows,
  input  logic [5:0]  stride_w,
  input  logic [13:0] base,
  output logic        busy,
  output logic        done,
  output logic [13:0] araddr,
  input  logic [63:0] ardata,
  output logic [13:0] wraddr,
  output logic [63:0] wrdata,
  output logic [7:0]  wrsel,
  output logic        wr_en
);
  localparam logic [2:0] S_IDLE=0, S_M=1, S_E=2, S_DIV=3, S_P=4, S_DONE=5;

  logic [2:0]  st;
  logic [7:0]  r, iss, prc;
  logic        q1, q2;            // 读流水有效（q2=数据到达本拍）
  logic signed [7:0] mx;
  logic [31:0] ssum, rr;
  logic [39:0] rem;
  logic [5:0]  div_i;
  logic [13:0] base_r;
  logic [5:0]  stride_r;
  logic [7:0]  rows_r;

  wire [13:0] raddr_iss = base_r + r * stride_r + iss;
  wire [13:0] raddr_prc = base_r + r * stride_r + prc;
  wire        issue_v   = (iss < stride_r);

  wire signed [7:0]  bmax8 = f_max8(ardata);
  wire [63:0]        e8    = f_exp8(ardata, int'(mx));
  wire signed [31:0] esum8 = f_esum8(ardata, int'(mx));
  wire [63:0]        p8    = f_prob8(ardata, rr);

  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 0; wr_en <= 0;
      r <= 0; iss <= 0; prc <= 0; q1 <= 0; q2 <= 0;
      mx <= -8'sd127; ssum <= 0; rr <= 0; rem <= 0; div_i <= 0;
      araddr <= 0; wraddr <= 0; wrdata <= 0; wrsel <= 0;
    end else begin
      done <= 1'b0; wr_en <= 1'b0;
      if (start && st == S_IDLE) begin
        base_r <= base; stride_r <= stride_w; rows_r <= rows;
        r <= 0; iss <= 0; prc <= 0; q1 <= 0; q2 <= 0;
        mx <= -8'sd127; ssum <= 0; div_i <= 0;
        st <= S_M;
      end else begin
        case (st)
          // ---------- 第 1 遍：逐词 max ----------
          S_M: begin
            if (issue_v) begin araddr <= raddr_iss; iss <= iss + 1'b1; end
            q2 <= q1; q1 <= issue_v;
            if (q2) begin
              if (bmax8 > mx) mx <= bmax8;
              if (prc == stride_r - 1) begin
                prc <= 0; iss <= 0; q1 <= 0; q2 <= 0; ssum <= 0; st <= S_E;
              end else begin
                prc <= prc + 1'b1;
              end
            end
          end
          // ---------- 第 2 遍：写回 e（并累加 S） ----------
          S_E: begin
            if (issue_v) begin araddr <= raddr_iss; iss <= iss + 1'b1; end
            q2 <= q1; q1 <= issue_v;
            if (q2) begin
              ssum   <= ssum + esum8;
              wraddr <= raddr_prc;
              wrdata <= e8;
              wrsel  <= 8'hFF;
              wr_en  <= 1'b1;
              if (prc == stride_r - 1) begin
                prc <= 0; iss <= 0; q1 <= 0; q2 <= 0; st <= S_DIV;
              end else begin
                prc <= prc + 1'b1;
              end
            end
          end
          // ---------- R = floor(2^30 / S) ----------
          S_DIV: begin
            if (div_i == 0) begin
              rem <= 40'd0; rr <= 32'd0; div_i <= 6'd31;
            end else begin
              automatic logic        nbit = (div_i == 6'd31);
              automatic logic [39:0] sh   = {rem[38:0], nbit};
              if (sh >= {8'd0, ssum}) begin
                rem <= sh - {8'd0, ssum};
                rr  <= (rr << 1) | 32'd1;
              end else begin
                rem <= sh;
                rr  <= (rr << 1);
              end
              div_i <= div_i - 6'd1;
              if (div_i == 6'd1) begin
                iss <= 0; prc <= 0; q1 <= 0; q2 <= 0; st <= S_P;
              end
            end
          end
          // ---------- 第 3 遍：写回 p ----------
          S_P: begin
            if (issue_v) begin araddr <= raddr_iss; iss <= iss + 1'b1; end
            q2 <= q1; q1 <= issue_v;
            if (q2) begin
              wraddr <= raddr_prc;
              wrdata <= p8;
              wrsel  <= 8'hFF;
              wr_en  <= 1'b1;
              if (prc == stride_r - 1) begin
                prc <= 0; iss <= 0; q1 <= 0; q2 <= 0;
                if (r == rows_r - 1) begin
                  st <= S_DONE; done <= 1'b1;
                end else begin
                  r <= r + 1'b1; mx <= -8'sd127; ssum <= 0; div_i <= 0; st <= S_M;
                end
              end else begin
                prc <= prc + 1'b1;
              end
            end
          end
          S_DONE: st <= S_IDLE;
          default: st <= S_IDLE;
        endcase
      end
    end
  end
endmodule
