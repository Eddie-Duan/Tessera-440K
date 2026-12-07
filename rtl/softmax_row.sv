`timescale 1ns/1ps
// 单行 softmax（三遍法，全部字节操作）
//   m = max(s) ; d = clamp(m - s, 0..15) ; e = EXP_LUT[d] (u8)
//   S = Σe ; R = floor(2^30 / S) ; p = sat8( (e*R) >> 23 )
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
  localparam logic [3:0] S_IDLE=0, S_M1=1, S_M2=2, S_M3=3,
                         S_E1=4, S_E2=5, S_E3=6, S_DIV=7,
                         S_P1=8, S_P2=9, S_P3=10, S_DONE=11;

  logic [3:0]  st;
  logic [7:0]  r, j;
  logic signed [7:0] mx;
  logic [31:0] ssum, rr;
  logic [39:0] rem;
  logic [5:0]  div_i;
  logic [13:0] base_r;
  logic [5:0]  stride_r;
  logic [7:0]  rows_r;

  wire [13:0] raddr = base_r + r * stride_r + {8'b0, j};

  wire signed [7:0]  bmax8 = f_max8(ardata);
  wire [63:0]        e8    = f_exp8(ardata, int'(mx));
  wire signed [31:0] esum8 = f_esum8(ardata, int'(mx));
  wire [63:0]        p8    = f_prob8(ardata, rr);

  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 0; wr_en <= 0;
      r <= 0; j <= 0; mx <= -8'sd127; ssum <= 0; rr <= 0; rem <= 0; div_i <= 0;
      araddr <= 0; wraddr <= 0; wrdata <= 0; wrsel <= 0;
    end else begin
      done <= 1'b0; wr_en <= 1'b0;
      if (start && st == S_IDLE) begin
        base_r <= base; stride_r <= stride_w; rows_r <= rows;
        r <= 0; j <= 0; mx <= -8'sd127; ssum <= 0; div_i <= 0;
        st <= S_M1;
      end else begin
        case (st)
          S_M1: begin araddr <= raddr; st <= S_M2; end
          S_M2: st <= S_M3;
          S_M3: begin
            if (bmax8 > mx) mx <= bmax8;
            if (j == stride_r - 1) begin j <= 0; ssum <= 0; st <= S_E1; end
            else begin j <= j + 1'b1; st <= S_M1; end
          end
          S_E1: begin araddr <= raddr; st <= S_E2; end
          S_E2: st <= S_E3;
          S_E3: begin
            ssum   <= ssum + esum8;
            wraddr <= raddr;
            wrdata <= e8;
            wrsel  <= 8'hFF;
            wr_en  <= 1'b1;
            if (j == stride_r - 1) begin j <= 0; st <= S_DIV; end
            else begin j <= j + 1'b1; st <= S_E1; end
          end
          // R = floor(2^30 / S)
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
              if (div_i == 6'd1) begin j <= 0; st <= S_P1; end
            end
          end
          S_P1: begin araddr <= raddr; st <= S_P2; end
          S_P2: st <= S_P3;
          S_P3: begin
            wraddr <= raddr;
            wrdata <= p8;
            wrsel  <= 8'hFF;
            wr_en  <= 1'b1;
            if (j == stride_r - 1) begin
              j <= 0;
              if (r == rows_r - 1) begin st <= S_DONE; done <= 1'b1; end
              else begin r <= r + 1'b1; mx <= -8'sd127; ssum <= 0; div_i <= 0; st <= S_M1; end
            end else begin j <= j + 1'b1; st <= S_P1; end
          end
          S_DONE: st <= S_IDLE;
          default: st <= S_IDLE;
        endcase
      end
    end
  end
endmodule
