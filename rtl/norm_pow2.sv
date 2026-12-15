`timescale 1ns/1ps
// Pow2-RMSNorm：两遍法
//   pass1: ss = Σ x²        → k = (bitlen(ss)-7) >> 1（指数取半、向下取整）
//   pass2: y = sat8(rs(x*γ, k))，整字写回（8 字节）
// 取半的原因：2^k ≈ r（均方根）而不是 r²，输出保留足够电平（见 CONTRACT §2.4）。
// 与 tools/tessera/ref_int.py 的 _norm() 用同一表达式，Python 与 RTL 逐位一致。
`include "tess_pkg.svh"
module norm_pow2 (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [6:0]  nt,          // token 数
  input  logic [13:0] base,        // X 首字地址（token0 第 0 字节）
  input  logic [5:0]  stride_w,    // 每 token 字数（D/8 = 16）
  input  logic [15:0] gam_base,    // γ 行基址（gram 字地址；16 字 = 128 字节，行 r=0..3）
  output logic        busy,
  output logic        done,
  output logic [13:0] araddr,
  input  logic [63:0] ardata,
  output logic [13:0] wraddr,
  output logic [63:0] wrdata,
  output logic [7:0]  wrsel,
  output logic        wr_en,
  output logic [15:0] gaddr,
  input  logic [63:0] gdata
);
  localparam logic [3:0] S_IDLE=4'd0, S_P1A=4'd1, S_P1B=4'd2, S_P1C=4'd3,
                         S_P2A=4'd4, S_P2B=4'd5, S_P2C=4'd6, S_DONE=4'd7,
                         S_P1D=4'd8;      // pass1 第 2 级（平方和 → ss / ksh）

  logic [3:0]  st;
  logic [7:0]  m, j;
  logic [31:0] ss;
  logic [4:0]  ksh;
  logic [13:0] base_r;
  logic [5:0]  stride_r;
  logic [15:0] gam_r;

  // pass1 平方和拆成两级流水：原来 "8 次平方 + 串行累加 + bitlen + 减 7" 全在一拍，
  // 实测 22.4 ns / 32 级（流水化后最差路径）。这里 级1 存 8 个平方、级2 走平衡树。
  logic [14:0] sq_p [0:7];            // int8² ≤ 16384
  logic [16:0] sq_t0 [0:3];
  logic [18:0] sq_t1 [0:1];
  logic [31:0] sq_sum;
  always_comb begin
    for (int i = 0; i < 4; i++) sq_t0[i] = sq_p[2*i] + sq_p[2*i+1];
    sq_t1[0] = sq_t0[0] + sq_t0[1];
    sq_t1[1] = sq_t0[2] + sq_t0[3];
    sq_sum   = sq_t1[0] + sq_t1[1];   // 与 f_sq8(ardata) 逐值相等（整数精确）
  end

  wire [63:0] norm8 = f_norm8(ardata, gdata, int'(ksh));

  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 0; wr_en <= 0;
      m <= 0; j <= 0; ss <= 0; ksh <= 0;
      araddr <= 0; wraddr <= 0; wrdata <= 0; wrsel <= 0; gaddr <= 0;
    end else begin
      done  <= 1'b0;
      wr_en <= 1'b0;
      if (start && st == S_IDLE) begin
        base_r   <= base;
        stride_r <= stride_w;
        gam_r    <= gam_base;
        m <= 0; j <= 0; ss <= 0; ksh <= 0;
        st <= S_P1A;
      end else begin
        case (st)
          S_P1A: begin
            araddr <= base_r + m * stride_r + {8'b0, j};
            st     <= S_P1B;
          end
          S_P1B: st <= S_P1C;
          S_P1C: begin
            // 级 1：8 个平方寄存
            for (int i = 0; i < 8; i++)
              sq_p[i] <= $signed(ardata[i*8 +: 8]) * $signed(ardata[i*8 +: 8]);
            st <= S_P1D;
          end
          S_P1D: begin
            // 级 2：平衡树 + 累加 + bitlen → ksh（指数取半：k = (bitlen-7)>>1）
            automatic int nbl = f_bitlen(ss + sq_sum);
            ss <= ss + sq_sum;
            if (j == stride_r - 1) begin
              ksh <= (nbl > 7) ? ((nbl[4:0] - 5'd7) >> 1) : 5'd0;
              j   <= 0;
              st  <= S_P2A;
            end else begin
              j  <= j + 1'b1;
              st <= S_P1A;
            end
          end
          S_P2A: begin
            araddr <= base_r + m * stride_r + {8'b0, j};
            gaddr  <= gam_r + {8'b0, j};
            st     <= S_P2B;
          end
          S_P2B: st <= S_P2C;
          S_P2C: begin
            wraddr <= base_r + m * stride_r + {8'b0, j};
            wrdata <= norm8;
            wrsel  <= 8'hFF;
            wr_en  <= 1'b1;
            if (j == stride_r - 1) begin
              j <= 0;
              if (m == nt - 1) begin
                st   <= S_DONE;
                done <= 1'b1;
              end else begin
                m  <= m + 1'b1;
                ss <= 0;
                st <= S_P1A;
              end
            end else begin
              j  <= j + 1'b1;
              st <= S_P2A;
            end
          end
          S_DONE: st <= S_IDLE;
          default: st <= S_IDLE;
        endcase
      end
    end
  end
endmodule
