`timescale 1ns/1ps
// 精确 RMSNorm（v27，docs/90 §21）：两遍法
//   pass1: ss = Σ x²
//   T    : T ≈ 2^17·√128/√ss（f_rms_T，norm_exact.t_of_ss 逐位一致；ss=0→0）
//   pass2: y = sat8( (x*γ*T + 2^16) >>> 17 )，整字写回（8 字节）
// 与 tools/tessera/ref_int.py 的 _norm()、norm_exact.norm_exact_int() 用同一整数配方。
//
// 旧版 norm_pow2（v≤26）用 2^k 近似 rms（k=(bitlen(ss)-7)>>1，误差最大 ×√2）；
// v27 起 T 乘后移位，等价于 x·γ/rms（误差 ~0.1%）。每 token 5 次 norm 调用，
// 每次 pass1 4 拍/字 + S_T 1 拍 + pass2 4 拍/字。
`include "tess_pkg.svh"
module norm_rms (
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
                         S_P1D=4'd4, S_T=4'd5,
                         S_P2A=4'd6, S_P2B=4'd7, S_P2C=4'd8, S_P2D=4'd9,
                         S_DONE=4'd10;

  logic [3:0]  st;
  logic [7:0]  m, j;
  logic [31:0] ss;
  logic [21:0] T;                  // ≈ 2^17·√128/√ss（≤ 1,483,000）
  logic [13:0] base_r;
  logic [5:0]  stride_r;
  logic [15:0] gam_r;

  // pass1 平方和拆成两级流水（同 v26）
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

  // pass2：先寄存 p = x*γ（8 lane），再乘 T 并移位饱和
  logic signed [15:0] px [0:7];
  // y = sat8( (p*T + 2^16) >>> 17 )，T 拆 lo(16b)+hi(5b) 避免 64-bit 乘法
  function automatic logic [63:0] f_norm8p(input logic signed [15:0] pv [0:7],
                                           input logic [21:0] tt);
    logic [63:0] o;
    logic signed [16:0] tl;
    logic signed [5:0]  th;
    logic signed [32:0] plo;
    logic signed [21:0] phi;
    logic signed [37:0] prod;
    int q;
    tl = {1'b0, tt[15:0]};              // 0..65535（17-bit signed）
    th = {1'b0, tt[20:16]};             // 0..31（6-bit signed）
    for (int i = 0; i < 8; i++) begin
      plo  = pv[i] * tl;                // 16×17 → 33-bit signed
      phi  = pv[i] * th;                // 16×6  → 22-bit signed
      prod = 38'(plo) + (38'(phi) <<< 16);
      q    = int'((prod + 38'sd65536) >>> 17);
      o[i*8 +: 8] = f_sat8(q);
    end
    return o;
  endfunction

  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 0; wr_en <= 0;
      m <= 0; j <= 0; ss <= 0; T <= 0;
      araddr <= 0; wraddr <= 0; wrdata <= 0; wrsel <= 0; gaddr <= 0;
    end else begin
      done  <= 1'b0;
      wr_en <= 1'b0;
      if (start && st == S_IDLE) begin
        base_r   <= base;
        stride_r <= stride_w;
        gam_r    <= gam_base;
        m <= 0; j <= 0; ss <= 0; T <= 0;
        st <= S_P1A;
      end else begin
        case (st)
          S_P1A: begin
            araddr <= base_r + m * stride_r + {8'b0, j};
            st     <= S_P1B;
          end
          S_P1B: st <= S_P1C;
          S_P1C: begin
            for (int i = 0; i < 8; i++)
              sq_p[i] <= $signed(ardata[i*8 +: 8]) * $signed(ardata[i*8 +: 8]);
            st <= S_P1D;
          end
          S_P1D: begin
            ss <= ss + sq_sum;
            if (j == stride_r - 1) begin
              j  <= 0;
              st <= S_T;
            end else begin
              j  <= j + 1'b1;
              st <= S_P1A;
            end
          end
          S_T: begin
            // ss 已达本 token 全量；求 T = f_rms_T(ss)
            T <= f_rms_T({1'b0, ss[20:0]});
            j <= 0;
            st <= S_P2A;
          end
          S_P2A: begin
            araddr <= base_r + m * stride_r + {8'b0, j};
            gaddr  <= gam_r + {8'b0, j};
            st     <= S_P2B;
          end
          S_P2B: st <= S_P2C;
          S_P2C: begin
            // 寄存 p = x*γ（P2A 给出地址，P2C 时 ardata/gdata 稳定；P2D 用 px 乘 T）
            for (int i = 0; i < 8; i++)
              px[i] <= $signed(ardata[i*8 +: 8]) * $signed(gdata[i*8 +: 8]);
            st <= S_P2D;
          end
          S_P2D: begin
            wraddr <= base_r + m * stride_r + {8'b0, j};
            wrdata <= f_norm8p(px, T);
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
