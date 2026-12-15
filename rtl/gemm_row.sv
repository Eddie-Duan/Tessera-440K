`timescale 1ns/1ps
// 行缓冲 GEMM：权重行载入一次，对 T 个 token 复用（prefill 摊销的来源）
//   y[m][n] = sat8(rs( acc * MUL[n], 7 + SH[n] ))        ← per-channel 重量化
//   （MUL/SH 缺失时等价于旧的 sat8(rs(acc, SH_global))：MUL=128 不可表示，所以统一
//     走 per-channel 表，表的每一行由标定给出）
//
// int4 权重版本（激活仍 int8、累加 int32）：
//   * wmem 一个字（64 位）= 16 个 int4 权重，低半字节在前：
//     第 i 个权重 w[16p+i] 在 bits[4*i +: 4]，按 4 位有符号 [-8,7] 符号扩展；
//   * 行缓冲 wrow 存 K/16 个字（kw16）；激活 8 个 int8/字，故每 token 有
//     K/8 个激活字（kw8 = 2*kw16）；
//   * 点积单元每拍仍做 8 次 MAC：第 j 个激活字配第 j>>1 个权重字，
//     用 j 的 bit0 选低 8 个 / 高 8 个半字（低半字 = bits[31:0]）。
//
// per-channel 表：本模块内两张 8 位 ROM（行数 TROWS），第 n 行就是矩阵第 n 行的
// (MUL, SH)；trow 是本矩阵第 0 行在表里的行基址（sched 按矩阵/分块给）。
//
// 时序说明：wmem/amem 都是"同步读、1 拍延迟"的 BRAM 模型，所以每次访问用三拍：
//   S_x   发出地址
//   S_x2  等一拍（数据在拍末出现）
//   S_x3  采样数据（此时 rdata 有效）
`include "tess_pkg.svh"
module gemm_row #(
  parameter int KMAXW = 64,           // 行缓冲字数上限（每字 16 个 int4 权重）
  parameter int TROWS = 1408 + 4*FFN, // per-channel 表行数（MUL/SH 各 TROWS 字节；FFN=320 → 2,688，FFN=448 → 3,200）
  parameter int NOTAB = 0             // 1 = 不读 mem/hex/*.mem（单元 tb 自己灌表）
)(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         start,
  // 作业描述
  input  logic [6:0]   nt,            // token 数 1..128
  input  logic [8:0]   nrows,         // 输出行数 N
  input  logic [9:0]   klen,          // K，必须为 16 的倍数
  input  logic [15:0]  wbase,         // wmem 字地址（每字 16 权重，第 0 行起点）
  input  logic [11:0]  trow,          // per-channel 表行基址（本矩阵第 0 行）
  input  logic [13:0]  abase,         // amem 字地址（token0 第 0 字节所在字）
  input  logic [13:0]  ybase,         // amem 字地址（token0 输出第 0 字节）
  input  logic [5:0]   ystride,       // 每 token 输出行占字数（N/8）
  input  logic [4:0]   sh,            // 全局右移位数（表缺失时的兜底，本版不用）
  output logic         busy,
  output logic         done,
  // wmem（同步读）
  output logic [15:0]  waddr,
  input  logic [63:0]  wdata,
  // amem（同步读 + 字节写）
  output logic [13:0]  araddr,
  input  logic [63:0]  ardata,
  output logic [13:0]  wraddr,
  output logic [7:0]   wrbyte,
  output logic [7:0]   wrsel,
  output logic         wr_en
);
  localparam logic [3:0] S_IDLE = 4'd0,
                         S_LD   = 4'd1, S_LD2  = 4'd2, S_LD3  = 4'd3,
                         S_RUN  = 4'd4, S_RUN2 = 4'd5, S_RUN3 = 4'd6,
                         S_RUN4 = 4'd9,          // 点积流水第 2 级（树 + 累加）
                         S_WR   = 4'd7, S_DONE = 4'd8;

  // ---- per-channel 表（MUL：Q7 尾数 64..127；SH：右移量 0..15）
  (* rom_style = "block" *) logic [7:0] mulrom [0:TROWS-1];
  (* rom_style = "block" *) logic [7:0] shrom  [0:TROWS-1];
  initial begin
    `ifndef NO_ROM
    if (!NOTAB) begin
      $readmemh("mem/hex/mul.mem", mulrom);
      $readmemh("mem/hex/sh.mem", shrom);
    end
    `endif
  end

  logic [3:0]  st;
  logic [6:0]  n, m;
  logic [9:0]  j;                     // 运行期：激活字第几号（0..kw8-1）；载入期：权重字
  logic [6:0]  kw8;                   // K/8  ：激活字数
  logic [5:0]  kw16;                  // K/16 ：权重字数（每字 16 个 int4）
  logic [63:0] wrow [0:KMAXW-1];
  logic signed [31:0] acc;
  logic [8:0]  nrows_r;
  logic [6:0]  nt_r;
  logic [13:0] abase_r, ybase_r;
  logic [5:0]  ystride_r;
  logic [15:0] wbase_r;
  logic [11:0] trow_r;
  logic [4:0]  sh_r;
  logic [7:0]  mul_r, shn_r;          // 当前输出行 n 的 per-channel 系数

  // 8 路点积拆成两级流水（原来 "ardata+8 乘 + 加法树 + acc" 全在一拍）：
  //   级 1（S_RUN3）：8 个 int8×int4 乘积寄存
  //   级 2（S_RUN4）：平衡加法树 + 累加进 acc
  // 整数语义不变（乘积 ≤ ±1024，和 ≤ ±8192，全部精确）
  logic signed [15:0] prd [0:7];
  logic signed [17:0] dt0 [0:3];
  logic signed [18:0] dt1 [0:1];
  logic signed [31:0] dot_s;
  always_comb begin
    for (int i = 0; i < 4; i++) dt0[i] = prd[2*i] + prd[2*i+1];
    dt1[0] = dt0[0] + dt0[1];
    dt1[1] = dt0[2] + dt0[3];
    dot_s  = dt1[0] + dt1[1];
  end

  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st     <= S_IDLE;
      done   <= 1'b0;
      wr_en  <= 1'b0;
      n      <= '0;  m <= '0;  j <= '0;
      acc    <= '0;
      waddr  <= '0;
      araddr <= '0;
      wraddr <= '0;
      wrbyte <= '0;
      wrsel  <= '0;
      kw8    <= '0;
      kw16   <= '0;
      trow_r <= '0;
      mul_r  <= 8'd127;               // 缺省 127/128 ≈ 1（表未覆盖时也不会崩）
      shn_r  <= 8'd0;
    end else begin
      done  <= 1'b0;
      wr_en <= 1'b0;

      if (start && (st == S_IDLE)) begin
        nt_r      <= nt;
        nrows_r   <= nrows;
        kw8       <= klen[9:3];         // 激活字 = K/8
        kw16      <= klen[9:4];         // 权重字 = K/16
        wbase_r   <= wbase;
        trow_r    <= trow;
        abase_r   <= abase;
        ybase_r   <= ybase;
        ystride_r <= ystride;
        sh_r      <= sh;
        n         <= '0;
        m         <= '0;
        j         <= '0;
        acc       <= '0;
        st        <= S_LD;
      end else begin
        case (st)
          // ---- 载入一行权重：kw16 个字（每字 16 个 int4）
          S_LD: begin
            waddr <= wbase_r + n * kw16 + {4'b0, j[5:0]};
            // 行首锁存本行的 per-channel 系数（同步读 ROM，正好用上 S_LD 的拍）
            if (j == '0) begin
              mul_r <= mulrom[trow_r + n];
              shn_r <= shrom[trow_r + n];
            end
            st    <= S_LD2;
          end
          S_LD2: st <= S_LD3;
          S_LD3: begin
            wrow[j[5:0]] <= wdata;
            if (j == {4'b0, kw16} - 1'b1) begin
              j  <= '0;
              m  <= '0;
              acc<= '0;
              st <= S_RUN;
            end else begin
              j  <= j + 1'b1;
              st <= S_LD;
            end
          end
          // ---- 逐激活字累加：kw8 拍，每拍 8 次 MAC（4 拍/字：发地址 → 等 → 乘积寄存 → 树+累加）
          S_RUN: begin
            araddr <= abase_r + m * kw8 + {4'b0, j[5:0]};
            st     <= S_RUN2;
          end
          S_RUN2: st <= S_RUN3;
          S_RUN3: begin
            // 级 1：8 个乘积寄存（权重取 j 选中的半字）
            for (int i = 0; i < 8; i++)
              prd[i] <= $signed(ardata[i*8 +: 8]) * f_nib4(wrow[j[6:1]], 1'(j[0]), i);
            st <= S_RUN4;
          end
          S_RUN4: begin
            // 级 2：加法树 + 累加进 acc
            acc <= acc + dot_s;
            if (j == {3'b0, kw8} - 1'b1) begin
              j  <= '0;
              st <= S_WR;
            end else begin
              j  <= j + 1'b1;
              st <= S_RUN;
            end
          end
          S_WR: begin
            wraddr <= ybase_r + m * ystride_r + (n >> 3);
            // per-channel 重量化：y_q = sat8(rs(acc * MUL[n], 7 + SH[n]))
            wrbyte <= f_sat8(f_rsh(acc * $signed({1'b0, mul_r}), 7 + int'(shn_r)));
            wrsel  <= 8'd1 << n[2:0];
            wr_en  <= 1'b1;
            if (m == nt_r - 1) begin
              m <= '0;
              if (n == nrows_r - 1) begin
                st   <= S_DONE;
                done <= 1'b1;
              end else begin
                n  <= n + 1'b1;
                st <= S_LD;
              end
            end else begin
              m  <= m + 1'b1;
              acc<= '0;
              st <= S_RUN;
            end
          end
          S_DONE: st <= S_IDLE;
          default: st <= S_IDLE;
        endcase
      end
    end
  end
endmodule
