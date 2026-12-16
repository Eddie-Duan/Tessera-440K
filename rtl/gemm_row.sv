`timescale 1ns/1ps
// 行缓冲 GEMM（int8 权重版本，见 docs/66_int8.md §2/§3）
//   y[m][n] = sat8(rs( acc * MUL[n], 7 + SH[n] ))        ← per-channel 重量化
//   （MUL/SH 缺失时等价于旧的 sat8(rs(acc, SH_global))：MUL=128 不可表示，所以统一
//     走 per-channel 表，表的每一行由标定给出）
//
// int8 权重（激活仍 int8、累加 int32）：
//   * wmem 一个字 32 位 = 4 个 int8 权重，低字节在前：
//     第 i 个权重 w[4p+i] 在 bits[8*i +: 8]；
//   * 每 2 个 32-bit 字拼成 1 个 64-bit 行缓冲条目 {hi, lo}：lo 先读、hi 后到；
//     条目 e 装权重 w[8e..8e+7]，lane i 的权重 = f_byte(wrow[e], i)；
//   * 行缓冲 wrow 存 K/8 个 64-bit 条目（kw8）；激活 8 个 int8/字，每 token 有
//     K/8 个激活字（kw8 个）——每拍 8 次 MAC 配 1 个条目，一一对应；
//   * 每行载入 rw32 = K/4 个字 = 2*kw8 拍（每拍发 1 个 32-bit 地址，lo/hi 交替写入）；
//     满行后进入 run。
//
// 时序说明：wmem 同步读 1 拍延迟；waddr 为组合输出（由状态/计数器直接给出），
// 所以"拍 c 发地址、拍 c+1 数据到"——每拍恰好发 1 个字，行载入正好 2*kw8 拍：
//   * 首行第 0 字在 start 拍（S_IDLE）预取；
//   * 后续行第 0 字在上一行最后一个 token 的 S_WR 拍预取；
//   * S_LD 每一拍：wdata = 当前拍 j 的字（j 偶 → lo，奇 → hi），同时发第 j+1 字地址。
// amem 读仍是旧的三拍节奏（S_x → S_x2 → S_x3）。
//
// run（v22 流水化）：每激活字 1 拍吞吐（S_RUN 内 t 计数：发地址 → +2 拍乘 → +3 拍树+累加），
// 每组 8 MAC 走同一棵加法树，整数语义不变（int8×int8 乘积 ±16129，和 ±129032，int32 精确）；
// 每行耗时 = 载入 2*kw8 + (kw8+3) + 写回 1 拍（旧版 = 2*kw8 + 4*kw8 + 1）。
//
// per-channel 表：本模块内两张 8 位 ROM（行数 TROWS），第 n 行就是矩阵第 n 行的
// (MUL, SH)；trow 是本矩阵第 0 行在表里的行基址（sched 按矩阵/分块给）。
`include "tess_pkg.svh"
module gemm_row #(
  parameter int KMAXW = 64,           // 行缓冲条目数上限（每条目 8 个 int8 权重）
  parameter int TROWS = 1408 + 4*FFN, // per-channel 表行数（MUL/SH 各 TROWS 字节；FFN=320 → 2,688）
  parameter int NOTAB = 0             // 1 = 不读 mem/hex/*.mem（单元 tb 自己灌表）
)(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         start,
  // 作业描述
  input  logic [6:0]   nt,            // token 数 1..128
  input  logic [8:0]   nrows,         // 输出行数 N
  input  logic [9:0]   klen,          // K（字节/权重数），必须为 8 的倍数（128/320）
  input  logic [16:0]  wbase,         // wmem 32-bit 字地址（第 0 行起点；每字 4 权重）
  input  logic [11:0]  trow,          // per-channel 表行基址（本矩阵第 0 行）
  input  logic [13:0]  abase,         // amem 字地址（token0 第 0 字节所在字）
  input  logic [13:0]  ybase,         // amem 字地址（token0 输出第 0 字节）
  input  logic [5:0]   ystride,       // 每 token 输出行占字数（N/8）
  input  logic [4:0]   sh,            // 全局右移位数（表缺失时的兜底，本版不用）
  output logic         busy,
  output logic         done,
  // wmem（同步读，32 位字）
  output logic [16:0]  waddr,
  input  logic [31:0]  wdata,
  // amem（同步读 + 字节写）
  output logic [13:0]  araddr,
  input  logic [63:0]  ardata,
  output logic [13:0]  wraddr,
  output logic [7:0]   wrbyte,
  output logic [7:0]   wrsel,
  output logic         wr_en
);
  localparam logic [3:0] S_IDLE = 4'd0,
                         S_LD   = 4'd1,
                         S_RUN  = 4'd4,          // 流水化点积：每拍发 1 个激活字地址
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
  logic [7:0]  j;                     // 载入期：32-bit 字序号 0..rw32-1
  logic [7:0]  t;                     // 运行期：流水周期计数 0..kw8+2（见 S_RUN）
  logic [6:0]  kw8;                   // K/8：激活字数 = 行缓冲条目数
  logic [7:0]  rw32;                  // K/4：每行 32-bit 字数 = 2*kw8
  logic [63:0] wrow [0:KMAXW-1];
  logic signed [31:0] acc;
  logic [8:0]  nrows_r;
  logic [6:0]  nt_r;
  logic [13:0] abase_r, ybase_r;
  logic [5:0]  ystride_r;
  logic [16:0] wbase_r;
  logic [11:0] trow_r;
  logic [4:0]  sh_r;
  logic [7:0]  mul_r, shn_r;          // 当前输出行 n 的 per-channel 系数

  // 8 路点积拆成两级流水：
  //   级 1（S_RUN3）：8 个 int8×int8 乘积寄存
  //   级 2（S_RUN4）：平衡加法树 + 累加进 acc
  // 整数语义不变（乘积 ≤ ±16129，和 ≤ ±129032，全部精确）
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

  // ---- wmem 组合地址（1 拍同步读：本拍发地址，下拍 wdata 有效）----
  // 首行第 0 字在 start 拍预取；后续行第 0 字在上一行最后一个 token 的 S_WR 拍预取，
  // 因此每行载入恰好 rw32 = 2*kw8 拍（S_LD 每拍 data=第 j 字、同时发第 j+1 字地址）。
  always_comb begin
    waddr = 17'd0;
    if (st == S_IDLE) begin
      if (start) waddr = wbase;                          // 预取第 0 行第 0 字
    end else if (st == S_LD) begin
      if (({1'b0, j} + 9'd1) < {1'b0, rw32})
        waddr = wbase_r + n * rw32 + {9'd0, j} + 17'd1;  // 发下一字
      else
        waddr = wbase_r + n * rw32 + {9'd0, j};          // 末字（保持，下拍忽略）
    end else if (st == S_WR) begin
      if ((m == nt_r - 1'b1) && (n != nrows_r - 1'b1))
        waddr = wbase_r + (n + 1'b1) * rw32;             // 预取下一行第 0 字
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st     <= S_IDLE;
      done   <= 1'b0;
      wr_en  <= 1'b0;
      n      <= '0;  m <= '0;  j <= '0;  t <= '0;
      acc    <= '0;
      araddr <= '0;
      wraddr <= '0;
      wrbyte <= '0;
      wrsel  <= '0;
      kw8    <= '0;
      rw32   <= '0;
      trow_r <= '0;
      mul_r  <= 8'd127;               // 缺省 127/128 ≈ 1（表未覆盖时也不会崩）
      shn_r  <= 8'd0;
    end else begin
      done  <= 1'b0;
      wr_en <= 1'b0;

      if (start && (st == S_IDLE)) begin
        nt_r      <= nt;
        nrows_r   <= nrows;
        kw8       <= klen[9:3];         // 激活字/条目数 = K/8
        rw32      <= {klen[9:3], 1'b0}; // 32-bit 字数/行 = K/4 = 2*kw8
        wbase_r   <= wbase;
        trow_r    <= trow;
        abase_r   <= abase;
        ybase_r   <= ybase;
        ystride_r <= ystride;
        sh_r      <= sh;
        n         <= '0;
        m         <= '0;
        j         <= '0;
        t         <= '0;
        acc       <= '0;
        st        <= S_LD;
      end else begin
        case (st)
          // ---- 载入一行权重：rw32 拍，每拍 1 个 32-bit 字（j 偶=lo，j 奇=hi）
          S_LD: begin
            // wdata = 本拍 j 对应的字（上一拍发出地址）
            if (j[0] == 1'b0) wrow[j[7:1]][31:0]  <= wdata;   // lo 先到
            else              wrow[j[7:1]][63:32] <= wdata;   // hi 后到
            // 行首锁存本行的 per-channel 系数（同步读 ROM，正好用上 S_LD 的拍）
            if (j == '0) begin
              mul_r <= mulrom[trow_r + n];
              shn_r <= shrom[trow_r + n];
            end
            if (j == rw32 - 1'b1) begin
              j   <= '0;
              m   <= '0;
              t   <= '0;
              acc <= '0;
              st  <= S_RUN;
            end else begin
              j <= j + 1'b1;
            end
          end
          // ---- 逐激活字累加：流水化（吞吐 1 个 8-MAC 组/拍；总 kw8+3 拍）
          //   周期 t：t=0..kw8-1 发 araddr(t)（同步读 1 拍 + 寄存 1 拍 → 数据在 t+2 到）
          //           t=2..kw8+1 乘（prd ← ardata(t-2) × wrow[t-2]）
          //           t=3..kw8+2 树+累加（acc ← acc + dot_s(prd)）
          //   整数语义与串行版逐值相同（每个 8-MAC 组各自做同一棵加法树）
          S_RUN: begin
            if (t < kw8)
              araddr <= abase_r + m * kw8 + {7'd0, t[6:0]};
            if ((t >= 8'd2) && ((t - 8'd2) < kw8)) begin
              for (int i = 0; i < 8; i++)
                prd[i] <= $signed(ardata[i*8 +: 8]) * f_byte(wrow[t[5:0] - 6'd2], i);
            end
            if ((t >= 8'd3) && ((t - 8'd3) < kw8))
              acc <= acc + dot_s;
            if (t == (kw8 + 8'd2)) begin
              t  <= 8'd0;
              st <= S_WR;
            end else begin
              t <= t + 8'd1;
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
              t  <= '0;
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
