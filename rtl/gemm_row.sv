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
//
// run（v22 流水化）：每激活字 1 拍吞吐（S_RUN 内 t 计数：发地址 → +2 拍乘 → +3 拍树+累加），
// 每组 8 MAC 走同一棵加法树，整数语义不变（int8×int8 乘积 ±16129，和 ±129032，int32 精确）；
//
// v23（E6 双缓冲 / 权重预取）：
//   * 行缓冲改成两块交替（wrow[{row[0], entry}]，共 2*KMAXW 个条目；条目号 ≤ 63 → 索引 7 位：
//     {row[0] 在 bit6, entry 在低 6 位}），**载入器与 runner 并行**：
//     载入器从 start 起连续每拍发 1 个 32-bit 字地址、往"下一行"的缓冲写，独立于 runner；
//     runner 在 S_RUN 的 t==0 处等 n < rdy_cnt（缓冲就绪）再开始该行；
//   * 行 r 就绪时刻 = c0 + (r+1)*rw32 + 1（c0 = start 被采样拍）；每行载入 rw32 = 2*kw8 拍；
//   * 行耗时：首行 = 2E 载入 + nt*(E+4) 运行；之后 = max(2E, nt*(E+4))（载入与运行重叠）；
//   * 总拍数（tb 口径：start 拍 → done 拉高拍）：
//       一般式  : 2*E + (nr-1)*max(2E, nt*(E+4)) + nt*(E+4)
//       nt == 1 : (2*nr + 1)*E + 4          （行间隔 2E = 载入主导；E>4 时）
//       nt >= 2 : 2*E + nr*nt*(E + 4)       （行间隔 nt*(E+4) = 运行主导，载入被隐藏）
//     其中 E = klen/8；旧版（v22）= nr*(2E + nt*(E+4))。
//   * 反压（ld_stall）：行 r 的缓冲 = 行 r-2 的同一块，必须等行 r-2 跑完（done_rows >= r-1）
//     才允许开始载入行 r；否则会在 nt 很大时把仍在使用的行缓冲覆盖掉。只有当行间隔被载入
//     主导（nt==1 且 2E > nt*(E+4)）时才会真的触发，而那时行间隔本来就是 2E，公式不变。
//   * per-channel 系数 MUL/SH 也按行奇偶存两份（mul_b/shn_b[0:1]），载入器在每行第 0 字时锁存；
//     双缓冲下标统一用行号最低位 row[0]（行按顺序处理，奇偶交替）。
//
// 时序说明：wmem 同步读 1 拍延迟；waddr 为组合输出（由载入器计数器直接给出），
// 所以"拍 c 发地址、拍 c+1 数据到"——每拍恰好发 1 个字，整段权重按序连续流过；
// 首字在 start 拍（S_IDLE）预取；amem 读仍是旧的三拍节奏（S_x → S_x2 → S_x3）。
//
// per-channel 表：本模块内两张 8 位 ROM（行数 TROWS），第 n 行就是矩阵第 n 行的
// (MUL, SH)；trow 是本矩阵第 0 行在表里的行基址（sched 按矩阵/分块给）。
`include "tess_pkg.svh"
module gemm_row #(
  parameter int KMAXW = 64,           // 单行缓冲条目数上限（每条目 8 个 int8 权重；双缓冲 = 2*KMAXW）
  parameter int TROWS = 1408 + 4*FFN, // per-channel 表行数（MUL/SH 各 TROWS 字节；FFN=320 → 2,688）
  parameter int NOTAB = 0             // 1 = 不读 mem/hex/*.mem（单元 tb 自己灌表）
)(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         start,
  // 作业描述
  input  logic [6:0]   nt,            // token 数 1..128
  input  logic [8:0]   nrows,         // 输出行数 N（≤128：行计数 n 是 7 位）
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
  logic [6:0]  n, m;                  // runner：行号 / token 号
  logic [7:0]  t;                     // runner：流水周期计数 0..kw8+2（见 S_RUN）
  logic [6:0]  kw8;                   // K/8：激活字数 = 行缓冲条目数
  logic [7:0]  rw32;                  // K/4：每行 32-bit 字数 = 2*kw8
  logic [63:0] wrow [0:2*KMAXW-1];    // 双缓冲：{row[0], entry}（每条目 8 个 int8）
  logic signed [31:0] acc;
  logic [8:0]  nrows_r;
  logic [6:0]  nt_r;
  logic [13:0] abase_r, ybase_r;
  logic [5:0]  ystride_r;
  logic [16:0] wbase_r;
  logic [11:0] trow_r;
  logic [4:0]  sh_r;
  logic [7:0]  mul_b [0:1];           // 行奇偶两份 per-channel 系数（载入器锁存、runner 读）
  logic [7:0]  shn_b [0:1];

  // ---- 行载入器（与 runner 并行；双缓冲）
  logic        ld_arm;                // 载入进行中
  logic [6:0]  ld_r;                  // 当前载入行
  logic [7:0]  ld_j;                  // 行内 32-bit 字序号 0..rw32-1
  logic [16:0] ld_base;               // 当前行起始字偏移 = ld_r * rw32
  logic [9:0]  rdy_cnt;               // 已载入完成的行数（runner 用 n < rdy_cnt 判就绪）
  logic [8:0]  done_rows;             // runner 已完成的行数（载入器反压：行 r 需缓冲 r[0] 空闲）
  // 反压：行 r 的行缓冲 = 行 r-2 用过的同一块 → 必须等行 r-2 跑完（done_rows >= r-1）才可开始载入行 r。
  //   仅当 E 很小（载入 2E 拍 > 运行 nt*(E+4) 拍、或 tb 的 E=2）时才触发；真实 K=128/320 时
  //   nt>=2 下 2E 远小于 nt*(E+4)，反压只在 nt==1 时偶尔出现（且不改变总拍数公式）。
  logic        ld_stall;
  assign ld_stall = ld_arm && (ld_j == 8'd0) && ({2'b0, ld_r} > (done_rows + 9'd1));

  // 8 路点积拆成两级流水：
  //   级 1：8 个 int8×int8 乘积寄存
  //   级 2：平衡加法树 + 累加进 acc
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
  // 首字在 start 拍预取；之后载入器每拍发下一字的绝对地址（跨行连续：行内 +1，行末自动到下一行第 0 字）。
  always_comb begin
    waddr = 17'd0;
    if (st == S_IDLE) begin
      if (start) waddr = wbase;                          // 预取第 0 行第 0 字
    end else if (ld_arm) begin
      if (ld_stall)
        waddr = wbase_r + ld_base + {9'd0, ld_j};         // 反压：重取当前字（wdata 保持=当前字）
      else if ((ld_j + 8'd1 < rw32) || ({2'b0, ld_r} + 9'd1 < nrows_r))
        waddr = wbase_r + ld_base + {9'd0, ld_j} + 17'd1; // 发下一字（含跨行）
      else
        waddr = wbase_r + ld_base + {9'd0, ld_j};         // 末字（保持，下拍忽略）
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st     <= S_IDLE;
      done   <= 1'b0;
      wr_en  <= 1'b0;
      n      <= '0;  m <= '0;  t <= '0;
      acc    <= '0;
      araddr <= '0;
      wraddr <= '0;
      wrbyte <= '0;
      wrsel  <= '0;
      kw8    <= '0;
      rw32   <= '0;
      trow_r <= '0;
      mul_b[0] <= 8'd127; mul_b[1] <= 8'd127;   // 缺省 127/128 ≈ 1（表未覆盖时也不会崩）
      shn_b[0] <= 8'd0;   shn_b[1] <= 8'd0;
      sh_r   <= '0;
      ld_arm <= 1'b0;
      ld_r   <= '0;
      ld_j   <= '0;
      ld_base<= '0;
      rdy_cnt<= '0;
      done_rows <= '0;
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
        t         <= '0;
        acc       <= '0;
        st        <= S_RUN;             // runner 在 t==0 等第 0 行缓冲就绪（见 S_RUN）
        ld_arm    <= 1'b1;              // 载入器从本拍起连续载入所有行
        ld_r      <= '0;
        ld_j      <= '0;
        ld_base   <= '0;
        rdy_cnt   <= '0;
        done_rows <= '0;
      end else begin
        case (st)
          // ---- 逐激活字累加：流水化（吞吐 1 个 8-MAC 组/拍；总 kw8+3 拍）----
          //   周期 t：t=0..kw8-1 发 araddr(t)（同步读 1 拍 + 寄存 1 拍 → 数据在 t+2 到）
          //           t=2..kw8+1 乘（prd ← ardata(t-2) × wrow[n[0], t-2]）
          //           t=3..kw8+2 树+累加（acc ← acc + dot_s(prd)）
          //   行首（t==0）若本行缓冲尚未就绪则原地等待（不推进 t、不发地址）。
          //   整数语义与串行版逐值相同（每个 8-MAC 组各自做同一棵加法树）
          S_RUN: begin
            if ((t == 8'd0) && ({3'b0, n} >= rdy_cnt)) begin
              // 等行缓冲（首行 2E 拍；nt==1 时后续行也要等载入）
            end else begin
              if (t < kw8)
                araddr <= abase_r + m * kw8 + {7'd0, t[6:0]};
              if ((t >= 8'd2) && ((t - 8'd2) < kw8)) begin
                for (int i = 0; i < 8; i++)
                  prd[i] <= $signed(ardata[i*8 +: 8]) *
                            f_byte(wrow[{n[0], t[5:0] - 6'd2}], i);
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
          end
          S_WR: begin
            wraddr <= ybase_r + m * ystride_r + (n >> 3);
            // per-channel 重量化：y_q = sat8(rs(acc * MUL[n], 7 + SH[n]))
            wrbyte <= f_sat8(f_rsh(acc * $signed({1'b0, mul_b[n[0]]}), 7 + int'(shn_b[n[0]])));
            wrsel  <= 8'd1 << n[2:0];
            wr_en  <= 1'b1;
            if (m == nt_r - 1) begin
              m <= '0;
              t <= '0;                         // 行切换：流水计数与累加器都要清零
              acc <= '0;
              done_rows <= done_rows + 9'd1;   // 行完成 → 该行缓冲归还给载入器（反压解除）
              if (n == nrows_r - 1) begin
                st   <= S_DONE;
                done <= 1'b1;
              end else begin
                n  <= n + 1'b1;
                st <= S_RUN;            // 下一行：缓冲若未就绪则在 S_RUN t==0 等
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

        // ---- 行载入器（独立于 runner）：本拍消费上一拍发的字，同时发下一字地址 ----
        if (ld_arm && !ld_stall) begin
          // 双缓冲下标 = 行奇偶（bit6）+ 条目号（6 位，0..39）→ {row[0], entry} 共 7 位
          if (ld_j[0] == 1'b0) wrow[{ld_r[0], ld_j[6:1]}][31:0]  <= wdata;  // lo 先到
          else                 wrow[{ld_r[0], ld_j[6:1]}][63:32] <= wdata;  // hi 后到
          // 行首锁存本行的 per-channel 系数（同步读 ROM）
          if (ld_j == 8'd0) begin
            mul_b[ld_r[0]] <= mulrom[trow_r + {5'd0, ld_r}];
            shn_b[ld_r[0]] <= shrom[trow_r + {5'd0, ld_r}];
          end
          if (ld_j == rw32 - 8'd1) begin
            ld_j    <= 8'd0;
            ld_base <= ld_base + {9'd0, rw32};
            rdy_cnt <= rdy_cnt + 10'd1;
            if ({2'b0, ld_r} + 9'd1 < nrows_r)
              ld_r <= ld_r + 7'd1;
            else
              ld_arm <= 1'b0;           // 最后一行载完
          end else begin
            ld_j <= ld_j + 8'd1;
          end
        end
      end
    end
  end
endmodule
