`timescale 1ns/1ps
// 行缓冲 GEMM（int8 权重版本，见 docs/66_int8.md §2/§3）
//   y[m][n] = sat8(rs( acc * MUL[n], 7 + SH[n] ))        ← per-channel 重量化
//
// int8 权重（激活仍 int8、累加 int32）：
//   * wmem 一个字 32 位 = 4 个 int8 权重，低字节在前：
//     第 i 个权重 w[4p+i] 在 bits[8*i +: 8]；
//   * 每 2 个 32-bit 字拼成 1 个 64-bit 行缓冲条目 {hi, lo}：lo 先读、hi 后到；
//     条目 e 装权重 w[8e..8e+7]，lane i 的权重 = f_byte(条目, i)；
//   * 行缓冲存 K/8 个 64-bit 条目（kw8）；激活 8 个 int8/字，每 token 有
//     K/8 个激活字——每拍 8 次 MAC 配 1 个条目，一一对应；
//   * 每行载入 rw32 = K/4 个字 = 2*kw8 拍（每拍发 1 个 32-bit 地址，lo/hi 交替写入）；
//
// v23（E6 双缓冲 / 权重预取）：载入器与 runner 并行、行缓冲两块交替（行奇偶）；拍数
//     2*E + (nr-1)*max(2E, nt*(E+4)) + nt*(E+4)，E=klen/8。
//
// v24（E5 行并行：每拍 4 行）：
//   * 一次处理 4 行（quad：n, n+1, n+2, n+3，n 为 4 的倍数）。4 行共享**同一拍激活读**
//     （amem 每拍只读 1 个 64-bit 字 = 8 个 int8），各自维护 8 路乘积 + 加法树 + int32 累加器
//     → 吞吐 32 MAC/拍（原 8 MAC/拍）；权重装在 4 组行缓冲里：wbuf[k][{par, entry}]，
//     k = row[1:0]，par = row[2]（quad 奇偶）；共 4×128×64 bit = 32,768 bit 分布式 RAM；
//     （token 并行版需 4 倍 amem 读端口/复制，BRAM 超预算；行并行同样摊薄激活读带宽、零复制。）
//   * 载入器不变（每拍 1 个 32-bit 字，顺序载入 row 0..nrows-1，写 wbuf[row[1:0]][{row[2],entry}]），
//     quad q 就绪条件 = rdy_cnt >= 4q+4；反压：行 r 复用行 r-8 的缓冲 → 需 done_rows >= r-7。
//   * runner 每 token 每个 quad：S_RUN kw8+3 拍 + S_WR 1 拍 = E+4 拍（4 行同时完成）；
//     S_WR 一次写 4 个字节：wraddr = ybase + m*ystride + (n>>3)，wraddr 字内 lane 基址 = n[2:0]
//     （n 为 4 的倍数 → lane 0..3 或 4..7），wrdata 64 位 + wrsel 4 位掩码（尾 quad nrows%4≠0 时按 rm 屏蔽）。
//   * 拍数（tb 口径：start 拍 → done 拉高拍），nq = ceil(nrows/4)：
//       一般式  : 8*E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)
//       nt == 1 : 8*E*nq + (E+4)            （载入主导；≈ 原 2E*nr + E+4，decode 不变）
//       nt >= 2 : 8*E + nq*nt*(E+4)         （运行主导时载入被隐藏；prefill GEMM ≈ 4×）
//   * per-channel 系数 MUL/SH 按 row[2:0] 存 8 份（载入器每行第 0 字时锁存，runner 按 {n[2], j} 读）。
//
// 时序说明：wmem 同步读 1 拍延迟；waddr 为组合输出（由载入器计数器直接给出），
// "拍 c 发地址、拍 c+1 数据到"——每拍恰好发 1 个字，整段权重按序连续流过；
// 首字在 start 拍（S_IDLE）预取；amem 读仍是 1 拍（araddr 流水：t 发、t+2 到），
// 乘在 t>=2、树+累加在 t>=3，与原版逐值相同。
//
// per-channel 表：本模块内两张 8 位 ROM（行数 TROWS），第 n 行就是矩阵第 n 行的
// (MUL, SH)；trow 是本矩阵第 0 行在表里的行基址（sched 按矩阵/分块给）。
`include "tess_pkg.svh"
module gemm_row #(
  parameter int KMAXW = 64,           // 单行缓冲条目数上限（每条目 8 个 int8；每 slot 2*KMAXW 条目 = 双缓冲）
  parameter int TROWS = 1408 + 4*FFN, // per-channel 表行数（MUL/SH 各 TROWS 字节；FFN=320 → 2,688）
  parameter int NOTAB = 0             // 1 = 不读 mem/hex/*.mem（单元 tb 自己灌表）
)(
  input  logic         clk,
  input  logic         rst_n,
  input  logic         start,
  // 作业描述
  input  logic [6:0]   nt,            // token 数 1..128
  input  logic [8:0]   nrows,         // 输出行数 N（≤128）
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
  // amem（同步读 1 拍；64 位按字节写）
  output logic [13:0]  araddr,
  input  logic [63:0]  ardata,
  output logic [13:0]  wraddr,
  output logic [63:0]  wrdata,
  output logic [7:0]   wrsel,
  output logic         wr_en
);
  localparam logic [3:0] S_IDLE = 4'd0,
                         S_RUN  = 4'd4,          // 流水化点积：每拍发 1 个激活字地址（4 行共享）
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
  logic [6:0]  n, m;                  // runner：quad 基行号（4 的倍数）/ token 号
  logic [7:0]  t;                     // runner：流水周期计数 0..kw8+2（见 S_RUN）
  logic [6:0]  kw8;                   // K/8：激活字数 = 行缓冲条目数
  logic [7:0]  rw32;                  // K/4：每行 32-bit 字数 = 2*kw8
  // 4 个行缓冲 slot，各 2*KMAXW 条目（quad 奇偶 × 条目号）；每条目 8 个 int8 权重
  logic [63:0] wb0 [0:2*KMAXW-1];
  logic [63:0] wb1 [0:2*KMAXW-1];
  logic [63:0] wb2 [0:2*KMAXW-1];
  logic [63:0] wb3 [0:2*KMAXW-1];
  logic signed [31:0] acc0, acc1, acc2, acc3;
  logic [8:0]  nrows_r;
  logic [6:0]  nt_r;
  logic [13:0] abase_r, ybase_r;
  logic [5:0]  ystride_r;
  logic [16:0] wbase_r;
  logic [11:0] trow_r;
  logic [4:0]  sh_r;
  logic [7:0]  mul_b [0:7];           // per-channel 系数 ×8（行低 3 位；{quad奇偶, slot}）
  logic [7:0]  shn_b [0:7];

  // ---- 行载入器（与 runner 并行；每 slot 双缓冲）
  logic        ld_arm;                // 载入进行中
  logic [6:0]  ld_r;                  // 当前载入行
  logic [7:0]  ld_j;                  // 行内 32-bit 字序号 0..rw32-1
  logic [16:0] ld_base;               // 当前行起始字偏移 = ld_r * rw32
  logic [9:0]  rdy_cnt;               // 已载入完成的行数（runner 用 rdy_cnt >= n+4 判 quad 就绪）
  logic [8:0]  done_rows;             // runner 已完成的输出行数（载入器反压用）
  // 反压：行 r 的缓冲与行 r-8 共用（slot=r[1:0], par=r[2]）→ 必须等行 r-8 跑完才可开始载入行 r。
  //   ld_stall = ld_arm && (ld_r+1 > done_rows+8)  ⇔  done_rows < ld_r-7
  logic        ld_stall;
  wire  [8:0]  ld_rp1  = {2'b0, ld_r} + 9'd1;
  wire  [8:0]  done_p8 = done_rows + 9'd8;
  assign ld_stall = ld_arm && (ld_rp1 > done_p8);

  // 4 行共享的 8 路点积流水：级1 乘积寄存（4 行 × 8），级2 平衡加法树 + 累加（4 行）
  logic signed [15:0] prd0 [0:7], prd1 [0:7], prd2 [0:7], prd3 [0:7];
  logic signed [17:0] d0a [0:3], d1a [0:3], d2a [0:3], d3a [0:3];
  logic signed [18:0] d0b [0:1], d1b [0:1], d2b [0:1], d3b [0:1];
  logic signed [31:0] dot0, dot1, dot2, dot3;
  always_comb begin
    for (int i = 0; i < 4; i++) begin
      d0a[i] = prd0[2*i] + prd0[2*i+1];
      d1a[i] = prd1[2*i] + prd1[2*i+1];
      d2a[i] = prd2[2*i] + prd2[2*i+1];
      d3a[i] = prd3[2*i] + prd3[2*i+1];
    end
    for (int i = 0; i < 2; i++) begin
      d0b[i] = d0a[2*i] + d0a[2*i+1];
      d1b[i] = d1a[2*i] + d1a[2*i+1];
      d2b[i] = d2a[2*i] + d2a[2*i+1];
      d3b[i] = d3a[2*i] + d3a[2*i+1];
    end
    dot0 = d0b[0] + d0b[1];
    dot1 = d1b[0] + d1b[1];
    dot2 = d2b[0] + d2b[1];
    dot3 = d3b[0] + d3b[1];
  end

  assign busy = (st != S_IDLE) && (st != S_DONE);

  // 行缓冲读地址（runner 侧）：quad 奇偶 n[2] + 条目号 (t-2)[5:0]；4 个 slot 同址
  wire [6:0]  rb_idx = {n[2], (t[5:0] - 6'd2)};
  wire [63:0] rw0 = wb0[rb_idx];
  wire [63:0] rw1 = wb1[rb_idx];
  wire [63:0] rw2 = wb2[rb_idx];
  wire [63:0] rw3 = wb3[rb_idx];

  // S_WR 组合：4 行的 per-channel 重量化字节 + 写选择
  logic [8:0]  q_rem;                 // 本 quad 有效行数 1..4（尾 quad）
  logic [7:0]  qb0, qb1, qb2, qb3;
  logic [7:0]  q_wsel;
  always_comb begin
    q_rem = nrows_r - {2'b0, n};
    if (q_rem > 9'd4) q_rem = 9'd4;
  end
  always_comb begin
    qb0 = f_sat8(f_rsh(acc0 * $signed({1'b0, mul_b[{n[2], 2'b00}]}), 7 + int'(shn_b[{n[2], 2'b00}])));
    qb1 = f_sat8(f_rsh(acc1 * $signed({1'b0, mul_b[{n[2], 2'b01}]}), 7 + int'(shn_b[{n[2], 2'b01}])));
    qb2 = f_sat8(f_rsh(acc2 * $signed({1'b0, mul_b[{n[2], 2'b10}]}), 7 + int'(shn_b[{n[2], 2'b10}])));
    qb3 = f_sat8(f_rsh(acc3 * $signed({1'b0, mul_b[{n[2], 2'b11}]}), 7 + int'(shn_b[{n[2], 2'b11}])));
    q_wsel = 8'd0;
    if (q_rem >= 9'd1) q_wsel[{n[2], 2'b00}] = 1'b1;
    if (q_rem >= 9'd2) q_wsel[{n[2], 2'b01}] = 1'b1;
    if (q_rem >= 9'd3) q_wsel[{n[2], 2'b10}] = 1'b1;
    if (q_rem >= 9'd4) q_wsel[{n[2], 2'b11}] = 1'b1;
  end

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
      acc0   <= '0;  acc1 <= '0;  acc2 <= '0;  acc3 <= '0;
      araddr <= '0;
      wraddr <= '0;
      wrdata <= '0;
      wrsel  <= '0;
      kw8    <= '0;
      rw32   <= '0;
      trow_r <= '0;
      for (int i = 0; i < 8; i++) begin
        mul_b[i] <= 8'd127;                    // 缺省 127/128 ≈ 1（表未覆盖时也不会崩）
        shn_b[i] <= 8'd0;
      end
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
        acc0 <= '0; acc1 <= '0; acc2 <= '0; acc3 <= '0;
        st        <= S_RUN;             // runner 在 t==0 等 quad 0 就绪（见 S_RUN）
        ld_arm    <= 1'b1;              // 载入器从本拍起连续载入所有行
        ld_r      <= '0;
        ld_j      <= '0;
        ld_base   <= '0;
        rdy_cnt   <= '0;
        done_rows <= '0;
      end else begin
        case (st)
          // ---- 逐激活字累加：流水化（吞吐 1 个 8-MAC 组 × 4 行/拍；每 token 计 kw8+3 拍）----
          //   周期 t：t=0..kw8-1 发 araddr(t)（同步读 1 拍 + 寄存 1 拍 → 数据在 t+2 到）
          //           t=2..kw8+1 乘（4 行：prd_j ← ardata(t-2) × wb_j[{n[2],t-2}]）
          //           t=3..kw8+2 树+累加（acc_j ← acc_j + dot_j）
          //   quad 首（t==0）若 4 行缓冲尚未全部就绪则原地等待（不推进 t、不发地址）。
          S_RUN: begin
            if ((t == 8'd0) && (({3'b0, n} + 10'd4) > rdy_cnt)) begin
              // 等 quad 行缓冲（首 quad 8E 拍；down 等载入；nt 大时被运行隐藏）
            end else begin
              if (t < kw8)
                araddr <= abase_r + m * kw8 + {7'd0, t[6:0]};
              if ((t >= 8'd2) && ((t - 8'd2) < kw8)) begin
                for (int i = 0; i < 8; i++) begin
                  automatic logic signed [7:0] av = $signed(ardata[i*8 +: 8]);
                  prd0[i] <= av * f_byte(rw0, i);
                  prd1[i] <= av * f_byte(rw1, i);
                  prd2[i] <= av * f_byte(rw2, i);
                  prd3[i] <= av * f_byte(rw3, i);
                end
              end
              if ((t >= 8'd3) && ((t - 8'd3) < kw8)) begin
                acc0 <= acc0 + dot0;
                acc1 <= acc1 + dot1;
                acc2 <= acc2 + dot2;
                acc3 <= acc3 + dot3;
              end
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
            // per-channel 重量化（4 行）：y_q = sat8(rs(acc * MUL, 7 + SH))；一次写 4 字节
            wrdata <= n[2] ? {qb3, qb2, qb1, qb0, 32'd0}
                           : {32'd0, qb3, qb2, qb1, qb0};
            wrsel  <= q_wsel;
            wr_en  <= 1'b1;
            if (m == nt_r - 1) begin
              m <= '0;
              t <= '0;                         // quad 切换：流水计数与累加器都要清零
              acc0 <= '0; acc1 <= '0; acc2 <= '0; acc3 <= '0;
              done_rows <= done_rows + {6'd0, q_rem[2:0]};   // 行完成 → 归还缓冲（反压解除）
              if (({2'b0, n} + 9'd4) >= nrows_r) begin
                st   <= S_DONE;
                done <= 1'b1;
              end else begin
                n  <= n + 7'd4;
                st <= S_RUN;            // 下一 quad：缓冲若未就绪则在 S_RUN t==0 等
              end
            end else begin
              m  <= m + 1'b1;
              t  <= '0;
              acc0 <= '0; acc1 <= '0; acc2 <= '0; acc3 <= '0;
              st <= S_RUN;
            end
          end
          S_DONE: st <= S_IDLE;
          default: st <= S_IDLE;
        endcase

        // ---- 行载入器（独立于 runner）：本拍消费上一拍发的字，同时发下一字地址 ----
        if (ld_arm && !ld_stall) begin
          // 条目索引 = quad 奇偶（bit6）+ 条目号（6 位，0..39）→ {row[2], entry} 共 7 位
          // slot = row[1:0]（4 个独立数组，各 1 读 1 写口）
          case (ld_r[1:0])
            2'd0: if (ld_j[0] == 1'b0) wb0[{ld_r[2], ld_j[6:1]}][31:0]  <= wdata;  // lo 先到
                  else                 wb0[{ld_r[2], ld_j[6:1]}][63:32] <= wdata;  // hi 后到
            2'd1: if (ld_j[0] == 1'b0) wb1[{ld_r[2], ld_j[6:1]}][31:0]  <= wdata;
                  else                 wb1[{ld_r[2], ld_j[6:1]}][63:32] <= wdata;
            2'd2: if (ld_j[0] == 1'b0) wb2[{ld_r[2], ld_j[6:1]}][31:0]  <= wdata;
                  else                 wb2[{ld_r[2], ld_j[6:1]}][63:32] <= wdata;
            2'd3: if (ld_j[0] == 1'b0) wb3[{ld_r[2], ld_j[6:1]}][31:0]  <= wdata;
                  else                 wb3[{ld_r[2], ld_j[6:1]}][63:32] <= wdata;
          endcase
          // 行首锁存本行的 per-channel 系数（同步读 ROM）
          if (ld_j == 8'd0) begin
            mul_b[ld_r[2:0]] <= mulrom[trow_r + {5'd0, ld_r}];
            shn_b[ld_r[2:0]] <= shrom[trow_r + {5'd0, ld_r}];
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
