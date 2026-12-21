`timescale 1ns/1ps
// softmax_row（全字节操作；v32：跨行流式 + 逐行并行除法 + prenorm 路径）
//   m = max(s) ; d = clamp(m - s, 0..31) ; e = EXP_LUT[d] (u8)
//   S = Σe ; R = floor(2^30 / S) ; p = sat8( (e*R) >> 23 )
//
// 语义与 v26（逐行三遍）逐位一致：
//   m 取有符号字节最大值；e/sum/R/p 公式不变；写入顺序不参与数值。
// v32 结构（行数 ≤ 32，stride_w*rows ≤ 1024）：
//   - 每遍不再"一行一遍"，而是"全部行一次流式"：
//       E 遍：连续读 rows*stride 个字（2 拍读延迟），每行写回 e（同地址）；
//       DIV ：32 条 lane 并行（每行一条）同时走 31 步长除 → 32 拍覆盖全部行；
//       P 遍：连续读 e、写 p（同地址）。
//     一次调用：E(rows*stride+2) + DIV(32) + P(rows*stride+2)（prenorm=1 无 M 遍）。
//     rows=12,stride=16：420 拍（v26 为 12*86=1032 拍）。
//   - prenorm=1：行内最大值已知为 100（sched 的 PT 把有效 lane 平移到 s-mx+100、
//     未用 lane 填 77）；跳过 M 遍、mx 恒取 100。数值与 prenorm=0 逐位相同：
//     s'=sat8(s-mx+100) ≤ 100 且最大 lane=100；
//     d'=100-s'：s-mx ≥ -100 时 = mx-s；s-mx < -100 时 s'=-127 → d'=227→31（原 d>100→31 同 e=0）；
//     未用 lane 77：d'=23 → e=0（原来靠 PT 填 77 也是 23）。
//   - prenorm=0：保留 M 遍（跨行流式，逐行 max 存 mx_arr）供通用自检。
//   - 32 条 lane 的除法器与 v26 单行完全同一递推（rem 40bit、rr 32bit、31 步）。
`include "tess_pkg.svh"
module softmax_row (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic        prenorm,      // 1: 行内 max 已知为 100（PT 平移后）→ 跳过 M 遍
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
  localparam int MAXR = 32;
  localparam logic [2:0] S_IDLE=0, S_M=1, S_E=2, S_DIV=3, S_P=4, S_DONE=5;

  logic [2:0]  st;
  logic        pre_r;
  logic [13:0] base_r;
  logic [5:0]  stride_r;
  logic [7:0]  rows_r;
  logic [9:0]  iss;                // 发地址序号（0..tot-1）
  logic [9:0]  widx;               // 处理/写序号（0..tot-1）
  logic [5:0]  prow, pcol;         // 处理中的行/列
  logic        q1, q2;             // 读流水有效（q2=数据到达本拍）
  logic signed [7:0] mx_cur;
  logic signed [7:0] mx_arr [0:MAXR-1];
  logic [15:0] ssum_cur;
  logic [15:0] ssum_arr [0:MAXR-1];
  logic [39:0] rem_arr [0:MAXR-1];
  logic [31:0] rr_arr  [0:MAXR-1];
  logic [31:0] rr_cur;
  logic [5:0]  div_i;

  wire [10:0] tot = {5'd0, rows_r[5:0]} * {5'd0, stride_r};
  wire        issue_v  = ({1'b0, iss} < tot);
  wire [5:0]  rows_m1  = rows_r[5:0] - 6'd1;
  wire        at_row_end = (pcol == stride_r - 6'd1);
  wire        at_last    = at_row_end && (prow == rows_m1);

  wire signed [7:0]  bmax8 = f_max8(ardata);
  wire signed [7:0]  mx_use = pre_r ? 8'sd100 : mx_cur;
  wire [63:0]        e8    = f_exp8(ardata, int'(mx_use));
  wire signed [31:0] esum8 = f_esum8(ardata, int'(mx_use));
  wire [15:0]        esum16 = esum8[15:0];
  wire [63:0]        p8    = f_prob8(ardata, rr_cur);

  // 除法 lane0 的"下一步"值（DIV 最后一步当拍装载 rr_cur 用）
  wire [39:0] sh0 = {rem_arr[0][38:0], (div_i == 6'd31)};
  wire [39:0] ss0 = {24'd0, ssum_arr[0]};
  wire [31:0] rr0_next = (sh0 >= ss0) ? ((rr_arr[0] << 1) | 32'd1) : (rr_arr[0] << 1);

  assign busy = (st != S_IDLE) && (st != S_DONE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 0; wr_en <= 0;
      pre_r <= 0; base_r <= 0; stride_r <= 0; rows_r <= 0;
      iss <= 0; widx <= 0; prow <= 0; pcol <= 0; q1 <= 0; q2 <= 0;
      mx_cur <= -8'sd127; ssum_cur <= 0; rr_cur <= 0; div_i <= 0;
      araddr <= 0; wraddr <= 0; wrdata <= 0; wrsel <= 0;
      for (int i = 0; i < MAXR; i++) begin
        mx_arr[i] <= -8'sd127; ssum_arr[i] <= 0; rem_arr[i] <= 0; rr_arr[i] <= 0;
      end
    end else begin
      done <= 1'b0; wr_en <= 1'b0;
      if (start && st == S_IDLE) begin
        base_r <= base; stride_r <= stride_w; rows_r <= rows; pre_r <= prenorm;
        iss <= 0; widx <= 0; prow <= 0; pcol <= 0; q1 <= 0; q2 <= 0;
        mx_cur <= -8'sd127; ssum_cur <= 0; div_i <= 0;
        st <= prenorm ? S_E : S_M;
      end else begin
        case (st)
          // ---------- 第 1 遍（仅 prenorm=0）：跨行流式 max ----------
          S_M: begin
            if (issue_v) begin araddr <= base_r + {4'd0, iss}; iss <= iss + 1'b1; end
            q2 <= q1; q1 <= issue_v;
            if (q2) begin
              if (at_row_end) begin
                mx_arr[prow] <= (bmax8 > mx_cur) ? bmax8 : mx_cur;
                mx_cur <= -8'sd127;
                pcol <= 0; prow <= prow + 1'b1;
              end else begin
                if (bmax8 > mx_cur) mx_cur <= bmax8;
                pcol <= pcol + 1'b1;
              end
              widx <= widx + 1'b1;
              if (at_last) begin
                iss <= 0; widx <= 0; prow <= 0; pcol <= 0; q1 <= 0; q2 <= 0;
                // 行 0 的 max：rows==1 时就是本拍刚算出的值
                mx_cur <= (rows_r == 8'd1) ? ((bmax8 > mx_cur) ? bmax8 : mx_cur) : mx_arr[0];
                ssum_cur <= 0;
                st <= S_E;
              end
            end
          end
          // ---------- 第 2 遍：跨行流式写回 e（并逐行累加 S） ----------
          S_E: begin
            if (issue_v) begin araddr <= base_r + {4'd0, iss}; iss <= iss + 1'b1; end
            q2 <= q1; q1 <= issue_v;
            if (q2) begin
              wraddr <= base_r + {4'd0, widx};
              wrdata <= e8;
              wrsel  <= 8'hFF;
              wr_en  <= 1'b1;
              if (at_row_end) begin
                ssum_arr[prow] <= ssum_cur + esum16;
                ssum_cur <= 16'd0;
                pcol <= 0; prow <= prow + 1'b1;
                if (!pre_r && !at_last) mx_cur <= mx_arr[prow + 1'b1];
              end else begin
                ssum_cur <= ssum_cur + esum16;
                pcol <= pcol + 1'b1;
              end
              widx <= widx + 1'b1;
              if (at_last) begin
                iss <= 0; widx <= 0; prow <= 0; pcol <= 0; q1 <= 0; q2 <= 0;
                div_i <= 0;
                st <= S_DIV;
              end
            end
          end
          // ---------- 逐行并行除法：32 条 lane 同时 31 步 ----------
          S_DIV: begin
            if (div_i == 6'd0) begin
              for (int i = 0; i < MAXR; i++) begin
                rem_arr[i] <= 40'd0;
                rr_arr[i]  <= 32'd0;
              end
              div_i <= 6'd31;
            end else begin
              for (int i = 0; i < MAXR; i++) begin
                if (i < rows_r) begin
                  automatic logic [39:0] sh = {rem_arr[i][38:0], (div_i == 6'd31)};
                  automatic logic [39:0] ss = {24'd0, ssum_arr[i]};
                  if (sh >= ss) begin
                    rem_arr[i] <= sh - ss;
                    rr_arr[i]  <= (rr_arr[i] << 1) | 32'd1;
                  end else begin
                    rem_arr[i] <= sh;
                    rr_arr[i]  <= (rr_arr[i] << 1);
                  end
                end
              end
              div_i <= div_i - 6'd1;
              if (div_i == 6'd1) begin
                iss <= 0; widx <= 0; prow <= 0; pcol <= 0; q1 <= 0; q2 <= 0;
                rr_cur <= rr0_next;
                st <= S_P;
              end
            end
          end
          // ---------- 第 3 遍：跨行流式写回 p ----------
          S_P: begin
            if (issue_v) begin araddr <= base_r + {4'd0, iss}; iss <= iss + 1'b1; end
            q2 <= q1; q1 <= issue_v;
            if (q2) begin
              wraddr <= base_r + {4'd0, widx};
              wrdata <= p8;
              wrsel  <= 8'hFF;
              wr_en  <= 1'b1;
              if (at_row_end) begin
                pcol <= 0; prow <= prow + 1'b1;
                if (!at_last) rr_cur <= rr_arr[prow + 1'b1];
              end else begin
                pcol <= pcol + 1'b1;
              end
              widx <= widx + 1'b1;
              if (at_last) begin
                st <= S_DONE; done <= 1'b1;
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
