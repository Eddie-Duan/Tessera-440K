# v25: LM Head 2 拍/切片流水（A/B 交替 + D 收尾）补丁脚本（2026-12-16 13:16）
# 用法: python tools/... 直接跑: python results/exp/_patch_v25_lmhead.py  （在 repo 根）
import io, sys

P = sys.argv[1] if len(sys.argv) > 1 else "rtl/sched.sv"
src = io.open(P, encoding="utf-8").read()

OLD_DECL = """  logic signed [15:0] mp [0:7];
  logic signed [17:0] mt0 [0:3];
  logic signed [18:0] mt1 [0:1];
  logic signed [31:0] ldot;
  always_comb begin
    for (int i = 0; i < 4; i++) mt0[i] = mp[2*i] + mp[2*i+1];
    mt1[0] = mt0[0] + mt0[1];
    mt1[1] = mt0[2] + mt0[3];
    ldot   = mt1[0] + mt1[1];
  end
"""
NEW_DECL = """  logic signed [15:0] mp [0:7];
  // v25 LM Head 2 拍/切片流水：lo 4 乘积和 / hi 4 乘积和（各 < 2^17；macc 32-bit 累加不溢出）
  logic signed [19:0] msum_lo, msum_hi;
  always_comb begin
    msum_lo = $signed(mp[0]) + $signed(mp[1]) + $signed(mp[2]) + $signed(mp[3]);
    msum_hi = $signed(mp[4]) + $signed(mp[5]) + $signed(mp[6]) + $signed(mp[7]);
  end
"""

OLD_FSM = """        S_M2: begin
          if (mn == 10'd512) begin
            if (sample_en) begin z_sum <= 32'd0; sidx <= 9'd0; st <= S_Z0; end
            else st <= S_FIN;
          end else begin
            mk <= '0; macc <= '0;
            c_waddr <= AEW + (mn * 17'd32);                 // 行首 lo 字（字节 0..3）
            st <= S_M3;
          end
        end
        S_M3: begin
          c_waddr <= AEW + (mn * 17'd32) + 17'd1;           // 行首 hi 字（字节 4..7）
          st <= S_M4;
        end
        S_M4: begin
          // 级 1a：切片 mk 的低 4 字节 × 权重 lo 字；同时发本切片的 hi 字地址
          for (int i = 0; i < 4; i++)
            mp[i] <= $signed(xl[mk[3:0]][i*8 +: 8]) * $signed(wdata[i*8 +: 8]);
          c_waddr <= AEW + (mn * 17'd32) + {9'b0, mk[6:0], 1'b0} + 17'd2;  // 下一切片 lo 字
          st <= S_M4C;
        end
        S_M4C: begin
          // 级 1b：切片 mk 的高 4 字节 × 权重 hi 字（wdata 为上一拍发出的 hi 字）
          for (int i = 0; i < 4; i++)
            mp[i+4] <= $signed(xl[mk[3:0]][(i+4)*8 +: 8]) * $signed(wdata[i*8 +: 8]);
          mk <= mk + 1'b1;
          st <= S_M4B;
        end
        S_M4B: begin
          // 级 2：平衡树 + macc + 存 logits / argmax
          automatic logic signed [31:0] la = macc + ldot;
          if (mk == 7'd16) begin
            lg_addr <= mn[8:0];
            lg_data <= la;
            lg_we   <= 1'b1;
            // 采样模式：把 512 个 logit（int32）存 PB[0..511]；贪心模式不写，行为逐位不变
            if (sample_en) begin
              c_wraddr <= PB + {6'b0, mn[8:0]};
              c_wrdata <= {32'd0, la};
              c_wrsel  <= 8'hFF;
              c_wr_en  <= 1'b1;
            end
            if (la > mb) begin mb <= la; best_n <= mn[8:0]; end
            perf_macs   <= perf_macs + 32'd128;
            perf_wbytes <= perf_wbytes + 32'd128;     // 128 个 int8 = 128 字节
            mn <= mn + 10'd1;
            st <= S_M2;
          end else begin
            macc <= la;
            c_waddr <= AEW + (mn * 17'd32) + {9'b0, mk[6:0], 1'b0} + 17'd1;  // 下一切片 hi 字
            st   <= S_M4;
          end
        end
"""

NEW_FSM = """        // v25 LM Head 2 拍/切片流水（与旧 3 拍/切片逐位等价：int32 累加顺序无关）
        //   每行：S_M3(1) + 16×(S_M4=A 拍, S_M4C=B 拍) 32 拍 + S_M4B=D 收尾 1 拍 = 34 拍/行
        //   （旧 = S_M2/S_M3 + 16×3 = 50 拍/行；整模型 512 行省约 8.2k 拍/次 LM）
        //   地址时序（c_waddr→wdata 为 2 拍）：A(k) 发 lo(k+1)，B(k) 发 hi(k+1)，D 发下一行 lo(0)，
        //   S_M3 发 hi(0)（同时清 mk/macc/mp[4..7]）。
        S_M2: begin
          if (mn == 10'd512) begin
            if (sample_en) begin z_sum <= 32'd0; sidx <= 9'd0; st <= S_Z0; end
            else st <= S_FIN;
          end else begin
            mk <= '0; macc <= '0;
            mp[4] <= '0; mp[5] <= '0; mp[6] <= '0; mp[7] <= '0;
            c_waddr <= AEW + (mn * 17'd32);                 // 行首 lo 字（字节 0..3）
            st <= S_M3;
          end
        end
        S_M3: begin
          mk <= '0; macc <= '0;
          mp[4] <= '0; mp[5] <= '0; mp[6] <= '0; mp[7] <= '0;
          c_waddr <= AEW + (mn * 17'd32) + 17'd1;           // 行首 hi 字（字节 4..7）
          st <= S_M4;
        end
        S_M4: begin
          // A(k)：切片 mk 的低 4 字节 × 权重 lo 字；累加切片 k-1 的 hi 和；发下一切片 lo 字
          for (int i = 0; i < 4; i++)
            mp[i] <= $signed(xl[mk[3:0]][i*8 +: 8]) * $signed(wdata[i*8 +: 8]);
          macc <= macc + msum_hi;
          c_waddr <= AEW + (mn * 17'd32) + {9'b0, mk[6:0], 1'b0} + 17'd2;  // 下一切片 lo 字
          st <= S_M4C;
        end
        S_M4C: begin
          // B(k)：切片 mk 的高 4 字节 × 权重 hi 字（wdata 为上一拍发出的 hi 字）
          //       累加本切片 lo 和；k<15 时发下一切片 hi 字
          for (int i = 0; i < 4; i++)
            mp[i+4] <= $signed(xl[mk[3:0]][(i+4)*8 +: 8]) * $signed(wdata[i*8 +: 8]);
          macc <= macc + msum_lo;
          mk <= mk + 1'b1;
          if (mk == 7'd15) st <= S_M4B;
          else begin
            c_waddr <= AEW + (mn * 17'd32) + {9'b0, mk[6:0], 1'b0} + 17'd3;  // 下一切片 hi 字
            st <= S_M4;
          end
        end
        S_M4B: begin
          // D 收尾：加到切片 15 的 hi 和 → la；写 logits / PB / argmax / perf；行间预置下一行 lo 字
          automatic logic signed [31:0] la = macc + msum_hi;
          lg_addr <= mn[8:0];
          lg_data <= la;
          lg_we   <= 1'b1;
          // 采样模式：把 512 个 logit（int32）存 PB[0..511]；贪心模式不写，行为逐位不变
          if (sample_en) begin
            c_wraddr <= PB + {6'b0, mn[8:0]};
            c_wrdata <= {32'd0, la};
            c_wrsel  <= 8'hFF;
            c_wr_en  <= 1'b1;
          end
          if (la > mb) begin mb <= la; best_n <= mn[8:0]; end
          perf_macs   <= perf_macs + 32'd128;
          perf_wbytes <= perf_wbytes + 32'd128;     // 128 个 int8 = 128 字节
          mn <= mn + 10'd1;
          if (mn == 10'd511) st <= S_M2;                 // mn→512，S_M2 转分支
          else begin
            c_waddr <= AEW + ((mn + 10'd1) * 17'd32);    // 下一行 lo 字
            st <= S_M3;
          end
        end
"""

for name, old, new in [("DECL", OLD_DECL, NEW_DECL), ("FSM", OLD_FSM, NEW_FSM)]:
    n = src.count(old)
    if n != 1:
        sys.exit("FAIL: %s old block count=%d (expect 1)" % (name, n))
    src = src.replace(old, new)

io.open(P, "w", encoding="utf-8", newline="\n").write(src)
print("v25 LM head patch applied: DECL + FSM ok")
