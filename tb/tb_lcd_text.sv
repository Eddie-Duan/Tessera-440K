// =============================================================================
//  tb_lcd_text.sv —— lcd_text 自检 testbench
//
//  覆盖内容：
//   1) lcd_rst 上电低电平定时（本 tb 用 RST_CYC=200 拍缩短仿真时间；
//      RTL 默认 RST_HOLD_CYCLES=500000 拍 = 10 ms @50 MHz）
//   2) 一帧内的时序结构：
//        行周期 = 1056 拍（h 计数 0..1055）      HS 低电平 = 128 拍
//        帧周期 = 554400 拍（1056*525）         帧内 HS 脉冲 = 525（v 计数 0..524）
//        VS 低电平 = 2*1056 拍                   DE 像素 = 800*480 = 384000
//        DE 行数 = 480，每行 DE = 800
//   3) 字模一致性：把 "TESSERA-440K" 写进第 0 行，然后
//        - 采样 'T' 左上角第一个点亮像素 -> 必须是前景色
//        - 采样 'T' 同一行的一个暗像素   -> 必须是背景色
//        - 采样纯背景区                   -> 必须是背景色
//        - 采样光标下划线                 -> 必须是前景色
//        - 统计 'T' 单元内前景色像素总数 -> 必须等于 font.mem 里该字形的点数和
//
//  通过打印 "[PASS] n/n"，失败打印 "[FAIL] n/n" 并 $fatal。
// =============================================================================
`timescale 1ns / 1ps

module tb_lcd_text;

    // ---------------------------------------------------------------- 常量
    localparam int  RST_CYC = 200;          // 覆盖 RTL 的 500000（10ms），仅为提速
    localparam int  H_TOTAL = 1056;
    localparam int  V_TOTAL = 525;
    localparam int  H_SYNC  = 128;
    localparam int  V_SYNC  = 2;
    localparam int  DISP_X0 = 216;          // H_SYNC + H_BACK
    localparam int  DISP_Y0 = 35;           // V_SYNC + V_BACK
    localparam int  CUR_X   = 99;           // 光标放在最右下角，避开 'T'
    localparam int  CUR_Y   = 29;

    localparam logic [23:0] FG = 24'hE0F0FF;
    localparam logic [23:0] BG = 24'h101820;

    localparam int NCH = 12;                // "TESSERA-440K" = 12 个字符
    localparam logic [8*NCH-1:0] MSG = "TESSERA-440K";

    // ---------------------------------------------------------------- 时钟/复位
    logic clk = 1'b0;
    always #10 clk = ~clk;                  // 20 ns -> 50 MHz

    logic rst_n;

    // ---------------------------------------------------------------- DUT 信号
    logic        wr_en;
    logic [11:0] wr_addr;
    logic [7:0]  wr_data;
    logic [11:0] chr_addr;
    logic [7:0]  chr_data;
    logic [6:0]  cursor_x;
    logic [4:0]  cursor_y;

    logic [23:0] lcd_rgb;
    logic        lcd_de, lcd_hs, lcd_vs, lcd_clk, lcd_bl, lcd_rst;

    lcd_text #(
        .RST_HOLD_CYCLES (RST_CYC)
    ) dut (
        .clk      (clk),
        .rst_n    (rst_n),
        .wr_en    (wr_en),
        .wr_addr  (wr_addr),
        .wr_data  (wr_data),
        .chr_addr (chr_addr),
        .chr_data (chr_data),
        .cursor_x (cursor_x),
        .cursor_y (cursor_y),
        .lcd_rgb  (lcd_rgb),
        .lcd_de   (lcd_de),
        .lcd_hs   (lcd_hs),
        .lcd_vs   (lcd_vs),
        .lcd_clk  (lcd_clk),
        .lcd_bl   (lcd_bl),
        .lcd_rst  (lcd_rst)
    );

    wire hs_act = ~lcd_hs;                  // 低有效
    wire vs_act = ~lcd_vs;

    // ---------------------------------------------------------------- 字模参考
    logic [7:0] font_ref [0:1535];
    int t_px, t_py;                         // 'T' 左上第一个点亮像素（单元内）
    int d_px, d_py;                         // 'T' 同一行的一个暗像素
    int t_pop;                              // 'T' 点亮像素总数
    int k_pop;                              // 'K'（第 10 列）点亮像素总数
    localparam int K_GLYPH = 8'h4B - 8'h20; // 'K' -> 字模 43
    localparam int K_COL   = 11;            // "TESSERA-440K" 的最后一列（第 11 列）
    int tgt1_x, tgt1_y, tgt2_x, tgt2_y, tgt3_x, tgt3_y, tgt4_x, tgt4_y;

    initial begin : font_model
        $readmemh("mem/font.mem", font_ref);

        // 'T' = 0x54 -> 字模 52
        t_px = -1; t_py = -1;
        for (int yy = 0; yy < 16; yy++) begin
            for (int xx = 0; xx < 8; xx++) begin
                if ((t_px < 0) && (((font_ref[52*16+yy] >> (7-xx)) & 1) == 1)) begin
                    t_px = xx;
                    t_py = yy;
                end
            end
        end

        // 同一行里从右往左第一个暗像素
        d_px = -1; d_py = t_py;
        for (int xx = 7; xx >= 0; xx--) begin
            if ((d_px < 0) && (((font_ref[52*16+t_py] >> (7-xx)) & 1) == 0))
                d_px = xx;
        end

        t_pop = 0;
        for (int yy = 0; yy < 16; yy++)
            for (int xx = 0; xx < 8; xx++)
                t_pop += (font_ref[52*16+yy] >> (7-xx)) & 1;

        k_pop = 0;
        for (int yy = 0; yy < 16; yy++)
            for (int xx = 0; xx < 8; xx++)
                k_pop += (font_ref[K_GLYPH*16+yy] >> (7-xx)) & 1;

        // 采样点（DE 区内的像素坐标，dx = x-216, dy = y-35）
        tgt1_x = t_px;               tgt1_y = t_py;                 // 'T' 首亮点
        tgt2_x = d_px;               tgt2_y = d_py;                 // 'T' 同行的暗点
        tgt3_x = 400;                tgt3_y = 200;                  // 纯背景
        tgt4_x = CUR_X*8 + 3;        tgt4_y = CUR_Y*16 + 15;        // 光标下划线

        $display("[INFO] font.mem 载入：'T' 首亮点=(%0d,%0d) 暗点=(%0d,%0d) 点数=%0d ; 'K' 点数=%0d",
                 t_px, t_py, d_px, d_py, t_pop, k_pop);
        $display("[INFO] 采样点 dx/dy: T=(%0d,%0d) dark=(%0d,%0d) bg=(%0d,%0d) cur=(%0d,%0d)",
                 tgt1_x, tgt1_y, tgt2_x, tgt2_y, tgt3_x, tgt3_y, tgt4_x, tgt4_y);
    end

    // ---------------------------------------------------------------- 写字符串
    initial begin : stim
        rst_n     = 1'b0;
        wr_en     = 1'b0;
        wr_addr   = 12'd0;
        wr_data   = 8'd0;
        cursor_x  = 7'd99;                  // CUR_X
        cursor_y  = 5'd29;                  // CUR_Y

        repeat (5) @(posedge clk);

        // 复位期间把 "TESSERA-440K" 写进第 0 行（地址 = 行*100 + 列，行 0 -> 0..10）
        for (int i = 0; i < NCH; i++) begin
            wr_en   <= 1'b1;
            wr_addr <= i[11:0];
            wr_data <= MSG[8*(NCH-1-i) +: 8];
            @(posedge clk);
        end
        wr_en <= 1'b0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
    end

    // ---------------------------------------------------------------- 复位脉宽
    int rst_lo = 0;
    int rst_lo_final = -1;
    always @(posedge clk) begin
        if (rst_n) begin
            if (!lcd_rst) rst_lo = rst_lo + 1;
            else if (rst_lo_final < 0) rst_lo_final = rst_lo;
        end
    end

    // ---------------------------------------------------------------- 测量
    int  hs_hi, hs_w_last, hs_wid;
    int  vs_hi, vs_w_last;
    int  c_hs, c_vs, l_period, f_period;
    int  hs_cnt, f_lines;
    int  de_cnt, f_de;
    int  row_pix, de_rows, max_row_pix, f_rows, f_maxpix, f_cell, f_k;
    int  dx, dy, cell_lit, k_lit;
    int  n_frames;
    bit  hs_d, vs_d, de_d;
    bit  hs_seen, vs_seen, f_valid, reported;
    logic [23:0] cap1, cap2, cap3, cap4;
    bit  cap1_v, cap2_v, cap3_v, cap4_v;

    always @(posedge lcd_clk) begin
        if (lcd_rst !== 1'b1) begin
            hs_hi = 0; hs_w_last = -1; hs_wid = 0; vs_hi = 0; vs_w_last = -1;
            c_hs = 0; c_vs = 0; l_period = -1; f_period = -1;
            hs_cnt = 0; f_lines = -1; de_cnt = 0; f_de = -1;
            row_pix = 0; de_rows = 0; max_row_pix = 0;
            f_rows = -1; f_maxpix = -1; f_cell = -1; f_k = -1;
            dx = 0; dy = -1; cell_lit = 0; k_lit = 0; n_frames = 0;
            hs_d = 0; vs_d = 0; de_d = 0;
            hs_seen = 0; vs_seen = 0; f_valid = 0; reported = 0;
            cap1_v = 0; cap2_v = 0; cap3_v = 0; cap4_v = 0;
        end else begin
            // ---- HS / VS 电平宽度 ----
            if (hs_act) hs_hi = hs_hi + 1;
            else begin
                if (hs_hi > 0) begin hs_w_last = hs_hi; hs_wid = hs_hi; end
                hs_hi = 0;
            end
            if (vs_act) vs_hi = vs_hi + 1;
            else begin
                if (vs_hi > 0) vs_w_last = vs_hi;
                vs_hi = 0;
            end

            // ---- 帧边界：用 VS 的下降沿（脉冲结束）作为一帧的终点，
            //      这样即使监视起点落在 VS 脉冲中间，第一次也不会产生假帧周期 ----
            if (!vs_act && vs_d) begin
                if (vs_seen) begin
                    f_period = c_vs;
                    f_lines  = hs_cnt;
                    f_de     = de_cnt;
                    f_rows   = de_rows;
                    f_maxpix = max_row_pix;
                    f_cell   = cell_lit;
                    f_k      = k_lit;
                    f_valid  = 1;
                end
                vs_seen = 1; c_vs = 1;
                hs_cnt = 0; de_cnt = 0;
                de_rows = 0; max_row_pix = 0; cell_lit = 0; k_lit = 0; dy = -1;
                n_frames = n_frames + 1;
            end else begin
                c_vs = c_vs + 1;
            end
            vs_d = vs_act;

            if (hs_act && !hs_d) begin
                if (hs_seen) l_period = c_hs;
                hs_seen = 1; c_hs = 1;
                hs_cnt = hs_cnt + 1;
            end else begin
                c_hs = c_hs + 1;
            end
            hs_d = hs_act;

            // ---- DE 像素统计与采样 ----
            if (lcd_de) begin
                if (!de_d) begin
                    dx = 0;
                    dy = dy + 1;
                    de_rows = de_rows + 1;
                    row_pix = 0;
                end
                if ((dx == tgt1_x) && (dy == tgt1_y)) begin cap1 = lcd_rgb; cap1_v = 1; end
                if ((dx == tgt2_x) && (dy == tgt2_y)) begin cap2 = lcd_rgb; cap2_v = 1; end
                if ((dx == tgt3_x) && (dy == tgt3_y)) begin cap3 = lcd_rgb; cap3_v = 1; end
                if ((dx == tgt4_x) && (dy == tgt4_y)) begin cap4 = lcd_rgb; cap4_v = 1; end

                if ((dx < 8) && (dy < 16))
                    cell_lit = cell_lit + (lcd_rgb === FG);
                if ((dx >= K_COL*8) && (dx < K_COL*8 + 8) && (dy < 16))
                    k_lit = k_lit + (lcd_rgb === FG);

                row_pix = row_pix + 1;
                if (row_pix > max_row_pix) max_row_pix = row_pix;
                dx = dx + 1;
                de_cnt = de_cnt + 1;
            end
            de_d = lcd_de;

            // ---- 收尾 ----
            if (n_frames > 4 && !f_valid) begin
                $display("[FAIL] 超时：4 帧内没有得到完整的帧测量（n_frames=%0d）", n_frames);
                $fatal(1, "tb_lcd_text timeout");
            end
            if (f_valid && !reported) begin
                reported = 1;
                do_checks();
            end
        end
    end

    // ---------------------------------------------------------------- 检查
    task automatic do_checks();
        int total, pass;

        total = 0; pass = 0;
        $display("");
        $display("========== LCD 时序/像素 实测 ==========");
        $display(" 行周期        : %0d 拍 (期望 1056 = 0..1055)", l_period);
        $display(" HS 低电平     : %0d 拍 (期望 128)", hs_wid);
        $display(" 帧周期        : %0d 拍 (期望 554400 = 1056*525)", f_period);
        $display(" 帧内 HS 脉冲  : %0d   (期望 525 = 0..524)", f_lines);
        $display(" VS 低电平     : %0d 拍 (期望 2112 = 2*1056)", vs_w_last);
        $display(" DE 像素/帧    : %0d   (期望 384000 = 800*480)", f_de);
        $display(" DE 行数       : %0d   (期望 480)", f_rows);
        $display(" 每行 DE 像素  : %0d   (期望 800)", f_maxpix);
        $display(" 'T' 单元亮点  : %0d   (字模点数 %0d)", f_cell, t_pop);
        $display(" 'K' 单元亮点  : %0d   (字模点数 %0d)", f_k, k_pop);
        $display(" 采样颜色      : T=%06X dark=%06X bg=%06X cursor=%06X (v=%0d%0d%0d%0d)",
                 cap1, cap2, cap3, cap4, cap1_v, cap2_v, cap3_v, cap4_v);
        $display("---------------------------------------");

        // 1) 复位脉宽
        total++; if ((rst_lo_final >= RST_CYC) && (rst_lo_final <= RST_CYC + 2)) pass++;
        $display(" [%s] lcd_rst 低电平脉宽 = %0d 拍 (RST_CYC=%0d)",
                 (rst_lo_final >= RST_CYC && rst_lo_final <= RST_CYC+2) ? "ok" : "NG",
                 rst_lo_final, RST_CYC);

        // 2) 背光常开
        total++; if (lcd_bl === 1'b1) pass++;
        $display(" [%s] lcd_bl 常为 1", (lcd_bl === 1'b1) ? "ok" : "NG");

        // 3) 行周期 1056
        total++; if (l_period == H_TOTAL) pass++;
        $display(" [%s] HS 行周期 = %0d (期望 %0d)", (l_period == H_TOTAL) ? "ok" : "NG", l_period, H_TOTAL);

        // 4) HS 低电平 128
        total++; if (hs_wid == H_SYNC) pass++;
        $display(" [%s] HS 低电平 = %0d (期望 %0d)", (hs_wid == H_SYNC) ? "ok" : "NG", hs_wid, H_SYNC);

        // 5) 帧周期 1056*525
        total++; if (f_period == H_TOTAL*V_TOTAL) pass++;
        $display(" [%s] VS 帧周期 = %0d (期望 %0d)", (f_period == H_TOTAL*V_TOTAL) ? "ok" : "NG",
                 f_period, H_TOTAL*V_TOTAL);

        // 6) 帧内 HS 脉冲数 525
        total++; if (f_lines == V_TOTAL) pass++;
        $display(" [%s] 帧内 HS 脉冲 = %0d (期望 %0d)", (f_lines == V_TOTAL) ? "ok" : "NG", f_lines, V_TOTAL);

        // 7) VS 低电平 2 行
        total++; if (vs_w_last == V_SYNC*H_TOTAL) pass++;
        $display(" [%s] VS 低电平 = %0d 拍 (期望 %0d)", (vs_w_last == V_SYNC*H_TOTAL) ? "ok" : "NG",
                 vs_w_last, V_SYNC*H_TOTAL);

        // 8) DE 像素总数 384000
        total++; if (f_de == 800*480) pass++;
        $display(" [%s] DE 像素/帧 = %0d (期望 %0d)", (f_de == 800*480) ? "ok" : "NG", f_de, 800*480);

        // 9) DE 行数 480
        total++; if (f_rows == 480) pass++;
        $display(" [%s] DE 行数 = %0d (期望 480)", (f_rows == 480) ? "ok" : "NG", f_rows);

        // 10) 每行 DE 800
        total++; if (f_maxpix == 800) pass++;
        $display(" [%s] 每行 DE = %0d (期望 800)", (f_maxpix == 800) ? "ok" : "NG", f_maxpix);

        // 11) 'T' 首个点亮像素 == 前景色
        total++; if (cap1_v && (cap1 === FG)) pass++;
        $display(" [%s] 'T' 首亮点 (%0d,%0d) = %06X (期望前景 %06X)",
                 (cap1_v && (cap1 === FG)) ? "ok" : "NG", tgt1_x, tgt1_y, cap1, FG);

        // 12) 'T' 同行暗点 == 背景色
        total++; if (cap2_v && (cap2 === BG)) pass++;
        $display(" [%s] 'T' 同行暗点 (%0d,%0d) = %06X (期望背景 %06X)",
                 (cap2_v && (cap2 === BG)) ? "ok" : "NG", tgt2_x, tgt2_y, cap2, BG);

        // 13) 纯背景点
        total++; if (cap3_v && (cap3 === BG)) pass++;
        $display(" [%s] 背景点 (%0d,%0d) = %06X (期望 %06X)",
                 (cap3_v && (cap3 === BG)) ? "ok" : "NG", tgt3_x, tgt3_y, cap3, BG);

        // 14) 光标下划线
        total++; if (cap4_v && (cap4 === FG)) pass++;
        $display(" [%s] 光标下划线 (%0d,%0d) = %06X (期望前景 %06X)",
                 (cap4_v && (cap4 === FG)) ? "ok" : "NG", tgt4_x, tgt4_y, cap4, FG);

        // 15) 'T' 单元内前景像素数 == 字模点数
        total++; if (f_cell == t_pop) pass++;
        $display(" [%s] 'T' 单元亮点数 = %0d (字模 %0d)", (f_cell == t_pop) ? "ok" : "NG", f_cell, t_pop);

        // 16) 第 10 列 'K' 单元亮点数 == 字形 'K' 点数（不同地址取到不同字模）
        total++; if (f_k == k_pop) pass++;
        $display(" [%s] 第%0d列 'K' 单元亮点数 = %0d (字模 %0d)", (f_k == k_pop) ? "ok" : "NG",
                 K_COL, f_k, k_pop);

        $display("---------------------------------------");
        if (pass == total) begin
            $display("[PASS] %0d/%0d", pass, total);
            $finish;
        end else begin
            $display("[FAIL] %0d/%0d", pass, total);
            $fatal(1, "tb_lcd_text checks failed");
        end
    endtask

endmodule
