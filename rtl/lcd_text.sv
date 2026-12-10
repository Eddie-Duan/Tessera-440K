// =============================================================================
//  lcd_text.sv —— 800x480 RGB LCD 文本显示（100 列 x 30 行，8x16 点阵字模）
//
//  时序严格按 CONTRACT.md 第 6 节（ZYNQ MicroSYS V1.3 / 4.3" 800x480）：
//    H: SYNC 128 + BACK  88 + DISP 800 + FRONT  40 = TOTAL 1056
//    V: SYNC   2 + BACK  33 + DISP 480 + FRONT  10 = TOTAL  525
//    lcd_clk = 25 MHz（50 MHz 二分频），一帧 = 1056*525 = 554400 像素时钟
//
//  字符缓冲：模块内部双口 BRAM，100*30 = 3000 个字符（地址 0..2999），
//            索引 = 行*100 + 列；上电初值全为空格 0x20。
//            写口：wr_en/wr_addr/wr_data（外部写入）
//            读口：chr_addr（地址输出）/ chr_data（数据输出，1 拍延迟）
//
//  字模：mem/font.mem，$readmemh 载入 96*16 = 1536 行，每行 2 位十六进制，
//        bit7 = 最左像素（MSB 在左），行序 = 字形索引*16 + 单元内行号。
//        字符 0x20..0x7F -> 字模 0..95，其它字符显示空格。
//
//  输出相对于内部像素计数有 2 级流水延迟，hs/vs/de/rgb 四者严格对齐。
// =============================================================================
`timescale 1ns / 1ps

module lcd_text #(
    parameter int    RST_HOLD_CYCLES = 500_000,     // lcd_rst 低电平保持：500000/50MHz = 10 ms
    parameter string FONT_FILE       = "mem/font.mem"
) (
    input  logic        clk,          // 50 MHz 系统时钟（U18）
    input  logic        rst_n,        // 异步复位，低有效

    // ---- 字符缓冲写口（外部写入要显示的字符）----
    input  logic        wr_en,
    input  logic [11:0] wr_addr,      // 0..2999 = 行*100 + 列
    input  logic [7:0]  wr_data,      // ASCII 0x20..0x7F

    // ---- 字符缓冲读口（内部双口 BRAM 提供）----
    output logic [11:0] chr_addr,     // 当前像素对应的字符地址
    output logic [7:0]  chr_data,     // 该地址的字符（BRAM 同步读，滞后 1 拍）

    // ---- 下划线光标（字符坐标）----
    input  logic [6:0]  cursor_x,     // 0..99
    input  logic [4:0]  cursor_y,     // 0..29

    // ---- LCD 接口 ----
    output logic [23:0] lcd_rgb,      // 24 位 RGB888
    output logic        lcd_de,       // 数据使能
    output logic        lcd_hs,       // 行同步（低有效）
    output logic        lcd_vs,       // 场同步（低有效）
    output logic        lcd_clk,      // 像素时钟 25 MHz
    output logic        lcd_bl,       // 背光常开
    output logic        lcd_rst       // 面板复位：上电低 10 ms 后拉高
);

    // ------------------------------------------------------------------
    //  常量
    // ------------------------------------------------------------------
    localparam int H_SYNC  = 128;
    localparam int H_BACK  = 88;
    localparam int H_DISP  = 800;
    localparam int H_FRONT = 40;
    localparam int H_TOTAL = 1056;      // 128+88+800+40

    localparam int V_SYNC  = 2;
    localparam int V_BACK  = 33;
    localparam int V_DISP  = 480;
    localparam int V_FRONT = 10;
    localparam int V_TOTAL = 525;       // 2+33+480+10

    localparam int COLS = 100;          // 800 / 8
    localparam int ROWS = 30;           // 480 / 16
    localparam int CH_W = 8;
    localparam int CH_H = 16;

    localparam logic [10:0] H_ACT0 = H_SYNC + H_BACK;              // 216：显示区起点
    localparam logic [10:0] V_ACT0 = V_SYNC + V_BACK;              //  35
    localparam logic [10:0] H_ACT1 = H_SYNC + H_BACK + H_DISP;     // 1016（不含）
    localparam logic [10:0] V_ACT1 = V_SYNC + V_BACK + V_DISP;     //  515（不含）
    localparam logic [31:0] RST_HOLD = RST_HOLD_CYCLES;            // lcd_rst 低电平拍数
    localparam int FONT_N = 96 * 16;                               // 1536

    localparam logic [23:0] COLOR_BG = 24'h10_18_20;    // 背景深色
    localparam logic [23:0] COLOR_FG = 24'hE0_F0_FF;    // 前景浅色

    localparam bit HS_ACT_LOW = 1'b1;   // 本板 RGB 屏行/场同步低有效
    localparam bit VS_ACT_LOW = 1'b1;

    // ------------------------------------------------------------------
    //  25 MHz 像素时钟与像素节拍使能
    //    数据在 lcd_clk 下降沿更新，面板在上升沿采样 -> 半周期建立余量
    // ------------------------------------------------------------------
    logic lcd_clk_r;
    logic px_en;

    always_ff @(posedge clk) begin
        if (!rst_n) lcd_clk_r <= 1'b0;
        else        lcd_clk_r <= ~lcd_clk_r;
    end

    assign lcd_clk = lcd_clk_r;
    assign px_en   = lcd_clk_r;        // 本拍 lcd_clk 将由 1 变 0，即下降沿

    // ------------------------------------------------------------------
    //  面板复位：上电保持低 RST_HOLD_CYCLES 个 clk（默认 10 ms）后拉高
    // ------------------------------------------------------------------
    logic [31:0] rst_cnt;
    logic        lcd_rst_r;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rst_cnt   <= 32'd0;
            lcd_rst_r <= 1'b0;
        end else if (rst_cnt < RST_HOLD) begin
            rst_cnt   <= rst_cnt + 32'd1;
            lcd_rst_r <= 1'b0;
        end else begin
            lcd_rst_r <= 1'b1;
        end
    end

    assign lcd_rst = lcd_rst_r;
    assign lcd_bl  = 1'b1;             // 背光常开

    // ------------------------------------------------------------------
    //  字符缓冲：真双口 BRAM（写口外部，读口内部）
    // ------------------------------------------------------------------
    localparam int CBUF_DEPTH = 4096;  // 12 位地址空间，实际用 0..2999
    logic [7:0] char_mem [0:CBUF_DEPTH-1];

    initial begin : init_char_mem
        for (int i = 0; i < CBUF_DEPTH; i++) char_mem[i] = 8'h20;   // 默认空格
    end

    // 写端口
    always_ff @(posedge clk) begin
        if (wr_en)
            char_mem[wr_addr] <= wr_data;
    end

    // 读端口在下面计数器算出 ch_idx 之后实现（见「字符缓冲读口」）

    // ------------------------------------------------------------------
    //  字模 ROM：96 字符 x 16 行，$readmemh 载入
    // ------------------------------------------------------------------
    logic [7:0] font_mem [0:FONT_N-1];

    initial begin : init_font
        $readmemh(FONT_FILE, font_mem);
    end

    // ------------------------------------------------------------------
    //  行/场 计数器（像素节拍）
    // ------------------------------------------------------------------
    logic [10:0] h_cnt, v_cnt;

    wire h_last = (h_cnt == H_TOTAL - 1);
    wire v_last = (v_cnt == V_TOTAL - 1);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            h_cnt <= 11'd0;
            v_cnt <= 11'd0;
        end else if (px_en) begin
            h_cnt <= h_last ? 11'd0 : h_cnt + 11'd1;
            if (h_last)
                v_cnt <= v_last ? 11'd0 : v_cnt + 11'd1;
        end
    end

    // 当前像素的同步/使能电平（第 0 级）
    wire hs_act = (h_cnt < H_SYNC);
    wire vs_act = (v_cnt < V_SYNC);

    wire de_act = (h_cnt >= H_ACT0) && (h_cnt < H_ACT1) &&
                  (v_cnt >= V_ACT0) && (v_cnt < V_ACT1);

    wire [10:0] x_disp = h_cnt - H_ACT0;            // 0..799
    wire [10:0] y_disp = v_cnt - V_ACT0;            // 0..479

    wire [6:0]  ch_col = x_disp[9:3];               // 0..99
    wire [4:0]  ch_row = y_disp[8:4];               // 0..29
    wire [2:0]  px     = x_disp[2:0];               // 单元内列
    wire [3:0]  py     = y_disp[3:0];               // 单元内行

    wire [11:0] ch_idx = ch_row * 12'd100 + ch_col; // 行*100 + 列

    assign chr_addr = ch_idx;

    // 字符缓冲读口：同步读，随像素节拍推进；chr_data 滞后 chr_addr 一拍
    always_ff @(posedge clk) begin
        if (px_en) chr_data <= char_mem[ch_idx];
    end

    // 当前像素是否落在光标下划线上（单元最后一行）
    wire cur_hit = de_act && (ch_col == cursor_x) && (ch_row == cursor_y);

    // ------------------------------------------------------------------
    //  第 1 级流水：锁存像素位置 / 同步信号 / 光标命中
    //  （chr_data 是同一拍 BRAM 读出的字符，天然对齐）
    // ------------------------------------------------------------------
    logic [2:0] px_s1;
    logic [3:0] py_s1;
    logic       de_s1, hs_s1, vs_s1, cur_s1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            px_s1 <= 3'd0;  py_s1 <= 4'd0;
            de_s1 <= 1'b0;  hs_s1 <= 1'b0;  vs_s1 <= 1'b0;  cur_s1 <= 1'b0;
        end else if (px_en) begin
            px_s1  <= px;
            py_s1  <= py;
            de_s1  <= de_act;
            hs_s1  <= HS_ACT_LOW ? ~hs_act : hs_act;
            vs_s1  <= VS_ACT_LOW ? ~vs_act : vs_act;
            cur_s1 <= cur_hit;
        end
    end

    // ------------------------------------------------------------------
    //  取字模位：非法字符一律显示空格
    // ------------------------------------------------------------------
    logic [7:0]  glyph;                 // 0..95
    logic [10:0] font_idx;              // glyph*16 + py
    logic [7:0]  font_row;
    logic        px_lit;

    always_comb begin
        if (chr_data >= 8'h20 && chr_data <= 8'h7F)
            glyph = chr_data - 8'h20;
        else
            glyph = 8'h00;              // 字模 0 = 空格 = 全 0
    end

    assign font_idx = {glyph[6:0], 4'd0} + {7'd0, py_s1};   // *16
    assign font_row = font_mem[font_idx];
    assign px_lit   = font_row[3'd7 - px_s1];

    // 光标下划线：字符单元最下面一行整行点亮
    wire cur_lit = cur_s1 && (py_s1 == 4'd15);

    // ------------------------------------------------------------------
    //  第 2 级流水：像素取色并输出
    // ------------------------------------------------------------------
    logic [23:0] rgb_s1;

    always_comb begin
        if (!de_s1)             rgb_s1 = 24'h00_00_00;
        else if (px_lit | cur_lit) rgb_s1 = COLOR_FG;
        else                    rgb_s1 = COLOR_BG;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lcd_rgb <= 24'h00_00_00;
            lcd_de  <= 1'b0;
            lcd_hs  <= HS_ACT_LOW ? 1'b1 : 1'b0;
            lcd_vs  <= VS_ACT_LOW ? 1'b1 : 1'b0;
        end else if (px_en) begin
            lcd_rgb <= rgb_s1;
            lcd_de  <= de_s1;
            lcd_hs  <= hs_s1;
            lcd_vs  <= vs_s1;
        end
    end

endmodule
