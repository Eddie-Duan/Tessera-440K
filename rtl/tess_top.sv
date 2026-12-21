`timescale 1ns/1ps
// ============================================================================
//  tess_top.sv —— Tessera-440K 顶层（PL 独立运行，无需 PS）
//
//  组成：
//    * wmem   ：权重 ROM（v28 64-bit 权重口），6 个 32-bit 数组（wm0..wm5，各 16,384 字），
//               同址读 + 2 位组选择 mux 拼 64-bit 字/拍；64-bit 字 k 的 8 字节 = {b[8k+7]..b[8k]}，
//               pair=k[15:14]、off=k[13:0]（emb/L0..L1/LM 全 int8，无 padding）
//    * gram   ：分布式 γ ROM，128 × 64-bit（每层 2 行：r=2l → L{l}_G1，r=2l+1 → L{l}_G2，地址 r*16+q；
//               L4F104 用 8 行 = 128 字 = 1,024 B；L2F320 用 4 行 = 64 字）
//    * amem   ：激活 BRAM，8,000 × 64 位字（L4F104；L2F320 为 7,680）：1024 + 2*NLAYER*TMAX*4
//               + TMAX*16 + 2*NPM*(FFN/8)（同步读 1 拍 + 字节写）
//    * cos/sin：RoPE Q15 表，256 × 64 位字（word[pos*2+w] 装 4 个 int16）
//    * silu   ：SILU_LUT，32 × 64 位字（每字 8 个 int8）
//    * prompt ：prompt ROM，12 个 9 位 token（v21 BPE，mem/hex/prompt.mem）
//    * sched  ：整模型调度器（prefill 12 token → 连续 decode 48 个 token = 60 ≤ TMAX 128）
//    * tok_detok：BPE token→字节 解码器（mem/hex/detok.mem，512×64）
//    * lcd_text / uart_tx / uart_rx：显示与串口（display agent 已写好，未改）
//
//  行为：上电复位释放后等 20 ms → 自动 start；sched 每产出一个 token：
//        token 经 tok_detok 解成文本字节，同类字节追加到 LCD 第 2 行起、同时从串口打印
//        （v21 起 token 是 9-bit BPE id，不再直接当 ASCII）；不可打印字节统一显示 '.'；
//        LCD 顶部行右侧显示 cycle 计数（十六进制）。
//
//  注意：mem/*.mem 是"每行一个十进制整数"，$readmemh 不认十进制/负数，
//        所以 RTL 侧统一用 tools/tessera/make_hexmem.py 生成的 mem/hex/*.mem
//        （数据源仍是 mem/*.mem，不产生第二份真值）。
// ============================================================================
`include "tess_pkg.svh"
`include "params.svh"

module tess_top (
  input  logic        sys_clk,        // 50 MHz（U18）
  input  logic        sys_rst_n,      // 复位按键，低有效
  // ---- LCD（ZYNQ MicroSYS V1.3 / 4.3" 800×480）----
  output logic [23:0] lcd_rgb,
  output logic        lcd_de,
  output logic        lcd_hs,
  output logic        lcd_vs,
  output logic        lcd_clk,
  output logic        lcd_bl,
  output logic        lcd_rst,
  // ---- 串口 ----
  output logic        uart_tx,
  input  logic        uart_rx
);
  localparam int NP   = 12;     // prompt token 数（v21：默认 prompt 12 token，对齐 prompt.mem）
  localparam int NGEN = 48;     // 生成 token 数（12+48=60 ≤ TMAX=128）
  localparam logic [6:0] NP7   = NP;
  localparam logic [7:0] NGEN8 = NGEN;

  // ------------------------------------------------------------ 复位 / 启动
  logic [19:0] por_cnt;
  logic        rst_n;
  logic [23:0] start_cnt;
  logic        start_pulse;

  always_ff @(posedge sys_clk) begin
    if (!sys_rst_n) begin
      por_cnt <= 20'd0;
      rst_n   <= 1'b0;
    end else if (por_cnt != 20'hFFFFF) begin
      por_cnt <= por_cnt + 20'd1;
      rst_n   <= 1'b0;
    end else begin
      rst_n   <= 1'b1;
    end
  end

  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      start_cnt   <= 24'd0;
      start_pulse <= 1'b0;
    end else if (start_cnt != 24'hFFFFFF) begin
      start_cnt   <= start_cnt + 24'd1;
      start_pulse <= (start_cnt == 24'hF_FFFF);      // ~20 ms 后启动一次
    end else begin
      start_pulse <= 1'b0;
    end
  end

  // ------------------------------------------------------------ 存储
  // amem 字数 = 1024 (X+Q) + 2*NLAYER*TMAX*4 (KVK+KVV) + TMAX*16 (P) + 2*NPM*(FFN/8) (H+G)
  // L4F104: 1024 + 4096 + 2048 + 832 = 8,000；L2F320: 1024 + 2048 + 2048 + 2560 = 7,680。
  // 必须与 sched.sv 的 AMAX 推导一致（XB=0,QB=512,KKB=1024,KVB=1024+NLAYER*TMAX*4,...）。
  localparam int AW = 1024 + 2 * NLAYER * TMAX * 4 + TMAX * 16 + 64 * (FFN / 8);

  // 6 个 32-bit ROM 数组（v28）：64-bit 字 k = 0..49151；pair = k[15:14]、off = k[13:0]
  (* rom_style = "block" *) logic [31:0] wm0 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm1 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm2 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm3 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm4 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm5 [0:16383];
  // γ ROM：分布式，GRAM_W(=128) × 64-bit（2*NLAYER 行 × 16 个 64-bit 字；每 8 个 int8 γ）
  (* rom_style = "distributed" *) logic [63:0] gram [0:GRAM_W-1];
    // 位切片：每字节一个 bank（避免 8 写端口复制存储器）
  logic [7:0] am_b0[0:AW-1], am_b1[0:AW-1], am_b2[0:AW-1], am_b3[0:AW-1];
  logic [7:0] am_b4[0:AW-1], am_b5[0:AW-1], am_b6[0:AW-1], am_b7[0:AW-1];

  (* rom_style = "block" *) logic [63:0] cos_rom[0:255];
  (* rom_style = "block" *) logic [63:0] sin_rom[0:255];
  (* rom_style = "block" *) logic [63:0] silu_rom[0:31];
  logic [8:0]  prompt_rom[0:127];

  initial begin
    `ifndef NO_ROM
  $readmemh("mem/hex/w0.mem", wm0);
  $readmemh("mem/hex/w1.mem", wm1);
  $readmemh("mem/hex/w2.mem", wm2);
  $readmemh("mem/hex/w3.mem", wm3);
  $readmemh("mem/hex/w4.mem", wm4);
  $readmemh("mem/hex/w5.mem", wm5);
  $readmemh("mem/hex/gram.mem", gram);
    $readmemh("mem/hex/rope_cos.mem", cos_rom);
    $readmemh("mem/hex/rope_sin.mem", sin_rom);
    $readmemh("mem/hex/silu_lut.mem", silu_rom);
    $readmemh("mem/hex/prompt.mem", prompt_rom);
 `endif

  end

  // ------------------------------------------------------------ sched
  logic        busy, done, token_valid;
  logic [8:0]  token_out;
  logic [15:0] waddr;
  logic [63:0] wdata, wdata_r;
  logic [6:0]  gaddr;
  logic [63:0] gdata, gq;
  logic [14:0] araddr, wraddr;
  logic [63:0] ardata, ardata_r, wrdata;
  logic [7:0]  wrsel;
  logic        wr_en;
  logic [7:0]  caddr, saddr;
  logic [63:0] cdata, sdata;
  logic [4:0]  silu_addr;
  logic [63:0] silu_data;
  logic [6:0]  paddr;
  logic [8:0]  pdata;
  logic [31:0] perf_cycle, perf_wbytes, perf_macs;

  // 1 拍读（v28）：6 个数组按 waddr[13:0] 同址读，输出端用寄存的 2 位组选择位 mux 拼 64-bit。
  //   每个数组单独写标准同步读模板 + 输出端 mux（三元三选一会被 Vivado 判成 LUT 实现，
  //   见 tess_axil.sv 同处注释）。6 × 32 bit × 16,384 深 → 96 块 RAMB36（probe4 实测）。
  logic [31:0] wq0, wq1, wq2, wq3, wq4, wq5;
  logic [1:0]  wsel_r;
  always_ff @(posedge sys_clk) begin
    wq0    <= wm0[waddr[13:0]];
    wq1    <= wm1[waddr[13:0]];
    wq2    <= wm2[waddr[13:0]];
    wq3    <= wm3[waddr[13:0]];
    wq4    <= wm4[waddr[13:0]];
    wq5    <= wm5[waddr[13:0]];
    wsel_r <= waddr[15:14];
  end
  assign wdata_r = (wsel_r == 2'd0) ? {wq1, wq0} :
                   (wsel_r == 2'd1) ? {wq3, wq2} : {wq5, wq4};
  assign wdata = wdata_r;
  // γ ROM：7-bit 地址（GRAM_W=128 字）、1 拍读，给 sched
  always_ff @(posedge sys_clk) gq <= gram[gaddr];
  assign gdata = gq;

  always_ff @(posedge sys_clk) ardata_r <= {am_b7[araddr],am_b6[araddr],am_b5[araddr],am_b4[araddr],am_b3[araddr],am_b2[araddr],am_b1[araddr],am_b0[araddr]};
  assign ardata = ardata_r;

  always_ff @(posedge sys_clk) begin
    if (wr_en) begin
      if (wrsel[0]) am_b0[wraddr] <= wrdata[7:0];
      if (wrsel[1]) am_b1[wraddr] <= wrdata[15:8];
      if (wrsel[2]) am_b2[wraddr] <= wrdata[23:16];
      if (wrsel[3]) am_b3[wraddr] <= wrdata[31:24];
      if (wrsel[4]) am_b4[wraddr] <= wrdata[39:32];
      if (wrsel[5]) am_b5[wraddr] <= wrdata[47:40];
      if (wrsel[6]) am_b6[wraddr] <= wrdata[55:48];
      if (wrsel[7]) am_b7[wraddr] <= wrdata[63:56];
    end
  end

  always_ff @(posedge sys_clk) cdata     <= cos_rom[caddr];
  always_ff @(posedge sys_clk) sdata     <= sin_rom[saddr];
  always_ff @(posedge sys_clk) silu_data <= silu_rom[silu_addr];
  assign pdata = prompt_rom[paddr];

  sched u_sched (
    .clk(sys_clk), .rst_n(rst_n), .start(start_pulse),
    .n_prompt(NP7), .n_gen(NGEN8),
    .tok_ready(1'b1),
    .busy(busy), .done(done), .token_out(token_out), .token_valid(token_valid),
    .waddr(waddr), .wdata(wdata),
    .gaddr(gaddr), .gdata(gdata),
    .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrdata(wrdata), .wrsel(wrsel), .wr_en(wr_en),
    .caddr(caddr), .cdata(cdata), .saddr(saddr), .sdata(sdata),
    .silu_addr(silu_addr), .silu_data(silu_data),
    .paddr(paddr), .pdata(pdata),
    .lg_we(), .lg_addr(), .lg_data(),
    .perf_cycle(perf_cycle), .perf_wbytes(perf_wbytes), .perf_macs(perf_macs)
  );

  // ------------------------------------------------------------ 字符写入器
  // 写口仲裁：token 字符 > 周期计数刷新 > 表头
  localparam logic [8*16-1:0] HDR = "TESSERA-440K    ";
  localparam logic [8*4-1:0]  L_CYC = "CYC=";
  localparam logic [8*4-1:0]  L_DONE = "DONE";

  function automatic logic [7:0] f_hex(input logic [3:0] v);
    case (v)
      4'd0: return "0"; 4'd1: return "1"; 4'd2: return "2"; 4'd3: return "3";
      4'd4: return "4"; 4'd5: return "5"; 4'd6: return "6"; 4'd7: return "7";
      4'd8: return "8"; 4'd9: return "9"; 4'd10: return "A"; 4'd11: return "B";
      4'd12: return "C"; 4'd13: return "D"; 4'd14: return "E";
      default: return "F";
    endcase
  endfunction

  logic        cw_en;
  logic [11:0] cw_addr;
  logic [7:0]  cw_data;

  // token 缓冲：token_valid 拍锁存 9-bit token id；detok 逐字节解码后同时进 LCD 与 UART
  logic        tok_pend;
  logic [8:0]  tok_tok;
  logic [6:0]  tcol;
  logic [4:0]  trow;
  logic        hdr_done;
  logic [4:0]  hi;
  logic        ref_req;
  logic [19:0] ref_cnt;
  logic [31:0] ref_val;
  logic [3:0]  ri;
  logic        done_pend;
  logic [1:0]  di;

  // UART 发送（token 文本经 detok 解码后先压缓冲再逐字节发；BPE token 最长 7 字节）
  logic        tx_pend;
  logic [7:0]  tx_ch;
  logic        tx_busy;
  logic        tx_start;
  logic [7:0]  tx_buf [0:7];
  logic [3:0]  tx_n, tx_i;
  logic [7:0]  rx_data;
  logic        rx_done, rx_busy;

  localparam logic [2:0] W_IDLE = 3'd0, W_HDR = 3'd1, W_REF = 3'd2,
                         W_TOK_REQ = 3'd3, W_TOK = 3'd4, W_TX = 3'd5;
  logic [2:0] wst;

  // ---- detokenizer：token → 文本字节（逐字节 1 拍）----
  logic        dt_start;
  logic [7:0]  dt_byte;
  logic        dt_valid, dt_busy;
  // 文本映射保持 v20：可打印(0x20..0x7E)原样，其余（含 0x0A）→ '.'（tess_top 不做换行）
  wire [7:0]   dt_ch = (dt_byte >= 8'h20 && dt_byte <= 8'h7E) ? dt_byte : 8'h2E;

  assign dt_start = (wst == W_TOK_REQ) && !dt_busy;

  tok_detok u_detok (
    .clk(sys_clk), .rst_n(rst_n),
    .start(dt_start), .tok(tok_tok),
    .out_byte(dt_byte), .out_valid(dt_valid), .busy(dt_busy), .done()
  );

  assign tx_start = tx_pend & ~tx_busy;

  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      cw_en <= 1'b0; cw_addr <= '0; cw_data <= '0;
      tok_pend <= 1'b0; tok_tok <= 9'd0;
      tcol <= 7'd0; trow <= 5'd1;
      hdr_done <= 1'b0; hi <= '0;
      ref_req <= 1'b0; ref_cnt <= '0; ref_val <= '0; ri <= '0;
      done_pend <= 1'b0; di <= '0;
      tx_pend <= 1'b0; tx_ch <= 8'h00; tx_n <= 4'd0; tx_i <= 4'd0;
      wst <= W_IDLE;
    end else begin
      cw_en <= 1'b0;

      // 刷新节拍：每 2^20 拍（~21 ms）刷一次 cycle 计数
      if (ref_cnt == 20'hFFFFF) begin
        ref_cnt <= '0;
        if (hdr_done) ref_req <= 1'b1;
      end else begin
        ref_cnt <= ref_cnt + 20'd1;
      end

      if (done) done_pend <= 1'b1;

      case (wst)
        W_IDLE: begin
          if (tok_pend)                 wst <= W_TOK_REQ;
          else if (!hdr_done)           wst <= W_HDR;
          else if (ref_req) begin
            ref_val <= perf_cycle; ri <= '0; wst <= W_REF;
          end
        end
        W_HDR: begin
          cw_en   <= 1'b1;
          cw_addr <= {7'd0, hi};
          cw_data <= HDR[(15 - hi) * 8 +: 8];
          hi      <= hi + 1'b1;
          if (hi == 5'd15) begin hdr_done <= 1'b1; wst <= W_IDLE; end
          else wst <= W_IDLE;
        end
        W_REF: begin
          cw_en   <= 1'b1;
          cw_addr <= 12'd64 + {8'd0, ri};
          if (ri < 4'd4) cw_data <= L_CYC[(3 - ri) * 8 +: 8];
          else           cw_data <= f_hex(ref_val[(11 - ri) * 4 +: 4]);  // 高→低 8 位十六进制
          ri <= ri + 1'b1;
          if (ri == 4'd11) begin ref_req <= 1'b0; wst <= W_IDLE; end
          else wst <= W_IDLE;
        end
        W_TOK_REQ: begin
          // 启动 detok（dt_start 在 !dt_busy 这一拍为高，本拍离开）
          if (!dt_busy) begin
            tok_pend <= 1'b0;
            wst      <= W_TOK;
          end
        end
        W_TOK: begin
          // 每个 dt_valid 出一字节：写 LCD + 压入 UART 缓冲（≤7 字节）
          if (dt_valid) begin
            cw_en   <= 1'b1;
            cw_addr <= trow * 12'd100 + {5'd0, tcol};
            cw_data <= dt_ch;
            tx_buf[tx_n[2:0]] <= dt_ch;
            tx_n   <= tx_n + 4'd1;
            if (tcol == 7'd99) begin
              tcol <= 7'd0;
              trow <= (trow == 5'd29) ? 5'd1 : trow + 1'b1;
            end else tcol <= tcol + 7'd1;
          end
          if (!dt_busy) begin
            tx_i <= 4'd0;
            wst  <= (tx_n != 4'd0) ? W_TX : W_IDLE;
          end
        end
        W_TX: begin
          // 逐字节启动 uart_tx；tx_start 由 uart 采样后撤 tx_pend
          if (!tx_pend && !tx_busy && (tx_i < tx_n)) begin
            tx_ch   <= tx_buf[tx_i[2:0]];
            tx_pend <= 1'b1;
            tx_i    <= tx_i + 4'd1;
          end
          if (tx_start) tx_pend <= 1'b0;
          if (!tx_pend && (tx_i == tx_n) && !tx_busy) wst <= W_IDLE;
        end
        default: wst <= W_IDLE;
      endcase

      // token_valid 锁存（放最后：与状态机同拍时以新 token 为准；正常推理 token 间隔很大）
      if (token_valid) begin
        tok_pend <= 1'b1;
        tok_tok  <= token_out;
      end

      // done 提示：第 3 行写 "DONE"（占用 4 拍，与 token/刷新共用写口）
      if (done_pend && wst == W_IDLE && !tok_pend && di < 4'd4) begin
        cw_en   <= 1'b1;
        cw_addr <= 12'd200 + {8'd0, di};      // 第 3 行（20*... ）→ 行 2 列 di
        cw_data <= L_DONE[(3 - di) * 8 +: 8];
        di <= di + 1'b1;
        if (di == 4'd3) done_pend <= 1'b0;
      end
    end
  end
  // 行 2 的起始地址 = 2*100 = 200

  // ------------------------------------------------------------ LCD
  logic [11:0] chr_addr;
  logic [7:0]  chr_data;

  lcd_text u_lcd (
    .clk(sys_clk), .rst_n(rst_n),
    .wr_en(cw_en), .wr_addr(cw_addr), .wr_data(cw_data),
    .chr_addr(chr_addr), .chr_data(chr_data),
    .cursor_x(7'd0), .cursor_y(5'd0),
    .lcd_rgb(lcd_rgb), .lcd_de(lcd_de), .lcd_hs(lcd_hs), .lcd_vs(lcd_vs),
    .lcd_clk(lcd_clk), .lcd_bl(lcd_bl), .lcd_rst(lcd_rst)
  );

  // ------------------------------------------------------------ 串口
  // tx_pend/tx_ch/tx_buf 的驱动在字符写入器的状态机里（W_TOK / W_TX），见上。
  uart_tx u_tx (
    .clk(sys_clk), .rst_n(rst_n), .tx_start(tx_start), .tx_data(tx_ch),
    .tx(uart_tx), .tx_busy(tx_busy)
  );

  uart_rx u_rx (
    .clk(sys_clk), .rst_n(rst_n), .rx(uart_rx),
    .rx_data(rx_data), .rx_done(rx_done), .rx_busy(rx_busy)
  );
endmodule
