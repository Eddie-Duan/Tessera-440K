`timescale 1ns/1ps
// ============================================================================
//  tess_axil.sv —— Tessera-440K 的 "PS 可编程" 实现（AXI4-Lite 从机 + LCD）
//  模块名：tess_axil_core（对外的 tess_axil 是 rtl/tess_axil.v 里的 Verilog 薄壳，
//  因为 Vivado 2020.2 的 create_bd_cell -type module -reference 不收 SV 顶层文件）
//
//  与 tess_top 的关系：
//    * 计算通路一行不改：sched / gemm_row / norm_pow2 / softmax_row / rope /
//      lcd_text 全部原样例化，tess_top 也保持原样（仿真仍用 tess_pkg 那套）。
//    * 外围改由 PS 控制：
//        - 时钟/复位来自 PS（FCLK_CLK0 = 50 MHz、proc_sys_reset）
//        - 不再上电自动 start，改成 AXI 写 CTRL.start 触发一次 prefill
//        - prompt 从 ROM 变成 32×8 的 BRAM，PS 逐字节写入
//        - 生成的 token 进 16 深 FIFO，等 PS 读 TOKEN（不再直接推串口）
//        - LCD 的 100×30 字符缓冲开成 AXI 线性写窗口 LCDTXT，PS 自己画屏
//
//  寄存器映射（32 位地址 / 32 位数据，字节偏移）：
//    0x00 CTRL    bit0=start（写 1 触发一次 prefill）；bit1=soft_reset（写 1）
//    0x04 NP      prompt 长度（1..32）
//    0x08 PROMPT  写：低 8 位是一个 prompt 字节，内部指针自增；
//                 写 0x100 清零指针；读：当前指针
//    0x0C STATUS  bit0=busy；bit1=done
//    0x10 TOKEN   读：弹出 FIFO 头（低 8 位）；FIFO 空时 bit8=1
//    0x14 CYCLES  最近一次推理周期数低 16 位
//    0x18 CYCLES  最近一次推理周期数高 16 位
//    0x40..0xC7F  LCDTXT 写：字符写进 LCD 线性字符缓冲（0x40 → 行 0 列 0）
//                 窗口 = 3072 B（>= 100×30 = 3000），偏移按 3000 取模回卷；
//                 0xC80..0xFFF 等未映射偏移一律"读回 0 / 写忽略"，但必须回 bvalid/rvalid
//
//  CDC 说明：AXI 侧与 PL 同属 sys_clk（同一块 FCLK_CLK0 = 50 MHz），
//            所以全部寄存器都在一个时钟域里，不需要同步器；PS 侧 AXI 时序
//            由 M_AXI_GP0 → axi_interconnect 在同一个时钟上完成。
// ============================================================================
`include "tess_pkg.svh"
`include "params.svh"

module tess_axil_core #(
  parameter int NGEN = 16        // 每次推理产生的 token 总数（含 prefill 末位 argmax）
) (
  // ---- 时钟 / 复位（来自 PS）----
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 sys_clk CLK" *)
  (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME sys_clk, ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET rst_n, FREQ_HZ 50000000, PHASE 0.000" *)
  input  logic        sys_clk,
  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
  (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME rst_n, POLARITY ACTIVE_LOW" *)
  input  logic        rst_n,

  // ---- AXI4-Lite 从机 ----
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR" *)
  input  logic [31:0] s_axi_awaddr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWPROT" *)
  input  logic [2:0]  s_axi_awprot,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWVALID" *)
  input  logic        s_axi_awvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWREADY" *)
  output logic        s_axi_awready,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WDATA" *)
  input  logic [31:0] s_axi_wdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WSTRB" *)
  input  logic [3:0]  s_axi_wstrb,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WVALID" *)
  input  logic        s_axi_wvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WREADY" *)
  output logic        s_axi_wready,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BRESP" *)
  output logic [1:0]  s_axi_bresp,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BVALID" *)
  output logic        s_axi_bvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BREADY" *)
  input  logic        s_axi_bready,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARADDR" *)
  input  logic [31:0] s_axi_araddr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARPROT" *)
  input  logic [2:0]  s_axi_arprot,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARVALID" *)
  input  logic        s_axi_arvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARREADY" *)
  output logic        s_axi_arready,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RDATA" *)
  output logic [31:0] s_axi_rdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RRESP" *)
  output logic [1:0]  s_axi_rresp,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RVALID" *)
  output logic        s_axi_rvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RREADY" *)
  input  logic        s_axi_rready,

  // ---- LCD（ZYNQ MicroSYS V1.3 / 4.3" 800×480）----
  output logic [23:0] lcd_rgb,
  output logic        lcd_de,
  output logic        lcd_hs,
  output logic        lcd_vs,
  output logic        lcd_clk,
  output logic        lcd_bl,
  output logic        lcd_rst
);
  // ============================================================ 软复位
  logic        sw_rst_req;
  logic [5:0]  sw_rst_cnt;
  logic        app_rst_n;

  // ============================================================ AXI 写通道
  logic        aw_done, w_done;
  logic [31:0] aw_addr_r, w_data_r;
  logic [3:0]  w_strb_r;

  assign s_axi_awready = ~aw_done;
  assign s_axi_wready  = ~w_done;

  wire wr_fire = aw_done & w_done;          // 单拍：两路都到齐，执行写入

  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      aw_done <= 1'b0; w_done <= 1'b0;
      aw_addr_r <= 32'd0; w_data_r <= 32'd0; w_strb_r <= 4'd0;
    end else begin
      if (s_axi_awvalid && s_axi_awready) begin
        aw_addr_r <= s_axi_awaddr;
        aw_done   <= 1'b1;
      end
      if (s_axi_wvalid && s_axi_wready) begin
        w_data_r <= s_axi_wdata;
        w_strb_r <= s_axi_wstrb;
        w_done   <= 1'b1;
      end
      if (wr_fire) begin
        aw_done <= 1'b0;
        w_done  <= 1'b0;
      end
    end
  end

  // 写响应：**每个写事务恰好一个 bvalid**。
  // PS 的 Xil_Out32 是背靠背的写，后一笔 wr_fire 完全可能落在前一笔 B 还没被
  // 接收的时候。若只用一个 bvalid 标志，后一笔的响应会被"合并"掉，主设备就永远
  // 等不到那个 B —— 总线表现为挂死（CTRL=0、PC 不动）。这里用 pending 计数排队：
  //   * 有 B 未接收时再来一笔 → pending++
  //   * B 被接收，若 pending>0 → pending--（bvalid 保持 1），否则撤销 bvalid
  //   * 同拍"来一笔 + 收一笔" → bvalid 保持 1，pending 不变
  logic [3:0] b_pend;
  wire        b_fire = s_axi_bvalid & s_axi_bready;

  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      s_axi_bvalid <= 1'b0;
      s_axi_bresp  <= 2'b00;
      b_pend       <= 4'd0;
    end else begin
      case ({wr_fire, b_fire})
        2'b10: begin
          if (s_axi_bvalid) begin
            if (b_pend != 4'hF) b_pend <= b_pend + 4'd1;   // 饱和，不丢不绕回
          end else begin
            s_axi_bvalid <= 1'b1;
          end
        end
        2'b01: begin
          if (b_pend != 4'd0) b_pend       <= b_pend - 4'd1;
          else                s_axi_bvalid <= 1'b0;
        end
        default: begin end       // 2'b00 无事件；2'b11 一来一往，bvalid 保持
      endcase
    end
  end

  // ============================================================ AXI 读通道
  logic        ar_done;
  logic [31:0] rdata_r;
  logic [31:0] rd_data;
  logic        tok_pop;

  assign s_axi_arready = ~ar_done;
  assign s_axi_rvalid  = ar_done;
  assign s_axi_rdata   = rdata_r;
  assign s_axi_rresp   = 2'b00;

  wire ar_fire = s_axi_arvalid & s_axi_arready;

  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      ar_done <= 1'b0;
      rdata_r <= 32'd0;
    end else begin
      if (ar_fire)                         rdata_r <= rd_data;
      if (ar_fire)                         ar_done <= 1'b1;
      else if (ar_done && s_axi_rready)    ar_done <= 1'b0;
    end
  end

  // ============================================================ 存储（与 tess_top 同构）
  localparam int WW = 28736;      // wmem 字数
  localparam int AW = 7680;       // amem 字数

  (* rom_style = "block" *) logic [63:0] wmem   [0:WW-1];
  logic [7:0] am_b0[0:AW-1], am_b1[0:AW-1], am_b2[0:AW-1], am_b3[0:AW-1];
  logic [7:0] am_b4[0:AW-1], am_b5[0:AW-1], am_b6[0:AW-1], am_b7[0:AW-1];

  (* rom_style = "block" *) logic [63:0] cos_rom[0:255];
  (* rom_style = "block" *) logic [63:0] sin_rom[0:255];
  (* rom_style = "block" *) logic [63:0] silu_rom[0:31];

  // prompt：32×8 的 BRAM（PS 写，sched 组合读；32 字节走 LUTRAM 很便宜）
  (* ram_style = "distributed" *) logic [7:0] prompt_ram [0:31];

  initial begin
    `ifndef NO_ROM
    $readmemh("mem/hex/w.mem", wmem);
    $readmemh("mem/hex/rope_cos.mem", cos_rom);
    $readmemh("mem/hex/rope_sin.mem", sin_rom);
    $readmemh("mem/hex/silu_lut.mem", silu_rom);
    `endif
    for (int i = 0; i < 32; i++) prompt_ram[i] = 8'h00;
  end

  // ============================================================ sched
  logic        busy, done, token_valid;
  logic [8:0]  token_out;
  logic [15:0] waddr;
  logic [63:0] wdata, wdata_r;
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

  always_ff @(posedge sys_clk) wdata_r <= wmem[waddr];
  assign wdata = wdata_r;

  always_ff @(posedge sys_clk) ardata_r <= {am_b7[araddr],am_b6[araddr],am_b5[araddr],am_b4[araddr],
                                            am_b3[araddr],am_b2[araddr],am_b1[araddr],am_b0[araddr]};
  assign ardata = ardata_r;

  always_ff @(posedge sys_clk) begin
    if (wr_en && app_rst_n) begin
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
  assign pdata = {1'b0, prompt_ram[paddr[4:0]]};

  // ============================================================ 寄存器
  logic [7:0]  np_reg;              // prompt 长度
  logic [4:0]  prompt_ptr;          // 写指针
  logic [31:0] ctrl_shadow;
  logic        done_sticky;
  logic        sched_start;

  // ---- FIFO（深度 16，9 位无效：只存低 8 位字符）----
  localparam int FD = 16;
  logic [7:0]  fifo_mem [0:FD-1];
  logic [4:0]  fifo_cnt;            // 0..16
  logic [3:0]  fifo_wp, fifo_rp;
  wire         fifo_full  = (fifo_cnt == 5'd16);
  wire         fifo_empty = (fifo_cnt == 5'd0);
  wire         tok_push   = token_valid & ~fifo_full;
  wire [7:0]   tok_head   = fifo_mem[fifo_rp];

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      fifo_cnt <= 5'd0; fifo_wp <= 4'd0; fifo_rp <= 4'd0;
    end else begin
      if (tok_push) begin
        fifo_mem[fifo_wp] <= token_out[7:0];
        fifo_wp <= fifo_wp + 4'd1;
      end
      if (tok_pop && !fifo_empty) fifo_rp <= fifo_rp + 4'd1;
      case ({tok_push, (tok_pop && !fifo_empty)})
        2'b10:   fifo_cnt <= fifo_cnt + 5'd1;
        2'b01:   fifo_cnt <= fifo_cnt - 5'd1;
        default: fifo_cnt <= fifo_cnt;
      endcase
    end
  end

  // ---- 控制寄存器写入 ----
  wire [11:0] wa        = aw_addr_r[11:0];
  wire [11:0] ra        = s_axi_araddr[11:0];
  wire        wr_is_ctrl  = (wa == 12'h000);
  wire        wr_is_np    = (wa == 12'h004);
  wire        wr_is_pr    = (wa == 12'h008);
  // LCDTXT 窗口：0x40..0xC7F = 3072 B（字符缓冲 100×30 = 3000 B）。
  // 窗口内任何偏移都算 LCD 写；0xC80..0xFFF 未映射，走 default 分支
  // （写忽略，但 bvalid 照常返回，不能挂总线）。
  wire        wr_is_lcd   = (wa >= 12'h040) && (wa <= 12'hC7F);
  wire        axi_lcd_wr  = wr_fire && wr_is_lcd && w_strb_r[0];

  wire start_fire = wr_fire && wr_is_ctrl && w_data_r[0] && !busy;
  assign sched_start = start_fire;

  // 软件复位脉冲发生器：只在硬复位下清零，不受 app_rst_n 反向影响（避免自锁）
  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      sw_rst_req <= 1'b0;
      sw_rst_cnt <= 6'd0;
    end else begin
      if (sw_rst_req) begin
        if (sw_rst_cnt == 6'd0) sw_rst_req <= 1'b0;
        else                    sw_rst_cnt <= sw_rst_cnt - 6'd1;
      end
      if (wr_fire && wr_is_ctrl && w_data_r[1]) begin
        sw_rst_req <= 1'b1;
        sw_rst_cnt <= 6'd32;
      end
    end
  end

  assign app_rst_n = rst_n & ~sw_rst_req;

  // ---- PROMPT 写口（独立于 NP/CTRL 寄存器，也不受 PL 显示逻辑影响）--------
  // PS 侧是 posted write：连写 6 个字节时 AWVALID/WVALID 一直拉高、也不等 BRESP，
  // 所以这三条必须在 RTL 里同时成立（tb_axil 10a/10b/10c 场景守着）：
  //   1. 每写一次 PROMPT，指针 +1，到 31 后回卷到 0（0..31 循环，不能停在 31）；
  //   2. 写 0x100 / 软复位只清指针，不动已写入的字节；
  //   3. 写 NP / CTRL.start 只触发 PL 重画第 1 行，绝不碰指针或 prompt_ram；
  //      显示侧对 prompt_ram 是异步读（不占写口），所以 PS 写字节和 PL 画屏
  //      不会互相阻塞，显示最多滞后一个字符的绘制节拍。
  // 这里把 PROMPT 的写使能/指针/存储器单独拆出来，避免和 NP/CTRL/done 那组
  // 寄存器挤在同一个 always_ff 里（v2 的显示逻辑就挂在那组寄存器上）。
  wire [4:0] prompt_ptr_next = (prompt_ptr == 5'd31) ? 5'd0 : (prompt_ptr + 5'd1);
  wire       prompt_wr_fire  = wr_fire && wr_is_pr;
  wire       prompt_clr_fire = prompt_wr_fire && (w_data_r[8:0] == 9'h100);
  wire       prompt_byte_wr  = prompt_wr_fire && !prompt_clr_fire;

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      prompt_ptr <= 5'd0;
    end else if (prompt_clr_fire) begin
      prompt_ptr <= 5'd0;                       // 写 0x100：指针归零
    end else if (prompt_byte_wr) begin
      prompt_ptr <= prompt_ptr_next;            // 0..31 回卷
    end
  end

  // prompt_ram 的写口不放进任何带复位的 always_ff，Vivado 才能稳定推断出
  // 分布式 RAM（32x8 -> RAM32M），而不是被"寄存器 + 异步复位"实现掉。
  always_ff @(posedge sys_clk) begin
    if (app_rst_n && prompt_byte_wr) prompt_ram[prompt_ptr] <= w_data_r[7:0];
  end

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      np_reg      <= 8'd8;
      done_sticky <= 1'b0;
      ctrl_shadow <= 32'd0;
    end else begin
      if (wr_fire && wr_is_ctrl) ctrl_shadow <= w_data_r;
      if (start_fire)            done_sticky <= 1'b0;
      if (wr_fire && wr_is_np) begin
        if (w_data_r[7:0] == 8'd0)      np_reg <= 8'd1;
        else if (w_data_r[7:0] > 8'd32) np_reg <= 8'd32;
        else                            np_reg <= w_data_r[7:0];
      end
      if (done) done_sticky <= 1'b1;
    end
  end

  // ---- 读多路 ----
  always_comb begin
    rd_data = 32'h0000_0000;
    tok_pop = 1'b0;
    case (ra)
      12'h000: rd_data = ctrl_shadow;
      12'h004: rd_data = {24'd0, np_reg};
      12'h008: rd_data = {27'd0, prompt_ptr};
      12'h00C: rd_data = {30'd0, done_sticky, busy};
      12'h010: begin
        rd_data = {23'd0, fifo_empty, tok_head};
        tok_pop = ar_fire & ~fifo_empty;
      end
      12'h014: rd_data = {16'd0, perf_cycle[15:0]};
      12'h018: rd_data = {16'd0, perf_cycle[31:16]};
      default: rd_data = 32'h0000_0000;
    endcase
  end

  // ============================================================ sched 例化
  sched u_sched (
    .clk(sys_clk), .rst_n(app_rst_n), .start(sched_start),
    .n_prompt(np_reg[6:0]), .n_gen(NGEN[7:0]),
    .busy(busy), .done(done), .token_out(token_out), .token_valid(token_valid),
    .waddr(waddr), .wdata(wdata),
    .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrdata(wrdata), .wrsel(wrsel), .wr_en(wr_en),
    .caddr(caddr), .cdata(cdata), .saddr(saddr), .sdata(sdata),
    .silu_addr(silu_addr), .silu_data(silu_data),
    .paddr(paddr), .pdata(pdata),
    .lg_we(), .lg_addr(), .lg_data(),
    .perf_cycle(perf_cycle), .perf_wbytes(perf_wbytes), .perf_macs(perf_macs)
  );

  // ============================================================ LCD 写口仲裁
  // 复位释放后先写 12 个字符的表头（PS 之后可以随便覆盖），
  // 之后 AXI 的 LCDTXT 写独占写口。
  localparam logic [8*12-1:0] HDR = "TESSERA-440K";
  logic [3:0] hdr_i;
  wire hdr_wr = (hdr_i != 4'd12) && !axi_lcd_wr;

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) hdr_i <= 4'd0;
    else if (hdr_wr) hdr_i <= hdr_i + 4'd1;
  end

  logic        lcd_wr_en;
  logic [11:0] lcd_wr_addr;
  logic [7:0]  lcd_wr_data;

  // 线性字符地址按 3000 取模（窗口最大偏移 0xC3F = 3135 < 2*3000，一次条件减即可）。
  // 这样 +3000..+3135 回卷到 0..135，越界写也不会写到缓冲外、更不会让总线挂住。
  wire [12:0] lcd_off_raw = {1'b0, wa} - 13'h040;
  wire [12:0] lcd_off_wr  = (lcd_off_raw >= 13'd3000) ? (lcd_off_raw - 13'd3000)
                                                      : lcd_off_raw;

  always_comb begin
    if (axi_lcd_wr) begin
      lcd_wr_en   = 1'b1;
      lcd_wr_addr = lcd_off_wr[11:0];
      lcd_wr_data = w_data_r[7:0];
    end else if (hdr_i != 4'd12) begin
      lcd_wr_en   = 1'b1;
      lcd_wr_addr = {8'd0, hdr_i};
      lcd_wr_data = HDR[(11 - hdr_i) * 8 +: 8];
    end else begin
      lcd_wr_en   = 1'b0;
      lcd_wr_addr = 12'd0;
      lcd_wr_data = 8'h20;
    end
  end

  // ============================================================ LCD
  logic [11:0] chr_addr;
  logic [7:0]  chr_data;

  lcd_text u_lcd (
    .clk(sys_clk), .rst_n(app_rst_n),
    .wr_en(lcd_wr_en), .wr_addr(lcd_wr_addr), .wr_data(lcd_wr_data),
    .chr_addr(chr_addr), .chr_data(chr_data),
    .cursor_x(7'd0), .cursor_y(5'd0),
    .lcd_rgb(lcd_rgb), .lcd_de(lcd_de), .lcd_hs(lcd_hs), .lcd_vs(lcd_vs),
    .lcd_clk(lcd_clk), .lcd_bl(lcd_bl), .lcd_rst(lcd_rst)
  );

endmodule
