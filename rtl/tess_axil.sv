`timescale 1ns/1ps
// ============================================================================
//  tess_axil.sv —— Tessera-440K 的 "PS 可编程" 实现（AXI4-Lite 从机 + LCD）
//  模块名：tess_axil_core（对外的 tess_axil 是 rtl/tess_axil.v 里的 Verilog 薄壳，
//  因为 Vivado 2020.2 的 create_bd_cell -type module -reference 不收 SV 顶层文件）
//
//  与 tess_top 的关系：
//    * 计算通路一行不改：sched / gemm_row / norm_rms / softmax_row / rope /
//      lcd_text 全部原样例化，tess_top 也保持原样（仿真仍用 tess_pkg 那套）。
//    * 外围改由 PS 控制：
//        - 时钟/复位来自 PS（FCLK_CLK0：v32 及以前 50 MHz，v33 起 54.545 MHz（请求 55，PS7 PLL 反算 54.545456）；proc_sys_reset）
//        - 不再上电自动 start，改成 AXI 写 CTRL.start 触发一次 prefill
//        - prompt 从 ROM 变成 32×9 的 BRAM（v21 BPE：9-bit token id），PS 逐个 token 写入
//        - 生成的 token 进 16 深 9-bit FIFO，等 PS 读 TOKEN（不再直接推串口）
//        - LCD 文本改由 PL 自己写：PS 写 NP 时 PL 把 "> prompt" 画到第 1 行，
//          sched 每出一个 token，PL 把它的 ASCII 追加到第 2 行起。
//          v21 起 prompt/token 都经 tok_detok（mem/hex/detok.mem，512×64）解码成字节
//          逐拍写屏；AXI 的 LCDTXT 窗口保留为兼容（只写影子寄存器），PS 不再需要画屏。
//
//  寄存器映射（32 位地址 / 32 位数据，字节偏移）：
//    0x00 CTRL    bit0=start（写 1 触发一次 prefill）；bit1=soft_reset（写 1）
//    0x04 NP      prompt 长度（1..32）
//    0x08 PROMPT  写：低 9 位是一个 prompt token id（v21 BPE，0..511），内部指针自增
//                 （0..31 回卷）；写 0x200（w_data[9:0]==10'h200）清零指针（旧 0x100
//                 与 token 256 冲突，已作废）；读：当前指针。写 NP / CTRL.start 只触发
//                 PL 重画第 1 行，不会动这个指针，也不会清已写入的 token。
//    0x0C STATUS  bit0=busy；bit1=done
//    0x10 TOKEN   读：{22'd0, fifo_empty, tok_head[8:0]}——低 9 位是 token id（0..511），
//                 bit9=1 表示 FIFO 空；读即弹出 FIFO 头。
//    0x14 CYCLES  最近一次推理周期数低 16 位
//    0x18 CYCLES  最近一次推理周期数高 16 位
//    0x20 TOKCNT  v32：本次 start 以来已写入 TOKEN FIFO 的 token 数（16 位）
//    0x24 TOKDROP v32：FIFO 满导致丢弃的 token 数（反压后应恒 0；用于核对）
//    0x28 FIFOCNT v32：TOKEN FIFO 当前占用（0..16）
//    0x40..0xC7F  LCDTXT 写：**兼容保留**。现在只把字节写进内部影子寄存器
//                 （lcd_shadow_addr/data），不再写 lcd_text 的字符缓冲，写完立刻
//                 由 b_pend 队列回 bvalid；窗口 = 3072 B，偏移按 3000 取模回卷。
//                 读回恒 0。保留这一窗口的意义：旧固件若还在写 LCDTXT，不会再因
//                 这条细碎写路径把 PS 挂死。
//                 0xC80..0xFFF 等未映射偏移一律"读回 0 / 写忽略"，但必须回 bvalid/rvalid
//
//  CDC 说明：AXI 侧与 PL 同属 sys_clk（同一块 FCLK_CLK0：v32 及以前 50 MHz，v33 起 54.545 MHz），
//            所以全部寄存器都在一个时钟域里，不需要同步器；PS 侧 AXI 时序
//            由 M_AXI_GP0 → axi_interconnect 在同一个时钟上完成。
// ============================================================================
`include "tess_pkg.svh"
`include "params.svh"

// 片上抓取缓冲默认打开；要省资源可在综合/仿真时定义 TESS_DBG_OFF 关掉
// （关掉后 0x100/0x104 读回 0、写忽略，推理通路一行不变）。
`ifndef TESS_DBG_OFF
  `define TESS_DBG
`endif

module tess_axil_core #(
  parameter int NGEN = 48        // 每次推理产生的 token 总数（含 prefill 末位 argmax）
                                 // 16 → 48：训练语料加了 EOS(0x02)，app 读到 EOS 就停；
                                 // 48 是"没遇到 EOS 时的上限"，硬件支持到 128（TMAX）
) (
  // ---- 时钟 / 复位（来自 PS）----
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 sys_clk CLK" *)
  // v33（12/21 提频）：与 PS7 实际 FCLK0 = 54.545456 MHz 对齐（请求 55，PLL 反算 54.545456；50 MHz 时代为 50000000）
  (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME sys_clk, ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET rst_n, FREQ_HZ 54545456, PHASE 0.000" *)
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
  // 权重 ROM（v28 64-bit 权重口，docs/90 §23）：6 个 32-bit 数组（wm0..wm5，各 16,384 字），
  //   同址并行读 + 2 位组选择 mux 拼 64-bit 字/拍。64-bit 字 k = 0..49,151（k = 字节偏移>>3）：
  //   pair = k[15:14]（0..2）、off = k[13:0]；wdata = {wm[2p+1][off], wm[2p][off]}。
  // γ ROM：分布式 64 × 64-bit（γ 行 r=0..3：L0_G1/L0_G2/L1_G1/L1_G2，地址 r*16+q）
  // amem 分区常量（见下）：1024 + 2*NLAYER*TMAX*4 + TMAX*16 + 2*NPM*(FFN/8)；L4F104 → 8,000
  // amem 字数 = 1024 + 2*NLAYER*TMAX*4 + TMAX*16 + 2*NPM*(FFN/8)（= sched.AMAX）
  // L4F104: 8,000；L2F320: 7,680。分区常量同时给 TESS_DBG 只读窗口当基址。
  localparam int NPM_  = 32;
  localparam int KVB_  = 1024 + NLAYER * TMAX * 4;
  localparam int PB_   = KVB_ + NLAYER * TMAX * 4;
  localparam int HB_   = PB_  + TMAX * 16;
  localparam int GB_   = HB_  + NPM_ * (FFN / 8);
  localparam int AW    = GB_  + NPM_ * (FFN / 8);
  localparam logic [14:0] WIN_KVK = 15'd1024;
  localparam logic [14:0] WIN_KVV = KVB_;
  localparam logic [14:0] WIN_P   = PB_;
  localparam logic [14:0] WIN_H   = HB_;
  localparam logic [14:0] WIN_G   = GB_;

  (* rom_style = "block" *) logic [31:0] wm0 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm1 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm2 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm3 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm4 [0:16383];
  (* rom_style = "block" *) logic [31:0] wm5 [0:16383];
  (* rom_style = "distributed" *) logic [63:0] gram [0:GRAM_W-1];
  logic [7:0] am_b0[0:AW-1], am_b1[0:AW-1], am_b2[0:AW-1], am_b3[0:AW-1];
  logic [7:0] am_b4[0:AW-1], am_b5[0:AW-1], am_b6[0:AW-1], am_b7[0:AW-1];

  (* rom_style = "block" *) logic [63:0] cos_rom[0:255];
  (* rom_style = "block" *) logic [63:0] sin_rom[0:255];
  (* rom_style = "block" *) logic [63:0] silu_rom[0:31];

  // prompt：32×9 的 BRAM（PS 写，sched 组合读；32 个 9-bit token 走 LUTRAM 很便宜）
  (* ram_style = "distributed" *) logic [8:0] prompt_ram [0:31];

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
    `endif
    for (int i = 0; i < 32; i++) prompt_ram[i] = 9'h000;
  end

  // ============================================================ sched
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
  // logits 抽头（sched 本来就有这条调试输出口，之前悬空；TESS_DBG 抓取缓冲用它）
  logic        lg_we;
  logic [8:0]  lg_addr;
  logic signed [31:0] lg_data;

  // 1 拍读（v28）：6 个数组按 waddr[13:0] 同址读，输出端用寄存后的 2 位组选择位 mux 拼 64-bit：
  //   wdata_r = wsel_r==0 ? {wq1,wq0} : wsel_r==1 ? {wq3,wq2} : {wq5,wq4}。
  //   注意（v20 首跑踩坑）：每个数组必须单独写标准同步读模板（`wqN <= wmN[...]`，无复位），
  //   输出端再用寄存的选择位 mux；不要在地址表达式里直接多选一（会退化成 LUT 实现）。
  //   6 × 32 bit × 16,384 深 → 96 块 RAMB36（probe4 实测）。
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
  // γ ROM：7-bit 地址（GRAM_W=128 字）、1 拍读
  always_ff @(posedge sys_clk) gq <= gram[gaddr];
  assign gdata = gq;

`ifdef TESS_DBG
  // ---- 只读内存直读窗口：sched 在 IDLE 时借用它的读口，把 win_addr 的字锁存到 win_data ----
  logic [15:0] win_sel;                  // {region[3:0], offset[11:0]}
  // region 0=X 1=Q 2=KVK 3=KVV 4=P 5=H 6=G。全用常量区基址（与 layer 无关）：
  // IDLE 时 layer 停在末层（L4:3 / L2:1），若用 kkb_l/kvb_l 推导，KV/P/H/G 会漂到末层的 KV 槽。
  wire [14:0] win_base =
      (win_sel[15:12] == 4'd1) ? 15'd512 :   // Q（常量 QB）
      (win_sel[15:12] == 4'd2) ? WIN_KVK :   // KVK 基址 1024
      (win_sel[15:12] == 4'd3) ? WIN_KVV :   // KVV 基址 1024+NLAYER*TMAX*4
      (win_sel[15:12] == 4'd4) ? WIN_P   :   // P
      (win_sel[15:12] == 4'd5) ? WIN_H   :   // H
      (win_sel[15:12] == 4'd6) ? WIN_G   :   // G
                                 15'd0;     // X
  wire [14:0] win_addr = win_base + {3'd0, win_sel[11:0]};
  wire        win_idle = (u_sched.st == 4'd0);                   // S_IDLE
  wire [14:0] am_raddr = win_idle ? win_addr : araddr;
  logic [63:0] win_data;
`else
  wire [14:0] am_raddr = araddr;
`endif

  always_ff @(posedge sys_clk) ardata_r <= {am_b7[am_raddr],am_b6[am_raddr],am_b5[am_raddr],am_b4[am_raddr],
                                            am_b3[am_raddr],am_b2[am_raddr],am_b1[am_raddr],am_b0[am_raddr]};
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
  assign pdata = prompt_ram[paddr[4:0]];      // 9-bit token id（v21 BPE）

`ifdef TESS_DBG
  // 只读辅助（tb_axil 用）：按 64-bit 字索引读权重 ROM / 读 γ ROM。
  //   f_wmem(k)  ：64-bit 字地址 k = {pair[1:0], off[13:0]} → {wm[2p+1][off], wm[2p][off]}
  //   f_wmem64(e)：同 f_wmem（保留旧名，tb 兼容）
  function automatic logic [63:0] f_wmem(input logic [15:0] a);
    return (a[15:14] == 2'd0) ? {wm1[a[13:0]], wm0[a[13:0]]} :
           (a[15:14] == 2'd1) ? {wm3[a[13:0]], wm2[a[13:0]]} :
                                {wm5[a[13:0]], wm4[a[13:0]]};
  endfunction
  function automatic logic [63:0] f_wmem64(input logic [15:0] e);
    return f_wmem(e);
  endfunction
  function automatic logic [63:0] f_gram(input logic [6:0] a);
    return gram[a];
  endfunction
`endif


  // ============================================================ 寄存器
  logic [7:0]  np_reg;              // prompt 长度
  logic [4:0]  prompt_ptr;          // 写指针
  logic [31:0] ctrl_shadow;
  logic        done_sticky;
  logic        sched_start;
  // CTRL[2]=SAMPLE_EN（1=采样，0=贪心逐位不变）；CTRL[3]=SAMPLE_T2（1=温度2）
  wire sample_en = ctrl_shadow[2];
  wire sample_t2 = ctrl_shadow[3];

  // NP 钳位后的新值（写 NP 时既要更新 np_reg，也要触发 PL 重画 prompt）
  wire [7:0] np_new = (w_data_r[7:0] == 8'd0)  ? 8'd1  :
                      (w_data_r[7:0] >  8'd32) ? 8'd32 : w_data_r[7:0];

  // ---- FIFO（深度 16，9-bit token id；v21 BPE 0..511）----
  localparam int FD = 16;
  logic [8:0]  fifo_mem [0:FD-1];
  logic [4:0]  fifo_cnt;            // 0..16
  logic [3:0]  fifo_wp, fifo_rp;
  wire         fifo_full  = (fifo_cnt == 5'd16);
  wire         fifo_empty = (fifo_cnt == 5'd0);
  wire         tok_push   = token_valid & ~fifo_full;
  wire [8:0]   tok_head   = fifo_mem[fifo_rp];

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      fifo_cnt <= 5'd0; fifo_wp <= 4'd0; fifo_rp <= 4'd0;
    end else begin
      if (tok_push) begin
        fifo_mem[fifo_wp] <= token_out;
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
  // 调试抓取口（TESS_DBG）：0x100..0x1FF 保留给片上抓取缓冲，不再算 LCDTXT。
  // 0x100 写=槽位索引/读=buf[i]；0x104 读=条数+触发状态；窗口内其余偏移读 0、写忽略。
  wire        wr_is_dbg   = (wa >= 12'h100) && (wa <= 12'h1FF);
  // LCDTXT 窗口：0x40..0xC7F = 3072 B（字符缓冲 100×30 = 3000 B）。
  // 窗口内任何偏移都算 LCD 写；0xC80..0xFFF 未映射，走 default 分支
  // （写忽略，但 bvalid 照常返回，不能挂总线）。
  wire        wr_is_lcd   = (wa >= 12'h040) && (wa <= 12'hC7F) && !wr_is_dbg;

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
  //   2. 写 0x200 / 软复位只清指针，不动已写入的 token；
  //   3. 写 NP / CTRL.start 只触发 PL 重画第 1 行，绝不碰指针或 prompt_ram；
  //      显示侧对 prompt_ram 是异步读（不占写口），所以 PS 写字节和 PL 画屏
  //      不会互相阻塞，显示最多滞后一个字符的绘制节拍。
  // 这里把 PROMPT 的写使能/指针/存储器单独拆出来，避免和 NP/CTRL/done 那组
  // 寄存器挤在同一个 always_ff 里（v2 的显示逻辑就挂在那组寄存器上）。
  wire [4:0] prompt_ptr_next = (prompt_ptr == 5'd31) ? 5'd0 : (prompt_ptr + 5'd1);
  wire       prompt_wr_fire  = wr_fire && wr_is_pr;
  // v21：清指针写 0x200（w_data[9:0]==10'h200）；旧 0x100 与 token 256 冲突，作废
  wire       prompt_clr_fire = prompt_wr_fire && (w_data_r[9:0] == 10'h200);
  wire       prompt_byte_wr  = prompt_wr_fire && !prompt_clr_fire;

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      prompt_ptr <= 5'd0;
    end else if (prompt_clr_fire) begin
      prompt_ptr <= 5'd0;                       // 写 0x200：指针归零
    end else if (prompt_byte_wr) begin
      prompt_ptr <= prompt_ptr_next;            // 0..31 回卷
    end
  end

  // prompt_ram 的写口不放进任何带复位的 always_ff，Vivado 才能稳定推断出
  // 分布式 RAM（32x9 -> RAM32M 之类 LUTRAM），而不是被"寄存器 + 异步复位"实现掉。
  always_ff @(posedge sys_clk) begin
    if (app_rst_n && prompt_byte_wr) prompt_ram[prompt_ptr] <= w_data_r[8:0];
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
        np_reg <= np_new;                       // 只更新长度 + 触发重画，不动 prompt
      end
      if (done) done_sticky <= 1'b1;
    end
  end

  // v32：token 计数（每次 start 清零）——主机可核对：发出数 = 取走数 = n_gen。
  // 反压后（sched 只在 ~fifo_full 时发 token）TOKDROP 应恒 0。
  logic [15:0] tok_cnt, tok_drop_cnt;
  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      tok_cnt <= 16'd0; tok_drop_cnt <= 16'd0;
    end else if (start_fire) begin
      tok_cnt <= 16'd0; tok_drop_cnt <= 16'd0;
    end else begin
      if (tok_push)                 tok_cnt      <= tok_cnt + 16'd1;
      if (token_valid && fifo_full) tok_drop_cnt <= tok_drop_cnt + 16'd1;
    end
  end

  // ============================================================ 片上调试抓取缓冲（TESS_DBG）
`ifdef TESS_DBG
  // 目的：板上数值与 RTL 仿真不一致时，把**硬件内部真实数值**抓下来经 AXI 读回。
  //       抓的是同一份 RTL 自己的中间值，所以"板上抓取"与"同一份 RTL 的仿真抓取"
  //       逐条相同才是预期；不同则说明差异来自综合/比特流/上板环节（ROM 初值、时序、
  //       复位……），而不是 RTL 语义。没有用 Vivado ILA GUI 流程，纯 RTL + AXI 读回。
  //
  // AXI 用法（偏移见 docs/30_build.md §7.5）：
  //   写 0x100 = 槽位 i（0..63）            —— 只改读口索引，不影响抓取
  //   读 0x100 = dbg_buf[i]                 —— 纯组合读，不影响抓取
  //   读 0x104 = {16'd0, 已记录条数[7:0], 触发状态[7:0]}
  //     触发状态 bit0=窗口已打开(arm) bit1=抓满64条 bit2=被 STATUS.done 停
  //              bit3=本次复位后至少 start 过一次 bit4=队列溢出(丢条)
  //
  // 槽位表（64 × 32 位，LUTRAM）：
  //   0..15  ROM 读事务     {waddr[15:0], wdata_r[15:0]}（第一条 gemm 的前 16 拍；
  //                         v28 起 waddr 是 16 位 64-bit 字地址，首条 WQ 基址 0x2000；数据取 wdata[15:0]）
  //   16..23 emb 输出前 32 B  槽 16+2k = {b[4k+3..4k]}, 槽 17+2k = {b[4k+7..4k+4]}
  //   24..31 norm1 输出前 32 B，同上
  //   32..47 前 4 个 step 的 logits[0..3]：slot = 32 + 4*step + i
  //          {step[7:0], i[7:0], logit[15:0]}（step = 0..3；step 0 = prefill 后的第一个 token）
  //   48..55 step0（decode）的前 4 笔 KV 写，每笔占 2 槽（L2F320 v27 口径；L4F104 下 layer 占 2 位，
  //          槽 48 仍为 {10'd0, T[21:0]}、槽 49 为 ss，见 ev_k2）：
  //          槽 48+2k = {2'd0, layer, pos0[6:0], addr[14:0]}
  //          槽 49+2k = {24'd0, data[7:0]}
  //   56..63 生成的 token    {23'd0, token_out[8:0]}（token_valid 时；v21 9-bit token）
  localparam int DBG_D = 128;
  (* ram_style = "distributed" *) logic [31:0] dbg_buf [0:DBG_D-1];
  logic [5:0]  dbg_idx;            // 读口索引（写 0x100 设置）
  logic [5:0]  dbg_idx2;           // 第二窗口索引（写 0x108 设置，读槽 64..127）
  logic [7:0]  dbg_cnt;            // 已记录条数
  logic        dbg_arm;            // 抓取窗口打开
  logic        dbg_stopped;        // 被 sched done 停止
  logic        dbg_started;        // 本次复位后 start 过
  logic        dbg_ovf;            // 队列溢出（正常推理不会发生）
  wire         dbg_full   = (dbg_cnt == 8'd128);
  wire         dbg_freeze = dbg_full | dbg_stopped;
  wire         dbg_win    = dbg_arm & ~dbg_freeze & ~dbg_ovf;
  wire [7:0]   dbg_trig   = {3'd0, dbg_ovf, dbg_started, dbg_stopped, dbg_full, dbg_arm};

  always_ff @(posedge sys_clk) begin
    if (!rst_n)                                dbg_idx <= 6'd0;
    else if (wr_fire && wr_is_dbg && (wa == 12'h100)) dbg_idx <= w_data_r[5:0];
    else if (wr_fire && wr_is_dbg && (wa == 12'h108)) dbg_idx2 <= w_data_r[5:0];
  end
`endif

  // ============================================================ 只读内存直读窗口（TESS_DBG）
  // 目的：一次比特流就能整段 dump amem 任意区域，替代"每处都加固定槽位"。
  // 写 0x10C = {region[3:0], offset[11:0]}；读 0x10C = 该字低 32 位，读 0x110 = 高 32 位。
  // region：0=X 1=Q 2=KVK 3=KVV 4=P 5=H 6=G（基址用本地常量 WIN_*，与 sched 布局一致：
  //   KVK 1024 起 NLAYER*TMAX*4 字、KVV 紧随、P 2048 字、H/G 各 32×FFN/8 字；
  //   L4F104：KVK 1024..3071、KVV 3072..5119、P 5120..7167、H 7168..7583、G 7584..7999；
  //   L2F320：KVK 1024..2047、KVV 2048..3071、P 3072..5119、H 5120..6399、G 6400..7679）。
  // 只读：本窗口不写 amem、不改变任何状态。
`ifdef TESS_DBG
  // 窗口控制寄存器（写 0x10C）+ 数据锁存：AXI 只读 win_data，不再组合读 am_b*（否则会多推断
  // 一份 7680×64 的分布式 RAM，资源爆炸）。
  always_ff @(posedge sys_clk) begin
    if (!rst_n) win_sel <= 16'd0;
    else if (wr_fire && wr_is_dbg && (wa == 12'h10C)) win_sel <= w_data_r[15:0];
  end
  always_ff @(posedge sys_clk) begin
    if (!rst_n) win_data <= 64'd0;
    else if (win_idle) win_data <= ardata_r;   // ardata_r 已是 banks[win_addr]
  end
`endif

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
        rd_data = {22'd0, fifo_empty, tok_head};     // v21：bit9=空，[8:0]=9-bit token
        tok_pop = ar_fire & ~fifo_empty;
      end
      12'h014: rd_data = {16'd0, perf_cycle[15:0]};
      12'h018: rd_data = {16'd0, perf_cycle[31:16]};
      12'h020: rd_data = {16'd0, tok_cnt};
      12'h024: rd_data = {16'd0, tok_drop_cnt};
      12'h028: rd_data = {27'd0, fifo_cnt};
`ifdef TESS_DBG
      12'h100: rd_data = dbg_buf[dbg_idx];                  // 调试抓取缓冲读口
      12'h104: rd_data = {16'd0, dbg_cnt, dbg_trig};        // 条数 + 触发状态
      12'h108: rd_data = dbg_buf[7'd64 + {1'b0, dbg_idx2}]; // 第二窗口：槽 64..127
      12'h10C: rd_data = win_data[31:0];                      // 内存窗口：低 32 位
      12'h110: rd_data = win_data[63:32];                     // 内存窗口：高 32 位
`endif
      default: rd_data = 32'h0000_0000;
    endcase
  end

  // ============================================================ sched 例化
  sched u_sched (
    .clk(sys_clk), .rst_n(app_rst_n), .start(sched_start),
    .n_prompt(np_reg[6:0]), .n_gen(NGEN[7:0]),
    .sample_en(sample_en), .sample_t2(sample_t2),
    .tok_ready(~fifo_full),
    .busy(busy), .done(done), .token_out(token_out), .token_valid(token_valid),
    .waddr(waddr), .wdata(wdata),
    .gaddr(gaddr), .gdata(gdata),
    .araddr(araddr), .ardata(ardata),
    .wraddr(wraddr), .wrdata(wrdata), .wrsel(wrsel), .wr_en(wr_en),
    .caddr(caddr), .cdata(cdata), .saddr(saddr), .sdata(sdata),
    .silu_addr(silu_addr), .silu_data(silu_data),
    .paddr(paddr), .pdata(pdata),
    .lg_we(lg_we), .lg_addr(lg_addr), .lg_data(lg_data),
    .perf_cycle(perf_cycle), .perf_wbytes(perf_wbytes), .perf_macs(perf_macs)
  );

`ifdef TESS_DBG
  // ============================================================ 抓取引擎（TESS_DBG）
  // 只"看"不"改"：ROM/emb/norm1/logits/注意力分数全部从既有端口抽头，sched 内部只
  // 做只读层次引用（u_sched.st / .sel / .g_busy / .norm_wr_en / .norm_wrdata），
  // 不改变任何功能逻辑。
  //
  // 单一写口：所有事件先压进 8 深 × 37 位小队列，再逐拍写 dbg_buf 的唯一写口。
  // 这样 dbg_buf 能推断成 64×32 分布式 RAM（LUTRAM，约 32 个 LUT），不占 BRAM；
  // 同时天然避免多个事件同拍抢写口（队列 1 拍写 1 条，事件源最多 2/拍）。
  logic [4:0]  dbg_rom_n;      // 0..16
  logic [3:0]  dbg_emb_n;      // 0..8，每次 +2
  logic [3:0]  dbg_n1_n;       // 0..8，每次 +2
  logic [2:0]  lg_step;        // 第几个 logits 转储（0..3）
  logic        lg_step_started;
  logic [3:0]  dbg_tk_n;       // 0..8
  // KV 写口 tap：本层 K 区行首字，layer0 前 8 笔 -> 槽 64..71，非 0 层（L2: layer1；L4: layer1/2/3
  //   共用 kv_l1_n 前 8 笔，实际全落在 layer1）-> 槽 72..79
  logic [3:0]  kv_seq, kv_l0_n, kv_l1_n;
  logic [7:0]  cp2_n, ry_n;                    // Q_CP2 拷贝写字计数 / res_yb 读字计数
  logic [3:0]  xn1_n, xor_n, k2_n, av_n;       // 96/104/48/112 槽组的游标

  logic [15:0] dbg_waddr_d;    // wmem 读地址打一拍（16 位 64-bit 字地址）：wdata_r 比 waddr 晚一拍
  logic        dbg_rom_new_d;  // 上一拍检测到"权重 ROM 出现了新地址"
  logic [6:0]  dbg_st_d;       // sched 状态打一拍（做边沿检测）

  always_ff @(posedge sys_clk) begin
    dbg_waddr_d <= waddr;
    dbg_st_d    <= u_sched.st;
  end

  // ---- 事件 ----
  // ROM：第一条 gemm（Q_WQ / layer0）busy 期间，**每出现一个新地址**记一条（地址会
  //       保持两拍，所以按变化沿取样去重）。waddr/wdata_r 是 wmem 的"地址拍/数据拍"
  //       （数据晚一拍），记 {waddr_d, wdata_r[15:0]} 正好得到 {addr, wmem[addr]}。
  wire dbg_rom_new = dbg_win & (waddr != dbg_waddr_d) & u_sched.g_busy & (u_sched.sel == 4'd1);
  always_ff @(posedge sys_clk) dbg_rom_new_d <= dbg_rom_new;
  wire ev_rom = dbg_win & (dbg_rom_n < 5'd16) & dbg_rom_new_d;
  // emb：本次推理最早 4 笔"整 8 字节"amem 写，就是 emb 行 0 的前 4 个字（每次推理
  //      的第一条写通路）。只抓一次（emb_n>=8 关掉），后续 token 不再覆盖。
  wire ev_emb = dbg_win & (dbg_emb_n < 4'd8) & wr_en & (wrsel == 8'hFF);
  // norm1：本次推理最早 4 笔 norm 引擎写（norm 按行、字 0..15 顺序写），即 norm1 行 0。
  wire ev_n1  = dbg_win & (dbg_n1_n < 4'd8) & u_sched.norm_wr_en;
  // logits：每个 step 的转储从 lg_addr==0 开始，按 step 分组记前 4 个 step × 下标 0..3。
  // lg_step_cap：当拍是"新 step 的第 0 个 logit"时用下一个 step 号，避免把 step1 的
  // logit[0] 覆盖写回 slot 32。
  wire lg_new_step = lg_we & (lg_addr == 9'd0);
  wire [2:0] lg_step_cap = (lg_new_step && lg_step_started) ? (lg_step + 3'd1) : lg_step;
  wire ev_lg  = dbg_win & (lg_step_cap < 3'd4) & lg_we & (lg_addr < 9'd4);
  wire kv_k   = wr_en & (wraddr >= u_sched.kkb_l) & (wraddr < (u_sched.kkb_l + 15'd512)) & (wraddr[1:0] == 2'd0);
  wire ev_kv  = dbg_win & (dbg_rom_n >= 5'd16) & kv_k & (u_sched.layer ? (kv_l1_n < 4'd8) : (kv_l0_n < 4'd8));
  // 生成的 token：token_valid 单拍。
  wire ev_tk  = dbg_win & (dbg_tk_n < 4'd8) & token_valid;
  // ---- 第二批 tap（槽 96..127）：第一个非 0 层（layer1）输入 / layer0 输出 / layer0 K gemm 的 shn+acc ----
  wire ev_xn1 = dbg_win & (dbg_emb_n >= 4'd8) & u_sched.layer & u_sched.norm_wr_en & (xn1_n < 4'd8);
  wire ev_xor = dbg_win & (dbg_emb_n >= 4'd8) & ~u_sched.layer & wr_en & (wraddr < 15'd512) & (xor_n < 4'd8);
  // res_yb 读值（Q_R1 残差时 S_R3 状态的 ardata = H 区读出的 WO 输出；注意 S_R2 时 ardata 还是 X 的读值）
  // 第 0..7 字 = dims 0..63 -> 槽 112..127；第 8..15 字 = dims 64..127 -> 槽 80..95
  wire ry_wr  = ~u_sched.layer & (u_sched.seq == 5'd8) & (u_sched.st == 5'd19);
  wire ev_ry  = dbg_win & ry_wr & (ry_n < 8'd16);
  // layer0 norm2 的 T / ss（seq==Q_N2=9）：第 1、2 次 norm 写各抓一槽（48 / 49；v27：ksh→T 22-bit）
  wire ev_k2  = dbg_win & ~u_sched.layer & (u_sched.seq == 5'd9) & u_sched.norm_wr_en & (k2_n < 4'd2);

  // ---- 事件 -> (槽位, 数据) 队列 ----
  localparam int DQ = 8;
  logic [3:0]  dq_cnt;
  logic [2:0]  dq_wp, dq_rp;
  logic [6:0]  dq_slot [0:DQ-1];
  logic [31:0] dq_data [0:DQ-1];

  logic [2:0]  dq_pn;          // 本拍压入条数 0..3
  logic [6:0]  dq_ps [0:2];
  logic [31:0] dq_pd [0:2];

  wire         dq_pop  = (dq_cnt != 4'd0) & ~dbg_full;
  wire [3:0]   dq_used = dq_cnt - (dq_pop ? 4'd1 : 4'd0);

  always_comb begin
    dq_pn = 3'd0;
    dq_ps[0] = 6'd0; dq_ps[1] = 6'd0; dq_ps[2] = 6'd0;
    dq_pd[0] = 32'd0; dq_pd[1] = 32'd0; dq_pd[2] = 32'd0;
    // 成对的两组先占位（emb / norm1 各 2 条；两者时间上不重叠）
    if (ev_emb) begin
      dq_ps[0] = 6'd16 + {2'b0, dbg_emb_n};      dq_pd[0] = wrdata[31:0];
      dq_ps[1] = 6'd17 + {2'b0, dbg_emb_n};      dq_pd[1] = wrdata[63:32];
      dq_pn    = 3'd2;
    end else if (ev_n1) begin
      dq_ps[0] = 6'd24 + {2'b0, dbg_n1_n};       dq_pd[0] = u_sched.norm_wrdata[31:0];
      dq_ps[1] = 6'd25 + {2'b0, dbg_n1_n};       dq_pd[1] = u_sched.norm_wrdata[63:32];
      dq_pn    = 3'd2;
    end
    // 单条的事件按优先级排在后面（同一拍最多再压 1 条）
    if (ev_rom) begin
      dq_ps[dq_pn] = {1'b0, dbg_rom_n};
      dq_pd[dq_pn] = {dbg_waddr_d[15:0], wdata_r[15:0]};
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_lg) begin
      // 前 4 个 step 的 logits[0..3]：slot = 32 + 4*step + i，数据 {step, i, logit[15:0]}
      dq_ps[dq_pn] = 6'd32 + {1'b0, lg_step_cap, 2'b00} + {4'b0, lg_addr[1:0]};
      dq_pd[dq_pn] = {5'd0, lg_step_cap, lg_addr[7:0], lg_data[15:0]};
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_kv) begin
      dq_ps[dq_pn] = (u_sched.layer ? 7'd72 : 7'd64) + (u_sched.layer ? {3'b0, kv_l1_n} : {3'b0, kv_l0_n});
      // L4F104：layer 升为 2 位，记录格式改为 {seq[3:0], layer[1:0], st[2:0], waddr[14:0], data[7:0]} = 32 位
      // （L2F320 旧格式 {1'b0, seq, 1-bit layer, ...} 的 layer 在 bit26；tb_axil 解码同步更新）。
      dq_pd[dq_pn] = {kv_seq, u_sched.layer, u_sched.st[2:0], wraddr[14:0], wrdata[7:0]};
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_xn1) begin
      dq_ps[dq_pn] = 7'd96 + {4'b0, xn1_n};
      dq_pd[dq_pn] = u_sched.norm_wrdata[31:0];
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_xor) begin
      dq_ps[dq_pn] = 7'd104 + {4'b0, xor_n};
      dq_pd[dq_pn] = wrdata[31:0];
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_ry) begin
      dq_ps[dq_pn] = (ry_n < 8'd8) ? (7'd112 + {3'b0, ry_n[2:0], 1'b0}) : (7'd80 + {3'b0, ry_n[2:0], 1'b0});
      dq_pd[dq_pn] = ardata[31:0];
      dq_pn        = dq_pn + 3'd1;
      dq_ps[dq_pn] = (ry_n < 8'd8) ? (7'd113 + {3'b0, ry_n[2:0], 1'b0}) : (7'd81 + {3'b0, ry_n[2:0], 1'b0});
      dq_pd[dq_pn] = ardata[63:32];
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_k2) begin
      dq_ps[dq_pn] = (k2_n == 4'd0) ? 7'd48 : 7'd49;
      dq_pd[dq_pn] = (k2_n == 4'd0) ? {10'd0, u_sched.u_norm.T} : u_sched.u_norm.ss;
      dq_pn        = dq_pn + 3'd1;
    end else if (ev_tk) begin
      dq_ps[dq_pn] = 6'd56 + {2'b0, dbg_tk_n};
      dq_pd[dq_pn] = {23'd0, token_out};          // v21：完整 9-bit token（bits[8:0]）
      dq_pn        = dq_pn + 3'd1;
    end
  end

  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      dq_cnt <= 4'd0; dq_wp <= 3'd0; dq_rp <= 3'd0; dbg_ovf <= 1'b0;
    end else if (start_fire) begin
      dq_cnt <= 4'd0; dq_wp <= 3'd0; dq_rp <= 3'd0; dbg_ovf <= 1'b0;
    end else begin
      if (dq_pop) dq_rp <= dq_rp + 3'd1;
      dq_wp  <= dq_wp + dq_pn;
      dq_cnt <= dq_used + {1'b0, dq_pn};
      if ((dq_used + {1'b0, dq_pn}) > 4'd8) dbg_ovf <= 1'b1;
      for (int k = 0; k < 3; k++) begin
        if (k < int'(dq_pn)) begin
          dq_slot[dq_wp + k[2:0]] <= dq_ps[k];
          dq_data[dq_wp + k[2:0]] <= dq_pd[k];
        end
      end
    end
  end

  // ---- 单写口写 dbg_buf + 条数计数 ----
  wire dbg_mem_we = dq_pop;
  always_ff @(posedge sys_clk) begin
    if (dbg_mem_we) dbg_buf[dq_slot[dq_rp]] <= dq_data[dq_rp];
  end

  always_ff @(posedge sys_clk) begin
    if (!rst_n)               dbg_cnt <= 8'd0;
    else if (start_fire)      dbg_cnt <= 8'd0;
    else if (dbg_mem_we)      dbg_cnt <= dbg_cnt + 8'd1;
  end

  // ---- 触发窗口 / 各槽位游标 ----
  // 窗口：CTRL.start（start_fire）那一拍开；抓满 64 条或 sched done 关；下次 start 重来。
  always_ff @(posedge sys_clk) begin
    if (!rst_n) begin
      dbg_arm     <= 1'b0;
      dbg_started <= 1'b0;
      dbg_stopped <= 1'b0;
      dbg_rom_n   <= 5'd0;
      dbg_emb_n   <= 4'd0;
      dbg_n1_n    <= 4'd0;
      lg_step         <= 3'd0;
      lg_step_started <= 1'b0;
      dbg_tk_n        <= 4'd0;
      kv_seq          <= 4'd0;
      xn1_n           <= 4'd0;
      xor_n           <= 4'd0;
      cp2_n           <= 8'd0;
      ry_n            <= 8'd0;
      k2_n            <= 4'd0;
      av_n            <= 4'd0;
      kv_l0_n         <= 4'd0;
      kv_l1_n         <= 4'd0;
    end else if (start_fire) begin
      dbg_arm     <= 1'b1;      // CTRL.start 上升沿 = 抓取窗口起点
      dbg_started <= 1'b1;
      dbg_stopped <= 1'b0;
      dbg_rom_n   <= 5'd0;
      dbg_emb_n   <= 4'd0;
      dbg_n1_n    <= 4'd0;
      lg_step         <= 3'd0;
      lg_step_started <= 1'b0;
      dbg_tk_n        <= 4'd0;
      kv_seq          <= 4'd0;
      xn1_n           <= 4'd0;
      xor_n           <= 4'd0;
      cp2_n           <= 8'd0;
      ry_n            <= 8'd0;
      k2_n            <= 4'd0;
      av_n            <= 4'd0;
      kv_l0_n         <= 4'd0;
      kv_l1_n         <= 4'd0;
    end else begin
      if (done)   dbg_stopped <= 1'b1;
      if (ev_emb) dbg_emb_n <= dbg_emb_n + 4'd2;
      if (ev_n1)  dbg_n1_n  <= dbg_n1_n  + 4'd2;
      if (ev_tk)  dbg_tk_n  <= dbg_tk_n  + 4'd1;
      if (ev_xn1) xn1_n <= xn1_n + 4'd1;
      if (ev_xor) xor_n <= xor_n + 4'd1;
      if (ry_wr)  ry_n  <= ry_n  + 8'd1;
      if (ev_k2)  k2_n  <= k2_n  + 4'd1;
      if (ev_kv) begin
        kv_seq <= kv_seq + 4'd1;
        if (u_sched.layer) kv_l1_n <= kv_l1_n + 4'd1;
        else               kv_l0_n <= kv_l0_n + 4'd1;
      end
      if (lg_new_step) begin
        if (lg_step_started) lg_step <= lg_step + 3'd1;
        lg_step_started <= 1'b1;
      end
      if (ev_rom) dbg_rom_n <= dbg_rom_n + 5'd1;
    end
  end
`endif

  // ============================================================ PL 文本追加器
  // 为什么改由 PL 写 LCD：PS 的 AXI 主口打 LCDTXT 这种细碎写区间时，板上会卡死
  // 在写响应路径上（每次写后插寄存器读回、把写次数从 3000 降到 500 都没用，
  // 而 DAP 直接写 0x43C00040 却成功）。所以 LCD 文本完全由 PL 生成，PS 不再
  // 碰字符缓冲，AXI 的 LCDTXT 窗口降级成"兼容写口"：
  //   * PS 写 NP（0x04）    → 第 1 行重画 "> " + detok(prompt_ram[0..NP-1])
  //   * CTRL.start 写 bit0  → 推理开始前再补画一次 prompt。裸机固件的顺序是
  //                           "先写 NP、再写 PROMPT token"，NP 那一拍 prompt_ram
  //                           可能还没写全；start 时数据一定到齐，以这次为准。
  //   * sched token_valid   → 把 token 经 detok 解码出的字节追加到第 2 行起（与
  //                           FIFO 推送同一时机；即使 FIFO 满也照样上屏）
  //   * 0x0A → 换行；<0x20 或 >0x7E → '.'；满 100 列换行；
  //     行 2..29 循环覆盖（最简单的"滚动"）
  //   * 第 0 行保留 PL 标题 "TESSERA-440K"，追加器永远从第 1 行起写
  localparam int         LCD_COLS = 100;
  localparam int         LCD_ROWS = 30;
  localparam int         HDR_N    = 12;         // 第 0 行 PL 标题长度
  localparam logic [4:0] LAST_ROW = 5'd29;
  localparam logic [6:0] LAST_COL = 7'd99;
  localparam logic [4:0] TOK_ROW0 = 5'd2;
  localparam logic [7:0] CH_LF    = 8'h0A;
  localparam logic [7:0] CH_DOT   = 8'h2E;
  localparam logic [7:0] CH_SP    = 8'h20;
  localparam logic [7:0] CH_GT    = 8'h3E;

  // 不可打印字符统一成 '.'（0x0A 换行单独保留，由光标逻辑处理）
  function automatic logic [7:0] txt_sanitize(input logic [7:0] c);
    if (c == CH_LF)                       txt_sanitize = CH_LF;
    else if ((c < 8'h20) || (c > 8'h7E))  txt_sanitize = CH_DOT;
    else                                  txt_sanitize = c;
  endfunction

  // 下一行：2..29 循环（第 1 行属于 prompt，第 29 行之后回第 2 行覆盖最老内容）
  function automatic logic [4:0] txt_next_row(input logic [4:0] r);
    if (r >= LAST_ROW) txt_next_row = TOK_ROW0;
    else               txt_next_row = r + 5'd1;
  endfunction

  // ---- LCDTXT 写：只更新影子寄存器，不写字符缓冲 ----
  // bvalid 由上面的 b_pend 队列统一产生（每笔一个 B），这里只负责让写"有事可做"。
  // 读这个窗口仍走 default 分支回 0。
  wire        axi_lcd_wr = wr_fire && wr_is_lcd && w_strb_r[0];
  logic [11:0] lcd_shadow_addr;
  logic [7:0]  lcd_shadow_data;

  // 线性字符地址按 3000 取模（窗口最大偏移 0xC3F = 3135 < 2*3000，一次条件减即可）。
  // 这样 +3000..+3135 回卷到 0..135，影子寄存器不会越界。
  wire [12:0] lcd_off_raw = {1'b0, wa} - 13'h040;
  wire [12:0] lcd_off_wr  = (lcd_off_raw >= 13'd3000) ? (lcd_off_raw - 13'd3000)
                                                      : lcd_off_raw;

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      lcd_shadow_addr <= 12'd0;
      lcd_shadow_data <= CH_SP;
    end else if (axi_lcd_wr) begin
      lcd_shadow_addr <= lcd_off_wr[11:0];
      lcd_shadow_data <= w_data_r[7:0];
    end
  end

  // ---- 第 0 行标题：复位释放后连续 12 拍写完（之后不再动第 0 行）----
  localparam logic [8*12-1:0] HDR = "TESSERA-440K";
  logic [3:0] hdr_i;
  wire        hdr_done = (hdr_i == 4'd12);
  wire        hdr_wr   = !hdr_done;

  always_ff @(posedge sys_clk) begin
    if (!app_rst_n)        hdr_i <= 4'd0;
    else if (hdr_wr)       hdr_i <= hdr_i + 4'd1;
  end

  // ---- v21 BPE detokenizer：prompt 回显与 token 文本都经 tok_detok 逐字节输出 ----
  // 单个 tok_detok 由 prompt / token 两个小 FSM 分时复用：两者都只在 !dt_busy 时启动，
  // 且 token FSM 只在 prompt 画完（!prompt_active）后才启动，所以不会互相抢占。
  // 字节 → 光标规则与 v20 一致：0x0A 只换行不写；非打印→'.'；满 100 列换行；
  // 行 2..29 循环（prompt 从第 1 行起，第 1 行之后同样是第 2 行……）。
  logic        dt_start;
  logic [8:0]  dt_tok;
  logic [7:0]  dt_byte;
  logic        dt_valid, dt_busy, dt_done;

  // prompt 流状态机：P_GT 写 '>' → P_SP 写 ' ' → 逐 token [P_REQ 启动 / P_WAIT 等字节]
  localparam logic [2:0] P_IDLE = 3'd0, P_GT = 3'd1, P_SP = 3'd2,
                         P_REQ  = 3'd3, P_WAIT = 3'd4;
  logic [2:0] pst;
  // token 流状态机：T_REQ 启动 detok / T_WAIT 等字节
  localparam logic [1:0] T_IDLE = 2'd0, T_REQ = 2'd1, T_WAIT = 2'd2;
  logic [1:0] tst;

  // ---- 光标 ----
  wire         prompt_active = (pst != P_IDLE);
  logic [5:0]  pidx;               // 当前正在解码的 prompt token 下标（0..31）
  logic [5:0]  np_draw;            // 本次重画的 token 数（1..32）
  logic [4:0]  prow;
  logic [6:0]  pcol;
  logic [4:0]  trow;
  logic [6:0]  tcol;

  // token 缓冲：token_valid 拍锁存 9-bit token id；detok 解码期间逐字节写屏
  logic        tok_pend;
  logic [8:0]  tok_tok;

  // 两个 FSM 对 detok 的共享：pst==P_REQ 时给 prompt token，否则给 token 缓冲
  assign dt_start = ((pst == P_REQ) && !dt_busy) || ((tst == T_REQ) && !dt_busy);
  assign dt_tok   = (pst == P_REQ) ? prompt_ram[pidx[4:0]] : tok_tok;

  tok_detok u_detok (
    .clk(sys_clk), .rst_n(app_rst_n),
    .start(dt_start), .tok(dt_tok),
    .out_byte(dt_byte), .out_valid(dt_valid), .busy(dt_busy), .done(dt_done)
  );

  // 当前 detok 字节（经 sanitize）：0x0A 换行保留、非打印→'.'
  wire [7:0] dt_ch = txt_sanitize(dt_byte);

  // 写口授权：
  //   tok_byte：token 文本字节（T_WAIT 期间）—— 优先，prompt 前缀/回显给它让路，
  //             这样 PS 在 token 解码中途写 NP 也不会丢 token 字节
  //   pgt_wr / psp_wr：prompt 的 "> " 前缀（等 hdr_done、且当拍没有 token 字节）
  //   prm_byte：prompt 回显字节（P_WAIT 期间；与 T_WAIT 不会同时为真）
  wire tok_byte = (tst == T_WAIT) && dt_valid;
  wire prm_byte = (pst == P_WAIT) && dt_valid && (tst != T_WAIT);
  wire pgt_wr   = (pst == P_GT) && hdr_done && !tok_byte;
  wire psp_wr   = (pst == P_SP) && !tok_byte;

  // ---- 写口仲裁：标题（复位后 12 拍）> token 字节 > prompt 前缀/回显 ----
  logic        lcd_wr_en;
  logic [11:0] lcd_wr_addr;
  logic [7:0]  lcd_wr_data;

  always_comb begin
    lcd_wr_en   = 1'b0;
    lcd_wr_addr = 12'd0;
    lcd_wr_data = CH_SP;
    if (hdr_wr) begin
      lcd_wr_en   = 1'b1;
      lcd_wr_addr = {8'd0, hdr_i};                       // 行 0，列 0..11
      lcd_wr_data = HDR[(HDR_N-1-hdr_i)*8 +: 8];
    end else if (tok_byte) begin
      lcd_wr_en   = (dt_ch != CH_LF);                    // 换行只推光标
      lcd_wr_addr = {7'd0, trow} * 12'd100 + {5'd0, tcol};
      lcd_wr_data = dt_ch;
    end else if (pgt_wr) begin
      lcd_wr_en   = 1'b1;
      lcd_wr_addr = {7'd0, prow} * 12'd100 + {5'd0, pcol};
      lcd_wr_data = CH_GT;
    end else if (psp_wr) begin
      lcd_wr_en   = 1'b1;
      lcd_wr_addr = {7'd0, prow} * 12'd100 + {5'd0, pcol};
      lcd_wr_data = CH_SP;
    end else if (prm_byte) begin
      lcd_wr_en   = (dt_ch != CH_LF);
      lcd_wr_addr = {7'd0, prow} * 12'd100 + {5'd0, pcol};
      lcd_wr_data = dt_ch;
    end
  end

  // ---- prompt 绘制状态机：写 "> " 前缀，然后逐 token 经 detok 回显 ----
  // 重画耗时 ≈ 2 + Σ(len_i + 4) 拍 + hdr 等待；旧"34 拍画完"的假设不再成立。
  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      pst     <= P_IDLE;
      pidx    <= 6'd0;
      np_draw <= 6'd8;
      prow    <= 5'd1;
      pcol    <= 7'd0;
    end else if (wr_fire && wr_is_np) begin
      // PS 写 NP：立刻重画第 1 行（np_new 已钳到 1..32）
      pst     <= P_GT;
      pidx    <= 6'd0;
      np_draw <= np_new[5:0];
      prow    <= 5'd1;
      pcol    <= 7'd0;
    end else if (wr_fire && wr_is_ctrl && w_data_r[0]) begin
      // 推理开始前再补画一次：保证"先写 NP 再写 prompt token"的固件顺序
      pst     <= P_GT;
      pidx    <= 6'd0;
      np_draw <= np_reg[5:0];
      prow    <= 5'd1;
      pcol    <= 7'd0;
    end else begin
      case (pst)
        P_GT: begin
          if (pgt_wr) begin
            if (pcol == LAST_COL) begin pcol <= 7'd0; prow <= txt_next_row(prow); end
            else                        pcol <= pcol + 7'd1;
            pst <= P_SP;
          end
        end
        P_SP: begin
          if (psp_wr) begin
            if (pcol == LAST_COL) begin pcol <= 7'd0; prow <= txt_next_row(prow); end
            else                        pcol <= pcol + 7'd1;
            pst <= P_REQ;
          end
        end
        P_REQ: begin
          if (!dt_busy) pst <= P_WAIT;
        end
        P_WAIT: begin
          if (prm_byte) begin
            if (dt_ch == CH_LF)        begin pcol <= 7'd0; prow <= txt_next_row(prow); end
            else if (pcol == LAST_COL) begin pcol <= 7'd0; prow <= txt_next_row(prow); end
            else                       pcol <= pcol + 7'd1;
          end
          if (!dt_busy) begin
            if ((pidx + 6'd1) >= np_draw) pst <= P_IDLE;
            else begin pidx <= pidx + 6'd1; pst <= P_REQ; end
          end
        end
        default: pst <= P_IDLE;
      endcase
    end
  end

  // ---- token 追加：token_valid 锁存 9-bit token；prompt 画完后经 detok 逐字节写第 2 行起 ----
  always_ff @(posedge sys_clk) begin
    if (!app_rst_n) begin
      tst      <= T_IDLE;
      tok_pend <= 1'b0;
      tok_tok  <= 9'd0;
      trow     <= TOK_ROW0;
      tcol     <= 7'd0;
    end else begin
      case (tst)
        T_IDLE: begin
          if (tok_pend && hdr_done && !prompt_active && !dt_busy) begin
            tok_pend <= 1'b0;
            tst      <= T_REQ;
          end
        end
        T_REQ: begin
          if (!dt_busy) tst <= T_WAIT;
        end
        T_WAIT: begin
          if (tok_byte) begin
            if (dt_ch == CH_LF)        begin tcol <= 7'd0; trow <= txt_next_row(trow); end
            else if (tcol == LAST_COL) begin tcol <= 7'd0; trow <= txt_next_row(trow); end
            else                       tcol <= tcol + 7'd1;
          end
          if (!dt_busy) tst <= T_IDLE;
        end
        default: tst <= T_IDLE;
      endcase
      // token_valid 锁存（放在 FSM 之后，同拍优先级最高；正常推理 token 间隔很大）
      if (token_valid) begin
        tok_pend <= 1'b1;
        tok_tok  <= token_out;
      end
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





