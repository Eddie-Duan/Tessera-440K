`timescale 1ns/1ps
// ============================================================================
//  tb_axil.sv —— tess_axil 的 AXI4-Lite 从机测试（最小 AXI master 模型）
//
//  覆盖：
//    1. NP 寄存器写入 / 回读（含 0→1、>32→32 的钳位）
//    2. PROMPT 写口 + 指针自增 + 写 0x100 清指针（写 4 字节、再写 8 字节）
//    3. PL 文本追加器（PS 不再写 LCD）：
//       - 写 NP=4 → 第 1 行前 2 字符 "> "，第 3/4 字符 == prompt 前两字节
//       - 不可打印字节（0x01 / 0x7F）显示成 '.'
//       - 8 字节 prompt "First:\n\n" 的 '\n' 把光标推到第 3 行
//       - 推理产出 token 后，第 2 行出现 token 字符（'T'）
//    4. LCDTXT 线性窗口（0x40..0xC7F）现在只落内部影子寄存器：
//       - 写不再改 lcd_text.char_mem（第 0 行标题保持完好）
//       - +0 / +1984 / +2999 / +3072(按 3000 回卷到 72) 都有响应、影子地址正确
//       - 窗口外未映射偏移（0xC80）仍然回 bvalid、读回 0；LCDTXT 读回 0
//       - 背靠背两笔写且第一笔的 B 故意延迟接收：确认不丢 B 响应（旧实现会挂总线）
//    5. CTRL.start → STATUS.busy 拉高 → STATUS.done 拉高（轮询）
//    6. CYCLES 低/高字段 == sched.perf_cycle
//    7. TOKEN 弹出：先空（bit8=1），跑完读出一个 token == tb_model 对拍过的首 token
//       （prompt "First:\n\n" / NP=8 → token 0x20 空格，v19 S3_30k 权重下不变），再读一次回到空（bit8=1）
//    8. CTRL.soft_reset 清 done / NP 回默认值 / prompt 指针回 0
//    9. 背靠背 posted 写（上板 bug 复现）：AWVALID/WVALID 不撤、不等 B 地连写
//       NP=6 + 清指针 + "ROMEO:" 六个字节（与 sw/tess_main.c 的 Xil_Out32 时序一致），
//       然后回读 prompt 指针 / NP / prompt_ram[0..5]。旧 tb 的 axw 每笔之间都插
//       idle 并且等 B，掩盖了真实 PS 的写时序。
//
//  说明：本 tb 用 #(.NGEN(1)) 只产生 1 个 token（prefill 的 argmax），
//        所以一次 prefill（约 1.1M 拍）就 done，仿真时间可控（~20 s）。
//        运行时字符串全用 ASCII，避免 xsim 输出在中文 Windows 控制台乱码。
// ============================================================================
module tb_axil;

  // ---------------------------------------------------------------- 时钟 / 复位
  logic clk = 0;
  logic rst_n = 0;
  always #10 clk = ~clk;                 // 50 MHz

  // ---------------------------------------------------------------- AXI4-Lite
  logic [31:0] awaddr  = 32'd0;
  logic [2:0]  awprot  = 3'd0;
  logic        awvalid = 1'b0;
  logic        awready;
  logic [31:0] wdata   = 32'd0;
  logic [3:0]  wstrb   = 4'd0;
  logic        wvalid  = 1'b0;
  logic        wready;
  logic [1:0]  bresp;
  logic        bvalid;
  logic        bready  = 1'b0;
  logic [31:0] araddr  = 32'd0;
  logic [2:0]  arprot  = 3'd0;
  logic        arvalid = 1'b0;
  logic        arready;
  logic [31:0] rdata;
  logic [1:0]  rresp;
  logic        rvalid;
  logic        rready  = 1'b0;

  // ---------------------------------------------------------------- LCD
  logic [23:0] lcd_rgb;
  logic        lcd_de, lcd_hs, lcd_vs, lcd_clk, lcd_bl, lcd_rst;

  // ---------------------------------------------------------------- DUT
  tess_axil #(.NGEN(1)) dut (
    .sys_clk(clk), .rst_n(rst_n),
    .s_axi_awaddr(awaddr), .s_axi_awprot(awprot), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
    .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
    .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
    .s_axi_araddr(araddr), .s_axi_arprot(arprot), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
    .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
    .lcd_rgb(lcd_rgb), .lcd_de(lcd_de), .lcd_hs(lcd_hs), .lcd_vs(lcd_vs),
    .lcd_clk(lcd_clk), .lcd_bl(lcd_bl), .lcd_rst(lcd_rst)
  );

  // ---------------------------------------------------------------- 记分
  int ntest = 0;
  int npass = 0;

  task automatic chk(input string name, input logic cond);
    ntest = ntest + 1;
    if (cond) begin
      npass = npass + 1;
      $display("[ CHK] %-48s OK", name);
    end else begin
      $display("[FAIL] %-48s (ntest=%0d)", name, ntest);
    end
  endtask

  // ---------------------------------------------------------------- AXI master BFM
  //  AW/W 同拍发出、同拍撤（本从机在 IDLE 时两路 ready 同时为高）
  task automatic axw(input logic [31:0] a, input logic [31:0] d);
    begin
      @(posedge clk);
      awaddr <= a; awprot <= 3'b000; awvalid <= 1'b1;
      wdata  <= d; wstrb  <= 4'hF;   wvalid  <= 1'b1;
      do @(posedge clk); while (!((awready === 1'b1) && (wready === 1'b1)));
      awvalid <= 1'b0;                       // 该拍 AW/W 同时握手完成
      wvalid  <= 1'b0;
      bready  <= 1'b1;
      do @(posedge clk); while (bvalid !== 1'b1);
      bready  <= 1'b0;
      @(posedge clk);
    end
  endtask

  task automatic axr(input logic [31:0] a, output logic [31:0] d);
    begin
      @(posedge clk);
      araddr <= a; arprot <= 3'b000; arvalid <= 1'b1;
      do @(posedge clk); while (arready !== 1'b1);   // 该拍 AR 被接收
      arvalid <= 1'b0;
      rready  <= 1'b1;
      do @(posedge clk); while (rvalid !== 1'b1);    // 该拍 R 数据有效
      d = rdata;                                     // 取握手拍上的数据
      rready <= 1'b0;
      @(posedge clk);
    end
  endtask

  // 只发写、不等 B：用来造"背靠背两笔写、B 延迟接收"的场景
  task automatic axw_nob(input logic [31:0] a, input logic [31:0] d);
    begin
      @(posedge clk);
      awaddr <= a; awprot <= 3'b000; awvalid <= 1'b1;
      wdata  <= d; wstrb  <= 4'hF;   wvalid  <= 1'b1;
      do @(posedge clk); while (!((awready === 1'b1) && (wready === 1'b1)));
      awvalid <= 1'b0;
      wvalid  <= 1'b0;
      @(posedge clk);
    end
  endtask

  // 真·背靠背 posted 写：AWVALID/WVALID 全程不撤，握手当拍就换下一笔地址/数据，
  // 也不等 B（PS 的 Xil_Out32 就是 posted write，store 指令发完就退）。
  // 写序列由 b2b_a / b2b_d 提供（调用前填好）。
  logic [31:0] b2b_a [0:7];
  logic [31:0] b2b_d [0:7];
  task automatic axw_burst(input int n);
    int k;
    begin
      @(posedge clk);
      awaddr <= b2b_a[0]; awprot <= 3'b000; awvalid <= 1'b1;
      wdata  <= b2b_d[0]; wstrb  <= 4'hF;   wvalid  <= 1'b1;
      k = 0;
      while (k < n) begin
        @(posedge clk);
        if ((awready === 1'b1) && (wready === 1'b1)) begin
          k = k + 1;
          if (k < n) begin
            awaddr <= b2b_a[k];              // 下一拍换新地址/数据，valid 保持 1
            wdata  <= b2b_d[k];
          end else begin
            awvalid <= 1'b0;
            wvalid  <= 1'b0;
          end
        end
      end
      @(posedge clk);
    end
  endtask

  // ---------------------------------------------------------------- sched 侧观测
  logic [8:0] tok_seen   = 9'd0;
  logic       tok_seen_v = 1'b0;
  always_ff @(posedge clk) begin
    if (dut.u_core.token_valid) begin
      tok_seen   <= dut.u_core.token_out;
      tok_seen_v <= 1'b1;
    end
  end

  // B 通道握手计数：用来证明背靠背写不会丢响应
  int b_cnt = 0;
  always_ff @(posedge clk) begin
    if (bvalid && bready) b_cnt <= b_cnt + 1;
  end

  // ---------------------------------------------------------------- 主流程
  logic [31:0] v, cyc_lo, cyc_hi, cyc;
  int          guard;
  int          i;
  int          b0;
  logic [7:0]  pstr [0:7];
  logic [7:0]  p4   [0:3];
logic [31:0] d0, d1;                   // 调试抓取口读回缓存
logic [15:0] rom_a;                    // 抓取缓冲里的 ROM 读地址
logic [31:0] tmp_w;                    // f_wmem() 返回值暂存（xvlog 不支持对函数调用结果直接位选）
logic [63:0] tmp_w64;                  // f_wmem64() 返回值暂存

  initial begin
    pstr[0] = "F"; pstr[1] = "i"; pstr[2] = "r"; pstr[3] = "s";
    pstr[4] = "t"; pstr[5] = ":"; pstr[6] = 8'h0A; pstr[7] = 8'h0A;
    p4[0] = "t";   p4[1] = "e";   p4[2] = "s";   p4[3] = "t";

    $display("[TB] tess_axil AXI-Lite slave test start");

    repeat (20) @(posedge clk);
    rst_n = 1'b1;
    repeat (20) @(posedge clk);

    // ---- 1. 复位后状态
    axr(32'h00C, v);
    chk("STATUS after reset: busy=0 done=0", (v[1:0] == 2'b00));

    axr(32'h004, v);
    chk("NP default = 8", (v[7:0] == 8'd8));

    axr(32'h010, v);
    chk("TOKEN on empty FIFO: bit8=1", (v[8] == 1'b1));

    // ---- 2. NP 写入 / 钳位
    axw(32'h004, 32'd4);
    axr(32'h004, v);
    chk("write NP=4, read back 4", (v[7:0] == 8'd4));

    axw(32'h004, 32'd0);
    axr(32'h004, v);
    chk("write NP=0 clamps to 1", (v[7:0] == 8'd1));

    axw(32'h004, 32'd33);
    axr(32'h004, v);
    chk("write NP=33 clamps to 32", (v[7:0] == 8'd32));

    // ---- 3. PROMPT 指针
    axw(32'h008, 32'h0000_0100);
    axr(32'h008, v);
    chk("write 0x100 resets pointer to 0", (v[4:0] == 5'd0));

    for (i = 0; i < 4; i++) axw(32'h008, {24'd0, p4[i]});
    axr(32'h008, v);
    chk("write 4 prompt bytes -> pointer = 4", (v[4:0] == 5'd4));
    chk("prompt_ram[0..3] == 'test'",
        (dut.u_core.prompt_ram[0] == 8'h74) && (dut.u_core.prompt_ram[1] == 8'h65) &&
        (dut.u_core.prompt_ram[2] == 8'h73) && (dut.u_core.prompt_ram[3] == 8'h74));

    // ---- 3b. PL 自己画 prompt：写 NP=4 -> 第 1 行 "> " + prompt 前两字节
    //      第 1 行 = 字符地址 100..199；PL 追加器最多 34 拍画完。
    axw(32'h004, 32'd4);
    repeat (40) @(posedge clk);
    chk("PL prompt row1[0] == '>'", (dut.u_core.u_lcd.char_mem[100] == 8'h3E));
    chk("PL prompt row1[1] == ' '", (dut.u_core.u_lcd.char_mem[101] == 8'h20));
    chk("PL prompt row1[2] == prompt[0] 't'", (dut.u_core.u_lcd.char_mem[102] == 8'h74));
    chk("PL prompt row1[3] == prompt[1] 'e'", (dut.u_core.u_lcd.char_mem[103] == 8'h65));
    // 写 NP 只触发重画，不许动 prompt 写指针，也不许清已写入的字节（v2 回归点）
    chk("write NP does not move prompt pointer",
        (dut.u_core.prompt_ptr == 5'd4));
    chk("write NP keeps prompt_ram[0..3] == 'test'",
        (dut.u_core.prompt_ram[0] == 8'h74) && (dut.u_core.prompt_ram[1] == 8'h65) &&
        (dut.u_core.prompt_ram[2] == 8'h73) && (dut.u_core.prompt_ram[3] == 8'h74));

    // ---- 3c. 不可打印字符（<0x20 或 >0x7E）显示成 '.'；0x0A 单独按换行处理
    axw(32'h008, 32'h0000_0100);             // 指针清零
    axw(32'h008, 32'h0000_0001);             // 0x01 -> '.'
    axw(32'h008, 32'h0000_007F);             // 0x7F -> '.'
    axw(32'h004, 32'd2);
    repeat (40) @(posedge clk);
    chk("non-printable prompt bytes display as '.'",
        (dut.u_core.u_lcd.char_mem[102] == 8'h2E) && (dut.u_core.u_lcd.char_mem[103] == 8'h2E));

    // ---- 4. 换成与 gen_vectors.PROMPT 一致的 8 字节 prompt "First:\n\n"
    //      先写字节、再写 NP：PL 在 NP 那一拍把 prompt_ram 画到第 1 行。
    axw(32'h008, 32'h0000_0100);
    for (i = 0; i < 8; i++) axw(32'h008, {24'd0, pstr[i]});
    axr(32'h008, v);
    chk("write 8 prompt bytes -> pointer = 8", (v[4:0] == 5'd8));
    chk("prompt_ram[4..7] == 't:\\n\\n'",
        (dut.u_core.prompt_ram[4] == 8'h74) && (dut.u_core.prompt_ram[5] == 8'h3A) &&
        (dut.u_core.prompt_ram[6] == 8'h0A) && (dut.u_core.prompt_ram[7] == 8'h0A));

    axw(32'h004, 32'd8);
    repeat (40) @(posedge clk);              // "> " + 8 字节 = 10 拍
    // ---- 4b. 第 1 行 == "> First:"；两个 '\n' 把光标推到第 3 行
    chk("PL prompt row1 == \"> First:\"",
        (dut.u_core.u_lcd.char_mem[100] == 8'h3E) && (dut.u_core.u_lcd.char_mem[101] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[102] == 8'h46) && (dut.u_core.u_lcd.char_mem[103] == 8'h69) &&
        (dut.u_core.u_lcd.char_mem[104] == 8'h72) && (dut.u_core.u_lcd.char_mem[105] == 8'h73) &&
        (dut.u_core.u_lcd.char_mem[106] == 8'h74) && (dut.u_core.u_lcd.char_mem[107] == 8'h3A));
    chk("0x0A advanced prompt cursor to row 3",
        (dut.u_core.prow == 5'd3) && (dut.u_core.pcol == 7'd0));

    // ---- 5. LCDTXT 窗口（0x40..0xC7F）：写只落影子寄存器，不再改字符缓冲
    axw(32'h040 + 12'd50, 32'h0000_0054);    // 'T' -> 影子[50]
    repeat (4) @(posedge clk);
    chk("LCDTXT write latched into shadow (addr 50 == 'T')",
        (dut.u_core.lcd_shadow_addr == 12'd50) && (dut.u_core.lcd_shadow_data == 8'h54));
    chk("LCDTXT write does NOT touch char_mem[50]",
        (dut.u_core.u_lcd.char_mem[50] == 8'h20));
    chk("row 0 PL title still intact (char_mem[0] == 'T')",
        (dut.u_core.u_lcd.char_mem[0] == 8'h54));

    // ---- 5b. LCDTXT 全窗口：0x40..0xC7F = 3072 B；影子地址按 3000 取模。
    //      这里用板上的绝对地址（0x43C00040 起），同时验证从机只按低 12 位译码。
    axw(32'h43C0_0040 + 32'd0,    32'h0000_0041);   // 'A' -> 影子 0
    axw(32'h43C0_0040 + 32'd1984, 32'h0000_0042);   // 'B' -> 影子 1984（旧窗口 0x7FF 的边界）
    axw(32'h43C0_0040 + 32'd2999, 32'h0000_0043);   // 'C' -> 影子 2999（最后一个单元）
    axw(32'h43C0_0040 + 32'd3072, 32'h0000_0044);   // 'D' -> 越界，回卷到 3072-3000 = 72
    repeat (4) @(posedge clk);
    chk("LCDTXT +3072 wraps mod 3000 -> shadow[72] == 'D'",
        (dut.u_core.lcd_shadow_addr == 12'd72) && (dut.u_core.lcd_shadow_data == 8'h44));
    chk("LCDTXT +0/+1984/+2999 never write char_mem",
        (dut.u_core.u_lcd.char_mem[0]    == 8'h54) &&      // 仍是第 0 行标题 'T'
        (dut.u_core.u_lcd.char_mem[1984] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[2999] == 8'h20));
    axr(32'h43C0_0040, v);
    chk("LCDTXT window reads back 0", (v === 32'h0000_0000));

    // ---- 5c. 窗口外未映射偏移（0x43C00C80）：写被忽略但 bvalid 必须回，读回 0
    axw(32'h43C0_0C80, 32'hDEAD_BEEF);              // 若从机不回 B，这里会卡到全局超时
    axr(32'h43C0_0C80, v);
    chk("unmapped write 0x43C00C80 completed (bvalid)", 1'b1);
    chk("unmapped read  0x43C00C80 returns 0", (v === 32'h0000_0000));

    // ---- 5d. 背靠背两笔写 + 第一笔的 B 延迟接收：
    //      旧实现只用一个 bvalid 标志，第二笔的响应会被合并 -> 主设备永远等不到 B。
    //      新实现用 pending 计数排队，必须收到正好 2 个 B。
    b0 = b_cnt;
    axw_nob(32'h040 + 32'd3001, 32'h0000_0051);     // 'Q' -> 回卷到影子 1
    axw_nob(32'h040 + 32'd3002, 32'h0000_0052);     // 'R' -> 回卷到影子 2
    repeat (2) @(posedge clk);                      // 第二笔已 fire，第一笔 B 仍未接收
    bready <= 1'b1;
    repeat (6) @(posedge clk);                      // 收两个 B
    bready <= 1'b0;
    @(posedge clk);
    chk("2 back-to-back writes -> exactly 2 B handshakes", ((b_cnt - b0) == 2));
    chk("back-to-back shadow latched last write ('R' @ 2)",
        (dut.u_core.lcd_shadow_addr == 12'd2) && (dut.u_core.lcd_shadow_data == 8'h52));
    chk("back-to-back writes left row-0 title intact",
        (dut.u_core.u_lcd.char_mem[1] == 8'h45) && (dut.u_core.u_lcd.char_mem[2] == 8'h53));

    // ---- 6. start -> busy -> done
    axw(32'h000, 32'h0000_0001);             // CTRL.start
    guard = 0;
    do begin
      axr(32'h00C, v);
      guard = guard + 1;
    end while ((v[0] !== 1'b1) && (guard < 64));
    chk("after CTRL.start: STATUS.busy = 1", (v[0] === 1'b1));

    guard = 0;
    do begin
      axr(32'h00C, v);
      guard = guard + 1;
    end while ((v[1] !== 1'b1) && (guard < 500000));
    chk("polled STATUS.done = 1 (no timeout)", (v[1] === 1'b1));

    // ---- 7. CYCLES
    axr(32'h014, cyc_lo);
    axr(32'h018, cyc_hi);
    cyc = {cyc_hi[15:0], cyc_lo[15:0]};
    $display("[TB] CYCLES = %0d (perf_cycle=%0d)", cyc, dut.u_core.perf_cycle);
    chk("CYCLES lo/hi == sched.perf_cycle", (cyc == dut.u_core.perf_cycle));
    chk("CYCLES in sane range (0.5M..4M)", (cyc > 32'd500000) && (cyc < 32'd4000000));
    chk("sched produced 1 token in AXI version", (tok_seen_v === 1'b1));

    // ---- 8. TOKEN 弹出
    axr(32'h010, v);
    $display("[TB] TOKEN = 0x%03h  low8 = '%s'  sched.token_out=%0d",
             v[8:0], (v[7:0] >= 8'h20 && v[7:0] < 8'h7F) ? v[7:0] : 8'h2E, tok_seen);
    chk("TOKEN not empty (bit8=0)", (v[8] == 1'b0));
    chk("TOKEN value == sched.token_out", (v[8:0] == tok_seen));
    chk("TOKEN == golden first token 0x20 (空格, 蒸馏权重, prompt 'First:')",
        (v[7:0] == 8'h20));

    axr(32'h010, v);
    chk("read TOKEN again -> empty (bit8=1)", (v[8] == 1'b1));

    // ---- 7c. 片上抓取缓冲（TESS_DBG）：0x100 索引 / 0x104 状态 ------------------
    // 窗口 = 本次 CTRL.start 之后，抓满 64 条或 sched done 停。NGEN=1 时应当记录
    // 16(ROM)+8(emb)+8(norm1)+4(logits)+4(attn)+16(state)+1(token) = 57 条。
    // 0x104 的格式是 {16'd0, 已记录条数[7:0], 触发状态[7:0]}（条数在高字节）。
    // 读 0x100/0x104 是纯组合读，不许影响抓取逻辑（下面用前后条数不变来验证）。
    axr(32'h104, d0);
    $display("[TB] DBG: count=%0d trig=0x%02h", d0[15:8], d0[7:0]);
    chk("DBG: recorded entries > 0", (d0[15:8] > 8'd0));
    // 槽位布局改版后（32..47=4 步 logits，48..55=KV trace，56..63=token），
    // NGEN=1 时固定事件 = ROM16 + emb8 + norm1 8 + logits4 + token1 = 37，KV trace 另加 0..8。
    chk("DBG: recorded entries in [37,128] (NGEN=1)",
        (d0[15:8] >= 8'd37) && (d0[15:8] <= 8'd128));
    chk("DBG: trigger window armed (bit0)", (d0[0] === 1'b1));
    chk("DBG: trigger stopped by STATUS.done (bit2)", (d0[2] === 1'b1));
    chk("DBG: queue overflow clear (bit4)", (d0[4] === 1'b0));

  // 索引 0..3 = 第一条 gemm 的前 4 条权重 ROM 读事务 {addr[15:0], data[15:0]}。
  // 地址/数据必须配对（wdata_r 比 waddr 晚一拍），所以 data 要等于 wmem[addr] 的低 16 位；
  // int8 格式下第一条 gemm 仍是 layer0 的 WQ，权基址 AN_L0_WQ = 16384 = 0x4000，所以地址都 >= 0x4000。
  // 17-bit 字地址经 f_wmem() 选 wm0/wm1/wm2；本窗口只取低 16 位（首 16 字在 0x4000..0x400F，不截断）。
  for (i = 0; i < 4; i++) begin
    axw(32'h100, i);
    axr(32'h100, v);
    rom_a = v[31:16];
    tmp_w = dut.u_core.f_wmem({1'b0, rom_a});
    $display("[TB] DBG ROM[%0d]: {addr=0x%04h, data=0x%04h} wmem[addr]=0x%04h",
             i, rom_a, v[15:0], tmp_w[15:0]);
    chk($sformatf("DBG ROM[%0d]: addr in weight ROM (>= 0x4000)", i), (rom_a >= 16'h4000));
    chk($sformatf("DBG ROM[%0d]: data[15:0] == wmem[addr][15:0]", i),
        (v[15:0] == tmp_w[15:0]));
  end

  // 索引 16/17 = emb 输出前 8 字节（低/高 32 位）。int8 格式：每 token 128 字节 = 32 个 32-bit 字，
  // token 0 = 'F'(0x46)、AN_EMB = 0 → 行首字地址 = 0x46*32 = 0x8C0；f_wmem64(0x46*16) 给出
  // {w32[0x8C1], w32[0x8C0]} = 该行前 8 字节，必须与权重数组同一行逐位相同。
  axw(32'h100, 16);
  axr(32'h100, v);
  tmp_w64 = dut.u_core.f_wmem64(16'h46*16);
  $display("[TB] DBG emb[0..3]=0x%08h (f_wmem64('F'*16)[31:0]=0x%08h)", v,
           tmp_w64[31:0]);
  chk("DBG emb[0..3] == f_wmem64('F'*16)[31:0]",
      (v == tmp_w64[31:0]));
  axw(32'h100, 17);
  axr(32'h100, v);
  chk("DBG emb[4..7] == f_wmem64('F'*16)[63:32]",
      (v == tmp_w64[63:32]));

    // 索引 32..47 = 前 4 个 step 的 logits[0..3]：slot = 32 + 4*step + i
    // 格式 {5'd0, step[2:0], i[7:0], logit[15:0]}（bit31:27 必须为 0）
    for (int s = 0; s < 4; s++) begin
      for (int j = 0; j < 4; j++) begin
        axw(32'h100, 32 + 4 * s + j);
        axr(32'h100, v);
        $display("[TB] DBG step%0d logit[%0d] rec=0x%08h (val16=0x%04h)", s, j, v, v[15:0]);
        // tb_axil 用 NGEN=1 → 只有 step0 有数据；step1..3 是未初始化的 LUTRAM（X），不检查
        if (s == 0) begin
          chk($sformatf("DBG step%0d logit[%0d]: {5'd0, step, idx, val16}", s, j),
              (v[31:27] === 5'd0) && (v[26:24] == s[2:0]) && (v[23:16] == j[7:0]));
        end
      end
    end

    // 第二窗口 0x108：KV 写口 tap 槽 64..79（layer0 64..71，layer1 72..79）
    // 记录 {1'b0, seq[3:0], layer, st[2:0], waddr[14:0], data[7:0]}
    for (int k = 0; k < 8; k++) begin
      axw(32'h108, k);
      axr(32'h108, v);
      $display("[TB] DBG kvtap L0[%0d] rec=0x%08h seq=%0d layer=%0d st=%0d addr=%0d data=%02h",
               k, v, v[30:27], v[26], v[25:23], v[22:8], v[7:0]);
      if (k == 0) chk("DBG kvtap L0[0]: layer=0 且 addr 落在 K 区",
                      (v[26] === 1'b0) && (v[22:8] >= 15'd1024) && (v[22:8] < 15'd1536));
    end
    for (int k = 0; k < 8; k++) begin
      axw(32'h108, 8 + k);
      axr(32'h108, v);
      $display("[TB] DBG kvtap L1[%0d] rec=0x%08h seq=%0d layer=%0d st=%0d addr=%0d data=%02h",

               k, v, v[30:27], v[26], v[25:23], v[22:8], v[7:0]);
    end

    // 第二批 tap：槽 96..127（xn1 / layer0 输出 X / L1、L0 K gemm 的 acc+shn）
    for (int k = 32; k < 64; k++) begin
      axw(32'h108, k);
      axr(32'h108, v);
      $display("[TB] DBG tap2 slot=%0d rec=0x%08h", 64 + k, v);
    end
    axw(32'h108, 32);
    axr(32'h108, v);
    chk("DBG tap2 slot96 == L1 norm1 输出首字", (v !== 32'hxxxxxxxx));
    axw(32'h108, 48);
    axr(32'h108, v);
    chk("DBG tap2 slot112 (R1 残差写 X 低32位) 已抓到", (^v !== 1'bx));
    // 读缓冲不影响抓取：多次读之后条数/状态逐位不变
    axr(32'h104, d1);
    chk("DBG: reading 0x100/0x104 does not disturb capture", (d1 === d0));

    // ---- 8b. PL 把 token 追加到第 2 行起：首 token ' ' -> 字符 200（行 2 列 0）
    chk("PL appended token ' ' at row 2 col 0 (char 200)",
        (dut.u_core.u_lcd.char_mem[200] == 8'h20));
    chk("token cursor advanced to row 2 col 1",
        (dut.u_core.trow == 5'd2) && (dut.u_core.tcol == 7'd1));

    // ---- 10. 背靠背 posted 写（上板 bug 复现场景）--------------------------
    // 真实 PS 的 Xil_Out32 是 posted write：连写 6 个 prompt 字节时 AWVALID/WVALID
    // 一直拉高、也不逐笔等 B；本 tb 原来的 axw() 每笔写之间都插 idle 并且等 B，
    // 所以"字节写不进"这类时序问题一直没被覆盖。这里的写序列与 sw/tess_main.c
    // 完全一致：先 NP=6，再清指针，再 "ROMEO:" 六个字节，8 笔一口气连写。
    b2b_a[0] = 32'h004; b2b_d[0] = 32'd6;
    b2b_a[1] = 32'h008; b2b_d[1] = 32'h0000_0100;
    b2b_a[2] = 32'h008; b2b_d[2] = {24'd0, 8'h52};   // 'R'
    b2b_a[3] = 32'h008; b2b_d[3] = {24'd0, 8'h4F};   // 'O'
    b2b_a[4] = 32'h008; b2b_d[4] = {24'd0, 8'h4D};   // 'M'
    b2b_a[5] = 32'h008; b2b_d[5] = {24'd0, 8'h45};   // 'E'
    b2b_a[6] = 32'h008; b2b_d[6] = {24'd0, 8'h4F};   // 'O'
    b2b_a[7] = 32'h008; b2b_d[7] = {24'd0, 8'h3A};   // ':'

    b0 = b_cnt;
    bready <= 1'b1;                        // posted：B 不用等，来了就收
    repeat (2) @(posedge clk);
    axw_burst(8);
    repeat (8) @(posedge clk);             // 收完最后一个 B
    bready <= 1'b0;
    @(posedge clk);
    chk("back-to-back: 8 posted writes -> 8 B responses", ((b_cnt - b0) == 8));

    axr(32'h004, v);
    chk("back-to-back: NP read back 6", (v[7:0] == 8'd6));
    axr(32'h008, v);
    chk("back-to-back: prompt pointer == 6", (v[4:0] == 5'd6));
    chk("back-to-back: prompt_ram[0..5] == 'ROMEO:'",
        (dut.u_core.prompt_ram[0] == 8'h52) && (dut.u_core.prompt_ram[1] == 8'h4F) &&
        (dut.u_core.prompt_ram[2] == 8'h4D) && (dut.u_core.prompt_ram[3] == 8'h45) &&
        (dut.u_core.prompt_ram[4] == 8'h4F) && (dut.u_core.prompt_ram[5] == 8'h3A));

    // 固件顺序是"先写 NP、后写字节"，NP 那一拍 PL 重画用的还是旧 prompt_ram；
    // CTRL.start 时 PL 会再补画一次。这里不启动推理（太慢），手动再写一次 NP，
    // 让 PL 用刚写进去的 6 个字节重画第 1 行。
    axw(32'h004, 32'd6);
    repeat (40) @(posedge clk);
    chk("back-to-back: PL redraw row1 == '> ROMEO:'",
        (dut.u_core.u_lcd.char_mem[100] == 8'h3E) && (dut.u_core.u_lcd.char_mem[101] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[102] == 8'h52) && (dut.u_core.u_lcd.char_mem[103] == 8'h4F) &&
        (dut.u_core.u_lcd.char_mem[104] == 8'h4D) && (dut.u_core.u_lcd.char_mem[105] == 8'h45) &&
        (dut.u_core.u_lcd.char_mem[106] == 8'h4F) && (dut.u_core.u_lcd.char_mem[107] == 8'h3A));

    // ---- 10b. E2E：真·背靠背写进去的 prompt 必须被模型完整吃到 -----------------
    // 'ROMEO:' / NP=6 的金标准首 token = 32 (空格)（Python 参考模型 + tb_model
    // 同一份权重；v16/v19 权重下均为 32）。若 PL 只看到最后一个字节 ':'，首 token 就不是 32 -> 这里 FAIL。
    axw(32'h000, 32'h0000_0001);             // CTRL.start
    guard = 0;
    do begin
      axr(32'h00C, v);
      guard = guard + 1;
    end while ((v[0] !== 1'b1) && (guard < 64));
    chk("b2b prompt E2E: after CTRL.start STATUS.busy = 1", (v[0] === 1'b1));

    guard = 0;
    do begin
      axr(32'h00C, v);
      guard = guard + 1;
    end while ((v[1] !== 1'b1) && (guard < 500000));
    chk("b2b prompt E2E: polled STATUS.done = 1 (no timeout)", (v[1] === 1'b1));

    axr(32'h010, v);
    $display("[TB] b2b prompt E2E first token = %0d (0x%02x)", v[7:0], v[7:0]);
    chk("b2b prompt E2E: model first token == 32 (空格) for 'ROMEO:'",
        (v[8] === 1'b0) && (v[7:0] == 8'h20));

    // ---- 10b-2. ROMEO: 这一轮的抓取缓冲 = 上板对照的逐条金标准 -----------------
    // 板上（NGEN=48，抓满 64 条就冻结）读同样的槽位逐条比对：ROM 地址/数据、emb 前 8 字节、
    // logits[0..3] 低 16 位、注意力分数前 4 个。这里只打印不判分（判分在 §7c 做过）。
    axr(32'h104, d0);
    $display("[TB] DBG(ROMEO:) count=%0d trig=0x%02h", d0[15:8], d0[7:0]);
    for (i = 0; i < 4; i++) begin
      axw(32'h100, i);
      axr(32'h100, v);
      $display("[TB] DBG(ROMEO:) ROM[%0d]  = 0x%08h", i, v);
    end
    for (i = 16; i < 32; i++) begin
      axw(32'h100, i);
      axr(32'h100, v);
      $display("[TB] DBG(ROMEO:) buf[%0d] = 0x%08h%s", i, v,
               (i < 24) ? "  (emb)" : "  (norm1)");
    end
    for (i = 32; i < 40; i++) begin
      axw(32'h100, i);
      axr(32'h100, v);
      $display("[TB] DBG(ROMEO:) buf[%0d] = 0x%08h", i, v);
    end

    axr(32'h010, v);                         // 弹掉这 1 个 token，FIFO 回到空

    // ---- 10c. PROMPT 写指针 0..31 回卷 ---------------------------------------
    // 规格：每写一次 PROMPT 指针 +1，0..31 循环回卷。旧实现到 31 就停住，第 33 个
    // 字节会覆盖 prompt_ram[31]，指针永远停在 31（写满 32 字节后的回卷不成立）。
    axw(32'h008, 32'h0000_0100);             // 指针清零
    for (i = 0; i < 33; i++) axw(32'h008, 32'h0000_0041 + i);   // 0x41..0x61
    axr(32'h008, v);
    chk("wrap: after 33 prompt writes pointer == 1", (v[4:0] == 5'd1));
    chk("wrap: 33rd byte landed at prompt_ram[0]", (dut.u_core.prompt_ram[0] == 8'h61));
    chk("wrap: 32nd byte stayed at prompt_ram[31]", (dut.u_core.prompt_ram[31] == 8'h60));
    chk("wrap: prompt_ram[1] still 2nd byte (0x42)", (dut.u_core.prompt_ram[1] == 8'h42));

    // ---- 9. soft_reset
    axw(32'h000, 32'h0000_0002);
    repeat (120) @(posedge clk);
    axr(32'h00C, v);
    chk("after soft_reset: STATUS.done = 0", (v[1] == 1'b0));
    axr(32'h004, v);
    chk("after soft_reset: NP back to default 8", (v[7:0] == 8'd8));
    axr(32'h008, v);
    chk("after soft_reset: prompt pointer = 0", (v[4:0] == 5'd0));

    // 槽 48 = layer0 norm2 的 ksh；槽 49 = ss（走 0x100 第一窗口）
    axw(32'h108, 16);
    axr(32'h108, v);
    $display("[TB] DBG ry slot80=0x%08h", v);
    chk("DBG ry slot80 (res_yb dims64..127) 已抓到", (^v !== 1'bx));
    axw(32'h100, 48);
    axr(32'h100, v);
    $display("[TB] DBG ksh2 slot48=0x%08h (ksh=%0d)", v, v[4:0]);
    chk("DBG ksh2 slot48: {27'd0, ksh[4:0]}", (v[31:5] === 27'd0) && (v[4:0] <= 5'd31));
    axw(32'h100, 49);
    axr(32'h100, v);
    $display("[TB] DBG ss2 slot49=0x%08h", v);
    chk("DBG ss2 slot49: 非 0", (v != 32'd0));

    // ---- 结论
    $display("[TB] %0d/%0d checks passed", npass, ntest);
    if (npass == ntest) $display("[PASS] %0d/%0d", npass, ntest);
    else                $display("[FAIL] %0d/%0d", npass, ntest);
    $finish;
  end

  // 总超时保护（8M 拍 = 160 ms 仿真时间）
  initial begin
    repeat (8_000_000) @(posedge clk);
    $display("[FAIL] simulation global timeout");
    $fatal;
  end
endmodule
