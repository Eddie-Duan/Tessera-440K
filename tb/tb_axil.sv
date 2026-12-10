`timescale 1ns/1ps
// ============================================================================
//  tb_axil.sv —— tess_axil 的 AXI4-Lite 从机测试（最小 AXI master 模型）
//
//  覆盖：
//    1. NP 寄存器写入 / 回读（含 0→1、>32→32 的钳位）
//    2. PROMPT 写口 + 指针自增 + 写 0x100 清指针（写 4 字节、再写 8 字节）
//    3. LCDTXT 线性窗口写（直接查 lcd_text 里的 char_mem，确认落到正确行列）
//       + 全窗口边界（+0 / +1984 / +2999）、按 3000 取模的越界写（+3072 -> 72）、
//         窗口外未映射偏移（+0xC80）仍然回 bvalid、读回 0
//       + 背靠背两笔写且第一笔的 B 故意延迟接收：确认不丢 B 响应（旧实现会挂总线）
//    4. CTRL.start → STATUS.busy 拉高 → STATUS.done 拉高（轮询）
//    5. CYCLES 低/高字段 == sched.perf_cycle
//    6. TOKEN 弹出：先空（bit8=1），跑完读出一个 token == tb_model 对拍过的首 token
//       （prompt "First:\n\n" / NP=8 → token 0x41 'A'），再读一次回到空（bit8=1）
//    7. CTRL.soft_reset 清 done / NP 回默认值 / prompt 指针回 0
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

    // ---- 4. 换成与 gen_vectors.PROMPT 一致的 8 字节 prompt "First:\n\n"
    axw(32'h004, 32'd8);
    axw(32'h008, 32'h0000_0100);
    for (i = 0; i < 8; i++) axw(32'h008, {24'd0, pstr[i]});
    axr(32'h008, v);
    chk("write 8 prompt bytes -> pointer = 8", (v[4:0] == 5'd8));
    chk("prompt_ram[4..7] == 't:\\n\\n'",
        (dut.u_core.prompt_ram[4] == 8'h74) && (dut.u_core.prompt_ram[5] == 8'h3A) &&
        (dut.u_core.prompt_ram[6] == 8'h0A) && (dut.u_core.prompt_ram[7] == 8'h0A));

    // ---- 5. LCDTXT 线性窗口（行 1 列 0/1 = 100/101）
    axw(32'h040 + 12'd100, 32'h0000_0054);   // 'T'
    axw(32'h040 + 12'd101, 32'h0000_0058);   // 'X'
    repeat (4) @(posedge clk);
    chk("LCDTXT[100] -> char_mem[100] == 'T'", (dut.u_core.u_lcd.char_mem[100] == 8'h54));
    chk("LCDTXT[101] -> char_mem[101] == 'X'", (dut.u_core.u_lcd.char_mem[101] == 8'h58));

    // ---- 5b. LCDTXT 全窗口：0x40..0xC7F = 3072 B；字符地址按 3000 取模。
    //      这里用板上的绝对地址（0x43C00040 起），同时验证从机只按低 12 位译码。
    axw(32'h43C0_0040 + 32'd0,    32'h0000_0041);   // 'A' -> 字符 0
    axw(32'h43C0_0040 + 32'd1984, 32'h0000_0042);   // 'B' -> 字符 1984（旧窗口 0x7FF 的边界）
    axw(32'h43C0_0040 + 32'd2999, 32'h0000_0043);   // 'C' -> 字符 2999（最后一个单元）
    axw(32'h43C0_0040 + 32'd3072, 32'h0000_0044);   // 'D' -> 越界，回卷到 3072-3000 = 72
    repeat (4) @(posedge clk);
    chk("LCDTXT +0    -> char_mem[0]    == 'A'", (dut.u_core.u_lcd.char_mem[0]    == 8'h41));
    chk("LCDTXT +1984 -> char_mem[1984] == 'B'", (dut.u_core.u_lcd.char_mem[1984] == 8'h42));
    chk("LCDTXT +2999 -> char_mem[2999] == 'C'", (dut.u_core.u_lcd.char_mem[2999] == 8'h43));
    chk("LCDTXT +3072 wraps mod 3000 -> char_mem[72] == 'D'",
        (dut.u_core.u_lcd.char_mem[72] == 8'h44));
    chk("LCDTXT +3072 did not corrupt char_mem[0]", (dut.u_core.u_lcd.char_mem[0] == 8'h41));

    // ---- 5c. 窗口外未映射偏移（0x43C00C80）：写被忽略但 bvalid 必须回，读回 0
    axw(32'h43C0_0C80, 32'hDEAD_BEEF);              // 若从机不回 B，这里会卡到全局超时
    axr(32'h43C0_0C80, v);
    chk("unmapped write 0x43C00C80 completed (bvalid)", 1'b1);
    chk("unmapped read  0x43C00C80 returns 0", (v === 32'h0000_0000));

    // ---- 5d. 背靠背两笔写 + 第一笔的 B 延迟接收：
    //      旧实现只用一个 bvalid 标志，第二笔的响应会被合并 -> 主设备永远等不到 B。
    //      新实现用 pending 计数排队，必须收到正好 2 个 B。
    b0 = b_cnt;
    axw_nob(32'h040 + 32'd3001, 32'h0000_0051);     // 'Q' -> 回卷到字符 1
    axw_nob(32'h040 + 32'd3002, 32'h0000_0052);     // 'R' -> 回卷到字符 2
    repeat (2) @(posedge clk);                      // 第二笔已 fire，第一笔 B 仍未接收
    bready <= 1'b1;
    repeat (6) @(posedge clk);                      // 收两个 B
    bready <= 1'b0;
    @(posedge clk);
    chk("2 back-to-back writes -> exactly 2 B handshakes", ((b_cnt - b0) == 2));
    chk("back-to-back data landed (char 1/2)",
        (dut.u_core.u_lcd.char_mem[1] == 8'h51) && (dut.u_core.u_lcd.char_mem[2] == 8'h52));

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
    chk("TOKEN == golden first token 0x41 'A' (trained weights, prompt 'First:')",
        (v[7:0] == 8'h41));

    axr(32'h010, v);
    chk("read TOKEN again -> empty (bit8=1)", (v[8] == 1'b1));

    // ---- 9. soft_reset
    axw(32'h000, 32'h0000_0002);
    repeat (120) @(posedge clk);
    axr(32'h00C, v);
    chk("after soft_reset: STATUS.done = 0", (v[1] == 1'b0));
    axr(32'h004, v);
    chk("after soft_reset: NP back to default 8", (v[7:0] == 8'd8));
    axr(32'h008, v);
    chk("after soft_reset: prompt pointer = 0", (v[4:0] == 5'd0));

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
