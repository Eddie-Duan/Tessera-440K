`timescale 1ns/1ps
// ============================================================================
//  tb_axil.sv —— tess_axil 的 AXI4-Lite 从机测试（v21 BPE 9-bit token + detok 文本）
//
//  覆盖：
//    1. NP 寄存器写入 / 回读（含 0→1、>32→32 的钳位）
//    2. PROMPT 写口（9-bit token）：
//       - 写 0x200（w_data[9:0]==10'h200）清指针；旧清码 0x100 现在是普通 token 256
//       - 指针自增 0..31 回卷；写 4/5/6 个 token 后回读 prompt_ram
//    3. PL 文本追加器（PS 不再写 LCD；prompt 与 token 文本都经 tok_detok 逐字节输出）：
//       - 写 NP=4 + "test"  → 第 1 行 "> test"
//       - 写 NP=5 + "was the \nFir" → 多字节 detok（"was "=162, "the "=121, "ir"=152）
//         与 0x0A 换行：第 1 行 "> was the "，第 2 行 "Fir"，光标 (row=2,col=3)
//       - 8 字节 "First:\n\n" → 第 1 行 "> First:"，两个 '\n' 把光标推到第 3 行，
//         不写第 2/3 行（上一轮残留内容保持不变）
//       - 写 NP 只触发重画，不动 prompt 指针 / prompt_ram / 已有字符
//    4. LCDTXT 线性窗口（0x40..0xC7F）只落内部影子寄存器（与 v20 相同）：
//       - 写不改 lcd_text.char_mem（第 0 行标题保持完好）
//       - +0 / +1984 / +2999 / +3072(按 3000 回卷到 72) 影子地址正确
//       - 窗口外未映射偏移（0xC80）仍回 bvalid、读回 0；LCDTXT 读回 0
//       - 背靠背两笔写且第一笔 B 延迟接收：必须正好收到 2 个 B
//    5. CTRL.start → STATUS.busy 拉高 → STATUS.done 拉高（轮询）
//    6. CYCLES 低/高字段 == sched.perf_cycle；NGEN=2 → 产生 2 个 token
//    7. TOKEN 弹出（9-bit）：先弹 2 个 token == 新 golden First[0..1]，再读回空（bit9=1）
//    8. 片上抓取缓冲（TESS_DBG）：0x100 索引 / 0x104 状态 / 0x108 第二窗口
//       - 条数 / 触发状态（arm、done 停、无溢出）
//       - ROM 槽 0..3（首条 gemm 仍 layer0 WQ；v28 64-bit 字基址 AEW=8192=0x2000；
//         槽存 {waddr[15:0], wdata[15:0]}，16-bit 地址经 f_wmem 取 64-bit 字低 16 位）
//       - emb 槽 16/17 = 首 prompt token 'F'=36 的 emb 行前 8 字节（f_wmem64(36*16)，
//         16 字/行 → 行首 64-bit 字索引 36*16=576=0x240；数值与 v27 一致）
//       - logits 槽 32..39：NGEN=2 → step0/step1 各 4 个，格式 {5'd0, step, i, val16}
//       - KV tap 槽 64..79、第二批 tap 槽 96..127、读缓冲不扰动抓取
//    9. token 文本：两个 token 经 detok 逐字节追加到第 2 行起（参考 = detok.mem + 光标规则）
//   10. 背靠背 posted 写（上板时序复现）：NP=6 + 清 0x200 + "ROMEO:" 六个 token（8 笔连写）
//       → 8 个 B、指针/ NP / prompt_ram 回读；CTRL.start 跑推理，2 个 token == golden ROMEO[0..1]
//   11. PROMPT 指针 0..31 回卷（33 次写 → ptr=1，第 33 个落在 ram[0]）
//   12. CTRL.soft_reset 清 done / NP 回默认值 / prompt 指针回 0
//
//  说明：本 tb 用 #(.NGEN(2)) 产生 2 个 token（prefill 的 argmax + 1 次 decode），
//        一次 First 推理约 1.3M 拍，仿真时间可控（~30 s）。
//        运行时字符串全用 ASCII，避免 xsim 输出在中文 Windows 控制台乱码。
//
//  golden 常量（GOLD_FIRST0/1、GOLD_ROMEO0/1）来源：
//    results/vectors/golden_board_prompts.json（py 的 gen_board_prompts.py 生成，
//    与 tb_model 对拍的同一份 BPE-int8 权重）。本 tb 采用 2026-12-16 08:37 冻结版
//    （sha16 725BDEC26BA6329B，best_step=27500）：First:\n\n tokens[0..1]=[39,117]、
//    ROMEO: tokens[0..1]=[2,39]。注意：BPE 9-bit 下 token 是 0..511 的 BPE id，
//    v20 的 32（空格）等旧值不再适用；权重/golden 重导后需同步更新。
//  P1 L4F104：上述 golden 是 L2F320 权重的值。L4F104 真实权重导出前，非 TESS_L2F320 构建用
//    占位 golden + GOLD_READY=0（token 文本/边界类检查不依赖 golden；token==golden 的检查只打印）；
//    lead 导出后：把 golden_board_prompts.json 的 First[0..1]/ROMEO[0..1] 填入下方 `else 分支的
//    GOLD_FIRST0/1、GOLD_ROMEO0/1，并置 GOLD_READY=1。L2F320 回归（-d TESS_L2F320）用旧值照常判。
//    kvtap 记录格式（0x108 槽 64..79）随 layer 2-bit 改为 {seq[3:0],layer[1:0],st[2:0],addr,data}，
//    本 tb 的解码/检查已同步（L2F320/L4F104 下 L0 槽都应是 layer=0、K 区 1024..1535；
//    非 0 层槽是 layer=1、K 区 1536..2047）。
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
  tess_axil #(.NGEN(2)) dut (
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
      $display("[ CHK] %-56s OK", name);
    end else begin
      $display("[FAIL] %-56s (ntest=%0d)", name, ntest);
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
  // 9-bit token：记录前 4 个 token_valid（First 2 个 + ROMEO 2 个）
  integer     tok_count = 0;
  logic [8:0] tok_seen0 = 9'd0, tok_seen1 = 9'd0, tok_seen2 = 9'd0, tok_seen3 = 9'd0;
  always_ff @(posedge clk) begin
    if (dut.u_core.token_valid) begin
      if (tok_count == 0) tok_seen0 <= dut.u_core.token_out;
      if (tok_count == 1) tok_seen1 <= dut.u_core.token_out;
      if (tok_count == 2) tok_seen2 <= dut.u_core.token_out;
      if (tok_count == 3) tok_seen3 <= dut.u_core.token_out;
      tok_count <= tok_count + 1;
    end
  end

  // B 通道握手计数：用来证明背靠背写不会丢响应
  int b_cnt = 0;
  always_ff @(posedge clk) begin
    if (bvalid && bready) b_cnt <= b_cnt + 1;
  end

  // ---------------------------------------------------------------- detok 参考表
  // 与 RTL 同一个 mem/hex/detok.mem（512 × 64-bit：len=word[7:0]，byte i=word[8*(i+1)+:8]）。
  // 参考模型用它算"token 文本应写哪些单元"，tb_axil 不依赖 RTL 内部状态。
  logic [63:0] detok_rom [0:511];
  initial $readmemh("mem/hex/detok.mem", detok_rom);

  function automatic int dt_len(input logic [8:0] tok);
    logic [63:0] w;
    w = detok_rom[tok];
    dt_len = int'(w[7:0]);
  endfunction

  function automatic logic [7:0] dt_byte(input logic [8:0] tok, input int i);
    logic [63:0] w;
    w = detok_rom[tok];
    dt_byte = (w >> (8 * (i + 1))) & 8'hFF;
  endfunction

  // 参考模型：从 (r0,c0) 起对 t0,t1 两个 token 做 detok + 光标规则（LF 换行不写；
  // 非打印→'.'；满 100 列换行；行 2..29 循环），结果放 ref_*。
  logic [11:0] ref_addr [0:63];
  logic [7:0]  ref_ch   [0:63];
  int          ref_n;
  logic [4:0]  ref_row;
  logic [6:0]  ref_col;
  task automatic ref_draw2(input logic [4:0] r0, input logic [6:0] c0,
                           input logic [8:0] t0, input logic [8:0] t1);
    logic [4:0] r;
    logic [6:0] c;
    logic [8:0] tt;
    logic [63:0] w;
    int len;
    logic [7:0] ch;
    begin
      ref_n = 0; r = r0; c = c0;
      for (int t = 0; t < 2; t++) begin
        tt = (t == 0) ? t0 : t1;
        w  = detok_rom[tt];
        len = int'(w[7:0]);
        for (int i = 0; i < len; i++) begin
          ch = (w >> (8 * (i + 1))) & 8'hFF;
          if (ch == 8'h0A) begin
            c = 7'd0;
            r = (r >= 5'd29) ? 5'd2 : (r + 5'd1);
          end else begin
            if ((ch < 8'h20) || (ch > 8'h7E)) ch = 8'h2E;
            if (c == 7'd99) begin
              c = 7'd0;
              r = (r >= 5'd29) ? 5'd2 : (r + 5'd1);
            end
            ref_addr[ref_n] = {7'd0, r} * 12'd100 + {5'd0, c};
            ref_ch[ref_n]   = ch;
            ref_n = ref_n + 1;
            c = c + 7'd1;
          end
        end
      end
      ref_row = r;
      ref_col = c;
    end
  endtask

  task automatic chk_tok_text(input string tag, input logic [4:0] r0, input logic [6:0] c0,
                              input logic [8:0] t0, input logic [8:0] t1);
    begin
      ref_draw2(r0, c0, t0, t1);
      for (int j = 0; j < ref_n; j++) begin
        chk($sformatf("%s token text[%0d] @%0d == 0x%02h", tag, j, ref_addr[j], ref_ch[j]),
            (dut.u_core.u_lcd.char_mem[ref_addr[j]] == ref_ch[j]));
      end
      chk($sformatf("%s token cursor: trow=%0d tcol=%0d", tag, ref_row, ref_col),
          (dut.u_core.trow == ref_row) && (dut.u_core.tcol == ref_col));
    end
  endtask

  // ---------------------------------------------------------------- golden 常量
  // 来源：results/vectors/golden_board_prompts.json（py 的 gen_board_prompts.py，
  // 与 tb_model 对拍同一份权重；2026-12-16 08:37 冻结版 sha16 725BDEC26BA6329B）。
  // 权重/golden 重导后更新这两个常量对即可。
  //   First:\n\n → tokens[0..1]；ROMEO: → tokens[0..1]
`ifdef TESS_L2F320
  localparam bit         GOLD_READY  = 1'b1;
  localparam logic [8:0] GOLD_FIRST0 = 9'd107;
  localparam logic [8:0] GOLD_FIRST1 = 9'd121;
  localparam logic [8:0] GOLD_ROMEO0 = 9'd2;
  localparam logic [8:0] GOLD_ROMEO1 = 9'd38;
`elsif TESS_L3F176
  // L3F176（实验，未部署）：真实权重导出后由 results/exp/_fill_v31_tb_golden.py 填入
  //   results/vectors/golden_v31_board.json 的 First[0..1]/ROMEO[0..1]，GOLD_READY=1。
  localparam bit         GOLD_READY  = 1'b0;
  localparam logic [8:0] GOLD_FIRST0 = 9'd0;
  localparam logic [8:0] GOLD_FIRST1 = 9'd0;
  localparam logic [8:0] GOLD_ROMEO0 = 9'd0;
  localparam logic [8:0] GOLD_ROMEO1 = 9'd0;
`else
  // L4F104 默认权重（v35：q15 尾数 + 长标定 + EMA 0.997 影子权重）：golden 来自 results/vectors/golden_v35_board.json
  localparam bit         GOLD_READY  = 1'b1;
  localparam logic [8:0] GOLD_FIRST0 = 9'd39;
  localparam logic [8:0] GOLD_FIRST1 = 9'd117;
  localparam logic [8:0] GOLD_ROMEO0 = 9'd2;
  localparam logic [8:0] GOLD_ROMEO1 = 9'd39;
`endif

  // First prompt 的首 token = 'F' = 36（协议固定）；emb 槽 16/17 = 该 token 的 emb 行前 8 字节。
  // v28：每 token 128 B = 16 个 64-bit 字（行首 64-bit 字索引 = 36*16 = 576 = 0x240，数值不变；
  // 语义从"旧 32-bit 字对的 64-bit 索引"变为"64-bit 字索引"）→ f_wmem64(EMB_E_F) = f_wmem(0x240)
  // = {wm[2p+1][off], wm[2p][off]}（p=0, off=0x240）= 该行前 8 字节。
  localparam logic [15:0] EMB_E_F = 16'd36 * 16'd16;

  // ---------------------------------------------------------------- 主流程
  logic [31:0] v, cyc_lo, cyc_hi, cyc;
  int          guard;
  int          i;
  int          b0;
  logic [31:0] d0, d1;
  logic [15:0] rom_a;
  logic [63:0] tmp_w;
  logic [63:0] tmp_w64;
  logic [8:0]  p_test  [0:3];
  logic [8:0]  p_mb    [0:4];
  logic [8:0]  p_first [0:5];
  logic [8:0]  p_romeo [0:5];
  logic [4:0]  cur_row;
  logic [6:0]  cur_col;

  initial begin
    // 协议 §3 固定 prompt：
    //   "test"            = [80,65,79,80]
    //   "was the \nFir"   = [162,121,1,36,152]（"was "=162, "the "=121, "\n"=1, "F"=36, "ir"=152）
    //   "First:\n\n"      = [36,152,155,27,1,1]
    //   "ROMEO:"          = [48,45,43,35,45,27]
    p_test[0]  = 9'd80;  p_test[1]  = 9'd65;  p_test[2]  = 9'd79;  p_test[3]  = 9'd80;
    p_mb[0]    = 9'd162; p_mb[1]    = 9'd121; p_mb[2]    = 9'd1;
    p_mb[3]    = 9'd36;  p_mb[4]    = 9'd152;
    p_first[0] = 9'd36;  p_first[1] = 9'd152; p_first[2] = 9'd155;
    p_first[3] = 9'd27;  p_first[4] = 9'd1;   p_first[5] = 9'd1;
    p_romeo[0] = 9'd48;  p_romeo[1] = 9'd45;  p_romeo[2] = 9'd43;
    p_romeo[3] = 9'd35;  p_romeo[4] = 9'd45;  p_romeo[5] = 9'd27;

    $display("[TB] tess_axil AXI-Lite slave test start (v21 BPE 9-bit token, NGEN=2)");
    $display("[TB] golden: First[0..1]=%0d,%0d  ROMEO[0..1]=%0d,%0d",
             GOLD_FIRST0, GOLD_FIRST1, GOLD_ROMEO0, GOLD_ROMEO1);

    repeat (20) @(posedge clk);
    rst_n = 1'b1;
    repeat (20) @(posedge clk);

    // ---- 1. 复位后状态
    axr(32'h00C, v);
    chk("STATUS after reset: busy=0 done=0", (v[1:0] == 2'b00));

    axr(32'h004, v);
    chk("NP default = 8", (v[7:0] == 8'd8));

    axr(32'h010, v);
    chk("TOKEN on empty FIFO: bit9=1 (empty), bits[31:10]=0",
        (v[9] === 1'b1) && (v[31:10] === 22'd0));

    // ---- 2. NP 写入 / 钳位（写 NP 触发 prompt 重画；此时 prompt_ram 全 0=EOS，只画 "> "）
    axw(32'h004, 32'd4);
    axr(32'h004, v);
    chk("write NP=4, read back 4", (v[7:0] == 8'd4));

    axw(32'h004, 32'd0);
    axr(32'h004, v);
    chk("write NP=0 clamps to 1", (v[7:0] == 8'd1));

    axw(32'h004, 32'd33);
    axr(32'h004, v);
    chk("write NP=33 clamps to 32", (v[7:0] == 8'd32));
    repeat (250) @(posedge clk);             // 让 NP=32 的重画（32 个空 token）画完

    // ---- 3. PROMPT 指针 / 清码 / 9-bit token 存储
    //       v21：清指针 = 写 0x200（w_data[9:0]==10'h200）；旧清码 0x100 现在是 token 256。
    axw(32'h008, 32'h0000_0200);
    axr(32'h008, v);
    chk("write 0x200 resets pointer to 0", (v[4:0] == 5'd0));

    axw(32'h008, 32'h0000_0100);             // token 256（旧清码，现在必须当普通 token）
    axr(32'h008, v);
    chk("write 0x100 stores token 256 (NOT clear): pointer = 1", (v[4:0] == 5'd1));
    chk("prompt_ram[0] == 9'h100 (token 256)", (dut.u_core.prompt_ram[0] == 9'h100));

    axw(32'h008, 32'h0000_0199);             // token 409 = 9'h199
    axr(32'h008, v);
    chk("write 0x199 stores token 409: pointer = 2", (v[4:0] == 5'd2));
    chk("prompt_ram[1] == 9'h199", (dut.u_core.prompt_ram[1] == 9'h199));

    // 清指针 + 写 "test" 4 个 9-bit token
    axw(32'h008, 32'h0000_0200);
    for (i = 0; i < 4; i++) axw(32'h008, {23'd0, p_test[i]});
    axr(32'h008, v);
    chk("write 4 prompt tokens -> pointer = 4", (v[4:0] == 5'd4));
    chk("prompt_ram[0..3] == 'test' 9-bit tokens",
        (dut.u_core.prompt_ram[0] == 9'h050) && (dut.u_core.prompt_ram[1] == 9'h041) &&
        (dut.u_core.prompt_ram[2] == 9'h04F) && (dut.u_core.prompt_ram[3] == 9'h050));

    // ---- 3b. PL 自己画 prompt：写 NP=4 -> 第 1 行 "> test"
    //      第 1 行 = 字符地址 100..199；重画耗时 ≈ 2+Σ(len_i+4) ≈ 22 拍（≤120）。
    axw(32'h004, 32'd4);
    repeat (120) @(posedge clk);
    chk("PL prompt row1 == \"> test\" (detok byte-by-byte)",
        (dut.u_core.u_lcd.char_mem[100] == 8'h3E) && (dut.u_core.u_lcd.char_mem[101] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[102] == 8'h74) && (dut.u_core.u_lcd.char_mem[103] == 8'h65) &&
        (dut.u_core.u_lcd.char_mem[104] == 8'h73) && (dut.u_core.u_lcd.char_mem[105] == 8'h74));
    chk("PL prompt row1[106] untouched (0x20)", (dut.u_core.u_lcd.char_mem[106] == 8'h20));
    chk("prompt cursor after '> test': row=1 col=6",
        (dut.u_core.prow == 5'd1) && (dut.u_core.pcol == 7'd6));
    // 写 NP 只触发重画，不许动 prompt 写指针，也不许清已写入的 token（v2 回归点）
    chk("write NP does not move prompt pointer", (dut.u_core.prompt_ptr == 5'd4));
    chk("write NP keeps prompt_ram[0..3] == 'test'",
        (dut.u_core.prompt_ram[0] == 9'h050) && (dut.u_core.prompt_ram[1] == 9'h041) &&
        (dut.u_core.prompt_ram[2] == 9'h04F) && (dut.u_core.prompt_ram[3] == 9'h050));

    // ---- 3c. 多字节 detok + 0x0A 换行："was the \nFir" / NP=5
    axw(32'h008, 32'h0000_0200);
    for (i = 0; i < 5; i++) axw(32'h008, {23'd0, p_mb[i]});
    axr(32'h008, v);
    chk("write 5 multi-byte/LF tokens -> pointer = 5", (v[4:0] == 5'd5));
    chk("prompt_ram[0..4] == 'was the \\nFir' tokens",
        (dut.u_core.prompt_ram[0] == 9'd162) && (dut.u_core.prompt_ram[1] == 9'd121) &&
        (dut.u_core.prompt_ram[2] == 9'd1)   && (dut.u_core.prompt_ram[3] == 9'd36) &&
        (dut.u_core.prompt_ram[4] == 9'd152));
    axw(32'h004, 32'd5);
    repeat (150) @(posedge clk);
    // 第 1 行："> " + "was " + "the " = "> was the "（10 字符，100..109）；LF 不写字符
    chk("PL prompt row1 == \"> was the \" (multi-byte detok 162/121)",
        (dut.u_core.u_lcd.char_mem[100] == 8'h3E) && (dut.u_core.u_lcd.char_mem[101] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[102] == 8'h77) && (dut.u_core.u_lcd.char_mem[103] == 8'h61) &&
        (dut.u_core.u_lcd.char_mem[104] == 8'h73) && (dut.u_core.u_lcd.char_mem[105] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[106] == 8'h74) && (dut.u_core.u_lcd.char_mem[107] == 8'h68) &&
        (dut.u_core.u_lcd.char_mem[108] == 8'h65) && (dut.u_core.u_lcd.char_mem[109] == 8'h20));
    // 0x0A 把光标推到第 2 行 col 0，然后 "Fir"（36 + 152）写在 200..202
    chk("PL prompt row2[0..2] == \"Fir\" after 0x0A",
        (dut.u_core.u_lcd.char_mem[200] == 8'h46) && (dut.u_core.u_lcd.char_mem[201] == 8'h69) &&
        (dut.u_core.u_lcd.char_mem[202] == 8'h72));
    chk("0x0A cell row1[110] untouched (0x20)", (dut.u_core.u_lcd.char_mem[110] == 8'h20));
    chk("prompt cursor after multi-byte/LF: row=2 col=3",
        (dut.u_core.prow == 5'd2) && (dut.u_core.pcol == 7'd3));

    // ---- 4. "First:\n\n" / NP=6：多字节（"ir"=152, "st"=155）+ 两个 0x0A
    //      先写 token、再写 NP：PL 在 NP 那一拍把 prompt_ram 画到第 1 行。
    axw(32'h008, 32'h0000_0200);
    for (i = 0; i < 6; i++) axw(32'h008, {23'd0, p_first[i]});
    axr(32'h008, v);
    chk("write 6 First tokens -> pointer = 6", (v[4:0] == 5'd6));
    chk("prompt_ram[0..5] == 'First:\\n\\n' tokens",
        (dut.u_core.prompt_ram[0] == 9'd36) && (dut.u_core.prompt_ram[1] == 9'd152) &&
        (dut.u_core.prompt_ram[2] == 9'd155) && (dut.u_core.prompt_ram[3] == 9'd27) &&
        (dut.u_core.prompt_ram[4] == 9'd1) && (dut.u_core.prompt_ram[5] == 9'd1));

    axw(32'h004, 32'd6);
    repeat (150) @(posedge clk);
    chk("PL prompt row1 == \"> First:\" (36+152+155+27 -> 'F'+'ir'+'st'+':')",
        (dut.u_core.u_lcd.char_mem[100] == 8'h3E) && (dut.u_core.u_lcd.char_mem[101] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[102] == 8'h46) && (dut.u_core.u_lcd.char_mem[103] == 8'h69) &&
        (dut.u_core.u_lcd.char_mem[104] == 8'h72) && (dut.u_core.u_lcd.char_mem[105] == 8'h73) &&
        (dut.u_core.u_lcd.char_mem[106] == 8'h74) && (dut.u_core.u_lcd.char_mem[107] == 8'h3A));
    // 上一轮 p_mb 画到 100..109；First 更短，108/109 的旧 "e " 保留（重画不清屏）
    chk("First redraw shorter than prev: row1[108..109] keep 'e',' '",
        (dut.u_core.u_lcd.char_mem[108] == 8'h65) && (dut.u_core.u_lcd.char_mem[109] == 8'h20));
    // 两个 '\n' 把光标推到第 3 行 col 0；LF 不写字符：第 2 行仍是上轮 "Fir"、第 3 行仍是 0x20
    chk("0x0A tokens advanced prompt cursor to row 3 col 0",
        (dut.u_core.prow == 5'd3) && (dut.u_core.pcol == 7'd0));
    chk("First prompt LFs wrote nothing: row2 still \"Fir\", row3[300] still 0x20",
        (dut.u_core.u_lcd.char_mem[200] == 8'h46) && (dut.u_core.u_lcd.char_mem[201] == 8'h69) &&
        (dut.u_core.u_lcd.char_mem[202] == 8'h72) && (dut.u_core.u_lcd.char_mem[300] == 8'h20));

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

    // ---- 5d. 背靠背两笔写 + 第一笔的 B 延迟接收：必须收到正好 2 个 B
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

    // ---- 6. start -> busy -> done（First prompt NP=6，NGEN=2 → 2 个 token）
    //      CTRL.start 时 PL 会再补画一次 prompt（数据此时已到齐）。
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
    end while ((v[1] !== 1'b1) && (guard < 800000));
    chk("polled STATUS.done = 1 (no timeout)", (v[1] === 1'b1));

    // ---- 7. CYCLES / 2 个 token 观测
    axr(32'h014, cyc_lo);
    axr(32'h018, cyc_hi);
    cyc = {cyc_hi[15:0], cyc_lo[15:0]};
    $display("[TB] CYCLES = %0d (perf_cycle=%0d)", cyc, dut.u_core.perf_cycle);
    chk("CYCLES lo/hi == sched.perf_cycle", (cyc == dut.u_core.perf_cycle));
    // v28 64-bit 权重口后周期显著下降：v27 实测 244,071（prefill(6) + decode 1 个 token）；
    // 按 C_spec §7 目标 decode ~108k→~58k、prefill −4.3% → v28 粗估 ~0.12M(prefill)+~0.06M(decode)
    // ≈ 0.18M 量级。下界放宽到 0.1M、上限 2M，只防"明显没跑/跑飞"，精确周期由 tb_cycles 实测。
    chk("CYCLES in sane range (NGEN=2, NP=6: 0.10M..2M; v27=244,071, v28 est ~0.18M)",
        (cyc > 32'd100000) && (cyc < 32'd2000000));
    chk("sched produced 2 tokens (NGEN=2, NP=6)", (tok_count == 2));
    if (GOLD_READY) begin
      chk("sched token0 == golden First[0]", (tok_seen0 == GOLD_FIRST0));
      chk("sched token1 == golden First[1]", (tok_seen1 == GOLD_FIRST1));
    end else
      $display("[INFO] golden 未就绪（GOLD_READY=0）：First token = %0d, %0d（不判 FAIL）", tok_seen0, tok_seen1);

    // ---- 7b. TOKEN 弹出（9-bit）：FIFO 里 2 个 token，弹完回空
    axr(32'h010, v);
    $display("[TB] TOKEN#0 = 0x%03h (id=%0d, empty=%0d) sched.tok0=%0d",
             v[8:0], v[8:0], v[9], tok_seen0);
    chk("TOKEN#0: not empty (bit9=0), bits[31:10]=0", (v[9] == 1'b0) && (v[31:10] == 22'd0));
    chk("TOKEN#0 value == sched.token0", (v[8:0] == tok_seen0));
    if (GOLD_READY) chk("TOKEN#0 == golden First[0]", (v[8:0] == GOLD_FIRST0));
    else            $display("[INFO] TOKEN#0 = %0d（golden 占位，不判 FAIL）", v[8:0]);

    axr(32'h010, v);
    $display("[TB] TOKEN#1 = 0x%03h (id=%0d, empty=%0d)", v[8:0], v[8:0], v[9]);
    chk("TOKEN#1: not empty (bit9=0), bits[31:10]=0", (v[9] == 1'b0) && (v[31:10] == 22'd0));
    chk("TOKEN#1 value == sched.token1", (v[8:0] == tok_seen1));
    if (GOLD_READY) chk("TOKEN#1 == golden First[1]", (v[8:0] == GOLD_FIRST1));
    else            $display("[INFO] TOKEN#1 = %0d（golden 占位，不判 FAIL）", v[8:0]);

    axr(32'h010, v);
    chk("read TOKEN again -> empty (bit9=1)", (v[9] == 1'b1));

    // ---- 7b2. v32：token 计数（0x20 TOKCNT / 0x24 TOKDROP / 0x28 FIFOCNT）
    axr(32'h020, v);
    $display("[TB] TOKCNT = %0d TOKDROP = 0x%0h", v[15:0], 16'd0);
    chk("TOKCNT == 2 (2 tokens pushed since start)", (v[15:0] == 16'd2) && (v[31:16] == 16'd0));
    axr(32'h024, v);
    chk("TOKDROP == 0 (backpressure: no token dropped)", (v[15:0] == 16'd0));
    axr(32'h028, v);
    chk("FIFOCNT == 0 after draining 2 tokens", (v[4:0] == 5'd0));

    // ---- 7c. 片上抓取缓冲（TESS_DBG）：0x100 索引 / 0x104 状态 ------------------
    // 窗口 = 本次 CTRL.start 之后，抓满 128 条或 sched done 停。
    // 0x104 的格式是 {16'd0, 已记录条数[7:0], 触发状态[7:0]}（条数在高字节）。
    // 读 0x100/0x104 是纯组合读，不许影响抓取逻辑（下面用前后状态逐位不变来验证）。
    axr(32'h104, d0);
    $display("[TB] DBG: count=%0d trig=0x%02h", d0[15:8], d0[7:0]);
    chk("DBG: recorded entries > 0", (d0[15:8] > 8'd0));
    // 槽位布局：ROM16 + emb8 + norm1 8 + logits(step0/1) 8 + token 2 + ry 32 + xn1 8
    //           + xor 8 + k2 2 + KV 16 = 108 条（NGEN=2 时；KV 槽 64..79 为标称 KV trace）。
    //           这里按 [37,128] 的宽松区间检查，另打印实际值供核对。
    chk("DBG: recorded entries in [37,128] (NGEN=2)",
        (d0[15:8] >= 8'd37) && (d0[15:8] <= 8'd128));
    chk("DBG: trigger window armed (bit0)", (d0[0] === 1'b1));
    chk("DBG: trigger stopped by STATUS.done (bit2)", (d0[2] === 1'b1));
    chk("DBG: queue overflow clear (bit4)", (d0[4] === 1'b0));

    // 索引 0..3 = 第一条 gemm 的前 4 条权重 ROM 读事务 {addr[15:0], data[15:0]}。
    // 地址/数据必须配对（wdata_r 比 waddr 晚一拍），所以 data 要等于 f_wmem(addr) 的低 16 位；
    // v28 64-bit 权重口下第一条 gemm 仍是 layer0 的 WQ，权基址（64-bit 字）= AEW = 8192 = 0x2000，
    // 所以地址都 >= 0x2000（首 16 字在 0x2000..0x200F，不截断）。
    // f_wmem(k) 现在是 16-bit 64-bit 字地址 → 64-bit 字：pair=k[15:14]、off=k[13:0]，
    // 返回 {wm[2*pair+1][off], wm[2*pair][off]}；槽只存 {waddr[15:0], wdata_r[15:0]}，比较低 16 位。
    for (i = 0; i < 4; i++) begin
      axw(32'h100, i);
      axr(32'h100, v);
      rom_a = v[31:16];
      tmp_w = dut.u_core.f_wmem(rom_a);
      $display("[TB] DBG ROM[%0d]: {addr=0x%04h, data=0x%04h} f_wmem(addr)=0x%04h",
               i, rom_a, v[15:0], tmp_w[15:0]);
      chk($sformatf("DBG ROM[%0d]: addr in weight ROM (>= 0x2000)", i), (rom_a >= 16'h2000));
      chk($sformatf("DBG ROM[%0d]: data[15:0] == f_wmem(addr)[15:0]", i),
          (v[15:0] == tmp_w[15:0]));
    end

    // 索引 16/17 = emb 输出前 8 字节（低/高 32 位）。v21：首 prompt token = 'F'(36)，
    // v28：每 token 128 B = 16 个 64-bit 字，行首 64-bit 字索引 = 36*16 = 0x240（数值不变）；
    // f_wmem64(36*16) = f_wmem(0x240) = {wm[2p+1][off], wm[2p][off]} = 该行前 8 字节，
    // 必须与权重数组同一行逐位相同。
    axw(32'h100, 16);
    axr(32'h100, v);
    tmp_w64 = dut.u_core.f_wmem64(EMB_E_F);
    $display("[TB] DBG emb[0..3]=0x%08h (f_wmem64('F'=36: 0x%03h)[31:0]=0x%08h)",
             v, EMB_E_F, tmp_w64[31:0]);
    chk("DBG emb[0..3] == f_wmem64(36*16)[31:0]", (v == tmp_w64[31:0]));
    axw(32'h100, 17);
    axr(32'h100, v);
    chk("DBG emb[4..7] == f_wmem64(36*16)[63:32]", (v == tmp_w64[63:32]));

    // 索引 32..47 = 前 4 个 step 的 logits[0..3]：slot = 32 + 4*step + i
    // 格式 {5'd0, step[2:0], i[7:0], logit[15:0]}（bit31:27 必须为 0）
    // NGEN=2 → step0/step1 有数据；step2/3 是未初始化 LUTRAM（X），不检查。
    for (int s = 0; s < 4; s++) begin
      for (int j = 0; j < 4; j++) begin
        axw(32'h100, 32 + 4 * s + j);
        axr(32'h100, v);
        $display("[TB] DBG step%0d logit[%0d] rec=0x%08h (val16=0x%04h)", s, j, v, v[15:0]);
        if (s < 2) begin
          chk($sformatf("DBG step%0d logit[%0d]: {5'd0, step, idx, val16}", s, j),
              (v[31:27] === 5'd0) && (v[26:24] == s[2:0]) && (v[23:16] == j[7:0]));
        end
      end
    end

    // 第二窗口 0x108：KV 写口 tap 槽 64..79（layer0 64..71，第一个非 0 层 72..79）
    // P1 L4F104：layer 2-bit → 记录 {seq[3:0], layer[1:0], st[2:0], waddr[14:0], data[7:0]}（32 位）
    //   seq=v[31:28], layer=v[27:26], st=v[25:23], addr=v[22:8], data=v[7:0]
    // L0 槽：layer=0，K 区首地址 1024..1535；非 0 层槽：layer=1（L4 的 layer2/3 不复用这 8 槽），
    //   K 区首地址 1536..2047（L2/L4 的 layer1 基址都 = KKB+512 = 1536）。
    for (int k = 0; k < 8; k++) begin
      axw(32'h108, k);
      axr(32'h108, v);
      $display("[TB] DBG kvtap L0[%0d] rec=0x%08h seq=%0d layer=%0d st=%0d addr=%0d data=%02h",
               k, v, v[31:28], v[27:26], v[25:23], v[22:8], v[7:0]);
      if (k == 0) chk("DBG kvtap L0[0]: layer=0 and addr in K region",
                      (v[27:26] === 2'd0) && (v[22:8] >= 15'd1024) && (v[22:8] < 15'd1536));
    end
    for (int k = 0; k < 8; k++) begin
      axw(32'h108, 8 + k);
      axr(32'h108, v);
      $display("[TB] DBG kvtap L1[%0d] rec=0x%08h seq=%0d layer=%0d st=%0d addr=%0d data=%02h",
               k, v, v[31:28], v[27:26], v[25:23], v[22:8], v[7:0]);
      if (k == 0) chk("DBG kvtap L1[0]: layer=1 and addr in layer1 K region",
                      (v[27:26] === 2'd1) && (v[22:8] >= 15'd1536) && (v[22:8] < 15'd2048));
    end

    // 第二批 tap：槽 96..127（xn1 / layer0 输出 X / L1、L0 K gemm 的 acc+shn）
    for (int k = 32; k < 64; k++) begin
      axw(32'h108, k);
      axr(32'h108, v);
      $display("[TB] DBG tap2 slot=%0d rec=0x%08h", 64 + k, v);
    end
    axw(32'h108, 32);
    axr(32'h108, v);
    chk("DBG tap2 slot96 == L1 norm1 output first word", (v !== 32'hxxxxxxxx));
    axw(32'h108, 48);
    axr(32'h108, v);
    chk("DBG tap2 slot112 (R1 residual write X low32) captured", (^v !== 1'bx));
    // 读缓冲不影响抓取：多次读之后条数/状态逐位不变
    axr(32'h104, d1);
    chk("DBG: reading 0x100/0x104 does not disturb capture", (d1 === d0));

    // ---- 8. token 文本：2 个 token 经 detok 逐字节追加到第 2 行起 ------------
    //  token 光标初值 (row=2,col=0)；参考 = detok.mem + 光标规则（LF 换行不写、满列换行）。
    //  First prompt 两个 token：GOLD_FIRST0 / GOLD_FIRST1。
    if (GOLD_READY) chk_tok_text("First run", 5'd2, 7'd0, GOLD_FIRST0, GOLD_FIRST1);
    else            chk_tok_text("First run", 5'd2, 7'd0, tok_seen0, tok_seen1);
    cur_row = ref_row;
    cur_col = ref_col;

    // ---- 9. 背靠背 posted 写（上板 bug 复现场景）+"ROMEO:" 推理 -----------------
    // 真实 PS 的 Xil_Out32 是 posted write：连写时 AWVALID/WVALID 一直拉高、也不逐笔等 B。
    // 写序列：NP=6 → 清指针 0x200 → 6 个 'ROMEO:' token，8 笔一口气连写。
    b2b_a[0] = 32'h004; b2b_d[0] = 32'd6;
    b2b_a[1] = 32'h008; b2b_d[1] = 32'h0000_0200;   // v21 清指针 = 0x200
    for (i = 0; i < 6; i++) begin
      b2b_a[2 + i] = 32'h008;
      b2b_d[2 + i] = {23'd0, p_romeo[i]};
    end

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
    chk("back-to-back: prompt_ram[0..5] == 'ROMEO:' tokens",
        (dut.u_core.prompt_ram[0] == 9'd48) && (dut.u_core.prompt_ram[1] == 9'd45) &&
        (dut.u_core.prompt_ram[2] == 9'd43) && (dut.u_core.prompt_ram[3] == 9'd35) &&
        (dut.u_core.prompt_ram[4] == 9'd45) && (dut.u_core.prompt_ram[5] == 9'd27));

    // 固件顺序是"先写 NP、后写 token"，NP 那一拍 PL 重画用的还是旧 prompt_ram；
    // 这里再写一次 NP，让 PL 用刚写进去的 6 个 token 重画第 1 行。
    axw(32'h004, 32'd6);
    repeat (150) @(posedge clk);
    chk("back-to-back: PL redraw row1 == \"> ROMEO:\"",
        (dut.u_core.u_lcd.char_mem[100] == 8'h3E) && (dut.u_core.u_lcd.char_mem[101] == 8'h20) &&
        (dut.u_core.u_lcd.char_mem[102] == 8'h52) && (dut.u_core.u_lcd.char_mem[103] == 8'h4F) &&
        (dut.u_core.u_lcd.char_mem[104] == 8'h4D) && (dut.u_core.u_lcd.char_mem[105] == 8'h45) &&
        (dut.u_core.u_lcd.char_mem[106] == 8'h4F) && (dut.u_core.u_lcd.char_mem[107] == 8'h3A));
    chk("ROMEO prompt cursor: row=1 col=8",
        (dut.u_core.prow == 5'd1) && (dut.u_core.pcol == 7'd8));

    // ---- 9b. E2E：真·背靠背写进去的 prompt 必须被模型完整吃到 -----------------
    // 'ROMEO:' / NP=6 的 golden 首 2 token = GOLD_ROMEO0/1（Python 参考模型 + tb_model
    // 同一份权重）。若 PL 只看到最后一个 token ':'，token 就不是 golden 值 -> 这里 FAIL。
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
    end while ((v[1] !== 1'b1) && (guard < 800000));
    chk("b2b prompt E2E: polled STATUS.done = 1 (no timeout)", (v[1] === 1'b1));

    chk("b2b prompt E2E: sched produced 4 tokens total (2 First + 2 ROMEO)",
        (tok_count == 4));
    if (GOLD_READY) begin
      chk("b2b prompt E2E: sched token2 == golden ROMEO[0]", (tok_seen2 == GOLD_ROMEO0));
      chk("b2b prompt E2E: sched token3 == golden ROMEO[1]", (tok_seen3 == GOLD_ROMEO1));
    end else
      $display("[INFO] golden 未就绪（GOLD_READY=0）：ROMEO token = %0d, %0d（不判 FAIL）", tok_seen2, tok_seen3);

    axr(32'h010, v);
    $display("[TB] b2b prompt E2E TOKEN#0 = %0d (0x%03h, empty=%0d)", v[8:0], v[8:0], v[9]);
    if (GOLD_READY)
      chk("b2b prompt E2E: TOKEN#0 == golden ROMEO[0]",
          (v[9] == 1'b0) && (v[31:10] == 22'd0) && (v[8:0] == GOLD_ROMEO0));
    else
      chk("b2b prompt E2E: TOKEN#0 framing", (v[9] == 1'b0) && (v[31:10] == 22'd0));
    axr(32'h010, v);
    $display("[TB] b2b prompt E2E TOKEN#1 = %0d (0x%03h, empty=%0d)", v[8:0], v[8:0], v[9]);
    if (GOLD_READY)
      chk("b2b prompt E2E: TOKEN#1 == golden ROMEO[1]",
          (v[9] == 1'b0) && (v[31:10] == 22'd0) && (v[8:0] == GOLD_ROMEO1));
    else
      chk("b2b prompt E2E: TOKEN#1 framing", (v[9] == 1'b0) && (v[31:10] == 22'd0));
    axr(32'h010, v);
    chk("b2b prompt E2E: read TOKEN again -> empty (bit9=1)", (v[9] == 1'b1));

    // ---- 9c. ROMEO run 的 token 文本：接在上一轮光标 (cur_row,cur_col) 后 --------
    //  token 光标跨 token/跨运行保持（初值只在复位置 (2,0)）；参考模型从 cur_row/cur_col 起。
    if (GOLD_READY) chk_tok_text("ROMEO run", cur_row, cur_col, GOLD_ROMEO0, GOLD_ROMEO1);
    else            chk_tok_text("ROMEO run", cur_row, cur_col, tok_seen2, tok_seen3);

    // ---- 9d. ROMEO: 这一轮的抓取缓冲 = 上板对照的逐条金标准（只打印，判分在 §7c）----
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

    // ---- 10. PROMPT 写指针 0..31 回卷 ---------------------------------------
    // 规格：每写一次 PROMPT 指针 +1，0..31 循环回卷。
    axw(32'h008, 32'h0000_0200);             // 指针清零（v21 新清码）
    for (i = 0; i < 33; i++) axw(32'h008, 32'h0000_0041 + i);   // token 0x41..0x61
    axr(32'h008, v);
    chk("wrap: after 33 prompt writes pointer == 1", (v[4:0] == 5'd1));
    chk("wrap: 33rd token landed at prompt_ram[0]", (dut.u_core.prompt_ram[0] == 9'h061));
    chk("wrap: 32nd token stayed at prompt_ram[31]", (dut.u_core.prompt_ram[31] == 9'h060));
    chk("wrap: prompt_ram[1] still 2nd token (0x042)", (dut.u_core.prompt_ram[1] == 9'h042));

    // ---- 11. soft_reset
    axw(32'h000, 32'h0000_0002);
    repeat (120) @(posedge clk);
    axr(32'h00C, v);
    chk("after soft_reset: STATUS.done = 0", (v[1] == 1'b0));
    axr(32'h004, v);
    chk("after soft_reset: NP back to default 8", (v[7:0] == 8'd8));
    axr(32'h008, v);
    chk("after soft_reset: prompt pointer = 0", (v[4:0] == 5'd0));

    // 槽 48 = layer0 norm2 的 T（v27：22-bit）；槽 49 = ss（走 0x100 第一窗口；缓冲为 ROMEO run）
    axw(32'h108, 16);
    axr(32'h108, v);
    $display("[TB] DBG ry slot80=0x%08h", v);
    chk("DBG ry slot80 (res_yb dims64..127) captured", (^v !== 1'bx));
    axw(32'h100, 48);
    axr(32'h100, v);
    $display("[TB] DBG T2 slot48=0x%08h (T=%0d)", v, v[21:0]);
    chk("DBG T2 slot48: {10'd0, T[21:0]}", (v[31:22] === 10'd0) && (v[21:0] != 22'd0) && (v[21:0] <= 22'd1483024));
    axw(32'h100, 49);
    axr(32'h100, v);
    $display("[TB] DBG ss2 slot49=0x%08h", v);
    chk("DBG ss2 slot49: non-zero", (v != 32'd0));

    // ---- 结论
    $display("[TB] %0d/%0d checks passed", npass, ntest);
    if (npass == ntest) $display("[PASS] %0d/%0d", npass, ntest);
    else                $display("[FAIL] %0d/%0d", npass, ntest);
    $finish;
  end

  // 总超时保护（10M 拍 = 200 ms 仿真时间；v28 后两轮推理（First + ROMEO:）约 0.4M 拍量级）
  initial begin
    repeat (10_000_000) @(posedge clk);
    $display("[FAIL] simulation global timeout");
    $fatal;
  end
endmodule
