// =============================================================================
//  tb_uart.sv —— uart_tx + uart_rx 自发自收自检（115200 @ 50 MHz，8N1）
//
//  把 uart_tx.tx 直接接到 uart_rx.rx，交替发送 0x55 / 0xA5 各 3 字节（共 6 字节），
//  逐字节校验接收数据；同时测量起始位宽度验证 50MHz/115200 = 434 拍。
//
//  通过打印 "[PASS] n/n"，失败打印 "[FAIL] n/n" 并 $fatal。
// =============================================================================
`timescale 1ns / 1ps

module tb_uart;

    localparam int CLK_FREQ = 50_000_000;
    localparam int BAUD     = 115_200;
    localparam int CLKS_PER_BIT = CLK_FREQ / BAUD;      // 434
    localparam int N        = 6;                        // 0x55/0xA5 各 3 字节

    // ---------------------------------------------------------------- 时钟/复位
    logic clk = 1'b0;
    always #10 clk = ~clk;                              // 50 MHz

    logic rst_n;

    // ---------------------------------------------------------------- 连接
    logic       tx_start;
    logic [7:0] tx_data;
    logic       tx_line, tx_busy;
    logic [7:0] rx_data;
    logic       rx_done, rx_busy;

    uart_tx #(
        .CLK_FREQ (CLK_FREQ),
        .BAUD     (BAUD)
    ) u_tx (
        .clk      (clk),
        .rst_n    (rst_n),
        .tx_start (tx_start),
        .tx_data  (tx_data),
        .tx       (tx_line),
        .tx_busy  (tx_busy)
    );

    uart_rx #(
        .CLK_FREQ (CLK_FREQ),
        .BAUD     (BAUD)
    ) u_rx (
        .clk      (clk),
        .rst_n    (rst_n),
        .rx       (tx_line),        // 自发自收
        .rx_data  (rx_data),
        .rx_done  (rx_done),
        .rx_busy  (rx_busy)
    );

    // ---------------------------------------------------------------- 期望序列
    logic [7:0] exp_data [0:N-1] = '{8'h55, 8'hA5, 8'h55, 8'hA5, 8'h55, 8'hA5};

    int n_sent = 0;
    int n_recv = 0;
    int n_ok   = 0;
    int n_bad  = 0;

    // ---------------------------------------------------------------- 发送
    initial begin : stim
        rst_n    = 1'b0;
        tx_start = 1'b0;
        tx_data  = 8'd0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        for (int i = 0; i < N; i++) begin
            @(posedge clk);
            while (tx_busy) @(posedge clk);      // 等上一字节发完
            tx_data  <= exp_data[i];
            tx_start <= 1'b1;
            @(posedge clk);
            tx_start <= 1'b0;
            n_sent = n_sent + 1;
        end
    end

    // ---------------------------------------------------------------- 校验接收
    always @(posedge clk) begin
        if (rx_done) begin
            if (rx_data === exp_data[n_recv]) begin
                n_ok = n_ok + 1;
                $display("  [rx] #%0d 0x%02X 一致", n_recv, rx_data);
            end else begin
                n_bad = n_bad + 1;
                $display("  [rx] #%0d 0x%02X 期望 0x%02X 不一致", n_recv, rx_data, exp_data[n_recv]);
            end
            n_recv = n_recv + 1;
        end
    end

    // ---------------------------------------------------------------- 起始位宽度
    int  lo_cnt = 0;
    int  bit_width = -1;
    always @(posedge clk) begin
        if (rst_n) begin
            if (!tx_line) begin
                lo_cnt = lo_cnt + 1;
            end else begin
                if ((lo_cnt > 0) && (bit_width < 0)) bit_width = lo_cnt;
                lo_cnt = 0;
            end
        end
    end

    // ---------------------------------------------------------------- 收尾
    initial begin : done_check
        int total, pass;

        // 6 字节 x 10 位 x 434 拍 = 26040 拍，留足余量
        repeat (6 * 10 * CLKS_PER_BIT + 2000) @(posedge clk);

        total = 0; pass = 0;
        $display("");
        $display("========== UART 自发自收 实测 ==========");
        $display(" 发送字节数    : %0d (期望 %0d)", n_sent, N);
        $display(" 接收字节数    : %0d (期望 %0d)", n_recv, N);
        $display(" 一致/不一致   : %0d / %0d", n_ok, n_bad);
        $display(" 起始位宽度    : %0d 拍 (期望 %0d, 50MHz/115200)", bit_width, CLKS_PER_BIT);
        $display(" 波特率反算    : %0d bps", (bit_width > 0) ? (CLK_FREQ / bit_width) : 0);
        $display("---------------------------------------");

        total++; if (bit_width == CLKS_PER_BIT) pass++;
        $display(" [%s] 位宽 = %0d 拍 (期望 %0d)", (bit_width == CLKS_PER_BIT) ? "ok" : "NG",
                 bit_width, CLKS_PER_BIT);

        total++; if (n_sent == N) pass++;
        $display(" [%s] 发送 %0d 字节", (n_sent == N) ? "ok" : "NG", n_sent);

        total++; if (n_recv == N) pass++;
        $display(" [%s] 接收 %0d 字节", (n_recv == N) ? "ok" : "NG", n_recv);

        total++; if (n_ok == N) pass++;
        $display(" [%s] 数据一致 %0d/%0d", (n_ok == N) ? "ok" : "NG", n_ok, N);

        total++; if (n_bad == 0) pass++;
        $display(" [%s] 无错误字节 (%0d)", (n_bad == 0) ? "ok" : "NG", n_bad);

        $display("---------------------------------------");
        if (pass == total) begin
            $display("[PASS] %0d/%0d", pass, total);
            $finish;
        end else begin
            $display("[FAIL] %0d/%0d", pass, total);
            $fatal(1, "tb_uart checks failed");
        end
    end

endmodule
