// =============================================================================
//  uart_rx.sv —— 8N1 串口接收（默认 115200 @ 50 MHz），16 倍过采样 + 中点采样
//
//  帧格式：1 起始位(0) + 8 数据位(LSB 先) + 1 停止位(1)，无校验。
//  采样：把 1 个位分成 16 个 oversample tick（每 tick = CLKS_PER_BIT/16 = 27 拍），
//        起始沿检测后对齐 tick 栅格，在第 8 个 tick（位中点）采样，
//        第 15 个 tick 结束该位。位中点采样对时钟偏差与毛刺都有余量。
//
//  信号：rx 先过 2 级同步器；rx_done 是单拍脉冲，同一拍 rx_data 有效。
// =============================================================================
`timescale 1ns / 1ps

module uart_rx #(
    parameter int unsigned CLK_FREQ = 50_000_000,
    parameter int unsigned BAUD     = 115_200
) (
    input  logic       clk,
    input  logic       rst_n,       // 低有效
    input  logic       rx,          // 串行输入，空闲为 1
    output logic [7:0] rx_data,
    output logic       rx_done,     // 收到一字节的单拍脉冲
    output logic       rx_busy
);

    localparam int unsigned CLKS_PER_BIT = CLK_FREQ / BAUD;        // 434
    localparam logic [5:0]  OS_TICK      = 6'd27;                 // CLKS_PER_BIT/16
    localparam logic [4:0]  OS_MID       = 5'd8;                  // 位中点 tick

    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_START = 2'd1,
        S_DATA  = 2'd2,
        S_STOP  = 2'd3
    } state_t;

    state_t     state;
    logic [1:0] rx_sync;        // 两级同步
    logic [5:0] tcnt;           // 0 .. OS_TICK-1，产生 tick
    logic [4:0] os_cnt;         // 0 .. 15，一位内第几个 tick
    logic [2:0] bit_cnt;        // 0..7
    logic [7:0] shreg;

    wire rx_bit = rx_sync[1];
    wire tick   = (tcnt == OS_TICK - 6'd1);

    // ---- 输入同步器 ----
    always_ff @(posedge clk) begin
        if (!rst_n) rx_sync <= 2'b11;
        else        rx_sync <= {rx_sync[0], rx};
    end

    // ---- tick 产生器：空闲态清零，保证起始沿后第一个 tick 精确 ----
    always_ff @(posedge clk) begin
        if (!rst_n)               tcnt <= 6'd0;
        else if (state == S_IDLE) tcnt <= 6'd0;
        else if (tick)            tcnt <= 6'd0;
        else                      tcnt <= tcnt + 6'd1;
    end

    // ---- 接收状态机 ----
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state   <= S_IDLE;
            os_cnt  <= 5'd0;
            bit_cnt <= 3'd0;
            shreg   <= 8'd0;
        end else begin
            case (state)
                // ----------------------------------------------------------
                S_IDLE: begin
                    os_cnt  <= 5'd0;
                    bit_cnt <= 3'd0;
                    if (!rx_bit)                 // 起始位下降沿
                        state <= S_START;
                end
                // ----------------------------------------------------------
                S_START: begin
                    if (tick) begin
                        if (os_cnt == 5'd15) begin        // 位边界 -> 数据位 0
                            os_cnt  <= 5'd0;
                            bit_cnt <= 3'd0;
                            state   <= S_DATA;
                        end else begin
                            // 中点复核：仍为 0 才是真起始位，否则是毛刺
                            if (os_cnt == OS_MID && rx_bit)
                                state <= S_IDLE;
                            os_cnt <= os_cnt + 5'd1;
                        end
                    end
                end
                // ----------------------------------------------------------
                S_DATA: begin
                    if (tick) begin
                        if (os_cnt == OS_MID)         // 位中点采样
                            shreg[bit_cnt] <= rx_bit;
                        if (os_cnt == 5'd15) begin
                            os_cnt <= 5'd0;
                            if (bit_cnt == 3'd7)
                                state <= S_STOP;
                            else
                                bit_cnt <= bit_cnt + 3'd1;
                        end else begin
                            os_cnt <= os_cnt + 5'd1;
                        end
                    end
                end
                // ----------------------------------------------------------
                S_STOP: begin
                    if (tick) begin
                        if (os_cnt == 5'd15) begin
                            os_cnt <= 5'd0;
                            state  <= S_IDLE;
                        end else begin
                            os_cnt <= os_cnt + 5'd1;
                        end
                    end
                end
                // ----------------------------------------------------------
                default: state <= S_IDLE;
            endcase
        end
    end

    // ---- 输出：停止位中点锁存数据并给出单拍 done ----
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rx_data <= 8'd0;
            rx_done <= 1'b0;
        end else begin
            rx_done <= 1'b0;
            if (tick && (state == S_STOP) && (os_cnt == OS_MID)) begin
                rx_data <= shreg;
                rx_done <= 1'b1;
            end
        end
    end

    assign rx_busy = (state != S_IDLE);

endmodule
