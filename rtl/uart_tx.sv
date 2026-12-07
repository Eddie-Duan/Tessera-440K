// =============================================================================
//  uart_tx.sv —— 8N1 串口发送（默认 115200 @ 50 MHz）
//
//  帧格式：1 起始位(0) + 8 数据位(LSB 先) + 1 停止位(1)，无校验。
//  位宽：CLKS_PER_BIT = CLK_FREQ / BAUD（50MHz/115200 = 434，误差 +0.0065%）。
//
//  握手：tx_start 有效时若空闲则锁存 tx_data 并开始发送；
//        tx_busy 在发送期间为 1，停止位结束后拉低。
// =============================================================================
`timescale 1ns / 1ps

module uart_tx #(
    parameter int unsigned CLK_FREQ = 50_000_000,
    parameter int unsigned BAUD     = 115_200
) (
    input  logic       clk,
    input  logic       rst_n,       // 低有效
    input  logic       tx_start,    // 单拍启动脉冲
    input  logic [7:0] tx_data,
    output logic       tx,          // 串行输出，空闲为 1
    output logic       tx_busy
);

    localparam int unsigned CLKS_PER_BIT = CLK_FREQ / BAUD;   // 434

    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_START = 2'd1,
        S_DATA  = 2'd2,
        S_STOP  = 2'd3
    } state_t;

    state_t      state;
    logic [8:0]  baud_cnt;      // 0 .. CLKS_PER_BIT-1
    logic [3:0]  bit_cnt;       // 已移出/正在发送的数据位编号 0..8
    logic [7:0]  shreg;         // 待发送数据，shreg[0] 是下一位

    wire bit_end = (baud_cnt == CLKS_PER_BIT - 1);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            baud_cnt <= 9'd0;
            bit_cnt  <= 3'd0;
            shreg    <= 8'd0;
            tx       <= 1'b1;
            tx_busy  <= 1'b0;
        end else begin
            case (state)
                // ----------------------------------------------------------
                S_IDLE: begin
                    tx      <= 1'b1;
                    baud_cnt <= 9'd0;
                    bit_cnt  <= 4'd0;
                    if (tx_start) begin
                        shreg   <= tx_data;
                        tx_busy <= 1'b1;
                        tx      <= 1'b0;        // 起始位
                        state   <= S_START;
                    end
                end
                // ----------------------------------------------------------
                S_START: begin
                    tx <= 1'b0;
                    if (bit_end) begin
                        baud_cnt <= 9'd0;
                        tx       <= shreg[0];   // bit0
                        shreg    <= {1'b0, shreg[7:1]};
                        bit_cnt  <= 4'd1;
                        state    <= S_DATA;
                    end else begin
                        baud_cnt <= baud_cnt + 9'd1;
                    end
                end
                // ----------------------------------------------------------
                S_DATA: begin
                    if (bit_end) begin
                        baud_cnt <= 9'd0;
                        if (bit_cnt == 4'd8) begin   // bit7 已发完
                            tx      <= 1'b1;         // 停止位
                            state   <= S_STOP;
                        end else begin
                            tx      <= shreg[0];
                            shreg   <= {1'b0, shreg[7:1]};
                            bit_cnt <= bit_cnt + 4'd1;
                        end
                    end else begin
                        baud_cnt <= baud_cnt + 9'd1;
                    end
                end
                // ----------------------------------------------------------
                S_STOP: begin
                    tx <= 1'b1;
                    if (bit_end) begin
                        baud_cnt <= 9'd0;
                        tx_busy  <= 1'b0;
                        state    <= S_IDLE;
                    end else begin
                        baud_cnt <= baud_cnt + 9'd1;
                    end
                end
                // ----------------------------------------------------------
                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
