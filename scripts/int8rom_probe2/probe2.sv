// Probe 2: BRAM cost of int8 weight ROM in *various word-width / depth*
// organisations, including XPM SPROM (to see whether Vivado maps wide words
// efficiently instead of the bit-sliced 32K x 1 mapping seen in probe 1).
//
//   MODE 0  : 32768 x 96  plain array  (12 B/word; 96 x 32K = 393,216 B = int8 emb+linears exactly)
//   MODE 1  : 30287 x 104 plain array  (13 B/word)
//   MODE 2  : 24608 x 128 plain array  (16 B/word)
//   MODE 3  : 49216 x 64  plain array  (8 B/word; probe1 MODE0 = 128 RAMB36)
//   MODE 4  : 43748 x 72  plain array  (9 B/word)
//   MODE 5  : 512 x 128   plain array  (single 512-deep tile test)
//   MODE 10 : XPM SPROM 24608 x 128
//   MODE 11 : XPM SPROM 49216 x 64
//   MODE 12 : XPM SPROM 32768 x 96
module rom_probe2 #(parameter int MODE = 0) (
  input  logic         clk,
  input  logic [15:0]  addr,
  output logic [127:0] q
);
  generate
    if (MODE == 0) begin : g0
      localparam int D = 32768, W = 96, AW = 15;
      (* rom_style = "block" *) logic [W-1:0] m [0:D-1];
      logic [W-1:0] qr;
      initial $readmemh("scripts/int8rom_probe2/m96.mem", m);
      always_ff @(posedge clk) qr <= m[addr[AW-1:0]];
      assign q = {{(128-W){1'b0}}, qr};
    end else if (MODE == 1) begin : g1
      localparam int D = 30287, W = 104, AW = 15;
      (* rom_style = "block" *) logic [W-1:0] m [0:D-1];
      logic [W-1:0] qr;
      initial $readmemh("scripts/int8rom_probe2/m104.mem", m);
      always_ff @(posedge clk) qr <= m[addr[AW-1:0]];
      assign q = {{(128-W){1'b0}}, qr};
    end else if (MODE == 2) begin : g2
      localparam int D = 24608, W = 128, AW = 15;
      (* rom_style = "block" *) logic [W-1:0] m [0:D-1];
      logic [W-1:0] qr;
      initial $readmemh("scripts/int8rom_probe2/m128.mem", m);
      always_ff @(posedge clk) qr <= m[addr[AW-1:0]];
      assign q = qr;
    end else if (MODE == 3) begin : g3
      localparam int D = 49216, W = 64, AW = 16;
      (* rom_style = "block" *) logic [W-1:0] m [0:D-1];
      logic [W-1:0] qr;
      initial $readmemh("scripts/int8rom_probe2/m64.mem", m);
      always_ff @(posedge clk) qr <= m[addr[AW-1:0]];
      assign q = {64'd0, qr};
    end else if (MODE == 4) begin : g4
      localparam int D = 43748, W = 72, AW = 16;
      (* rom_style = "block" *) logic [W-1:0] m [0:D-1];
      logic [W-1:0] qr;
      initial $readmemh("scripts/int8rom_probe2/m72.mem", m);
      always_ff @(posedge clk) qr <= m[addr[AW-1:0]];
      assign q = {{56{1'b0}}, qr};
    end else if (MODE == 5) begin : g5
      localparam int D = 512, W = 128, AW = 9;
      (* rom_style = "block" *) logic [W-1:0] m [0:D-1];
      logic [W-1:0] qr;
      initial $readmemh("scripts/int8rom_probe2/m512.mem", m);
      always_ff @(posedge clk) qr <= m[addr[AW-1:0]];
      assign q = qr;
    end else if (MODE == 10) begin : g10
      localparam int D = 24608, W = 128, AW = $clog2(D);
      logic [W-1:0] qr;
      xpm_memory_sprom #(
        .MEMORY_SIZE        (D * W),
        .MEMORY_PRIMITIVE   ("blockram"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_INIT_FILE   ("scripts/int8rom_probe2/m128.mem"),
        .USE_MEM_INIT       (1),
        .WAKEUP_TIME        ("disable_sleep"),
        .READ_DATA_WIDTH_A  (W),
        .ADDR_WIDTH_A       (AW),
        .READ_LATENCY_A     (1),
        .RST_MODE_A         ("SYNC")
      ) u_rom (
        .sleep          (1'b0),
        .clka           (clk),
        .rsta           (1'b0),
        .ena            (1'b1),
        .regcea         (1'b1),
        .addra          (addr[AW-1:0]),
        .injectsbiterra (1'b0),
        .injectdbiterra (1'b0),
        .douta          (qr),
        .sbiterra       (),
        .dbiterra       ()
      );
      assign q = qr;
    end else if (MODE == 11) begin : g11
      localparam int D = 49216, W = 64, AW = $clog2(D);
      logic [W-1:0] qr;
      xpm_memory_sprom #(
        .MEMORY_SIZE        (D * W),
        .MEMORY_PRIMITIVE   ("blockram"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_INIT_FILE   ("scripts/int8rom_probe2/m64.mem"),
        .USE_MEM_INIT       (1),
        .WAKEUP_TIME        ("disable_sleep"),
        .READ_DATA_WIDTH_A  (W),
        .ADDR_WIDTH_A       (AW),
        .READ_LATENCY_A     (1),
        .RST_MODE_A         ("SYNC")
      ) u_rom (
        .sleep          (1'b0),
        .clka           (clk),
        .rsta           (1'b0),
        .ena            (1'b1),
        .regcea         (1'b1),
        .addra          (addr[AW-1:0]),
        .injectsbiterra (1'b0),
        .injectdbiterra (1'b0),
        .douta          (qr),
        .sbiterra       (),
        .dbiterra       ()
      );
      assign q = {64'd0, qr};
    end else begin : g12
      localparam int D = 32768, W = 96, AW = $clog2(D);
      logic [W-1:0] qr;
      xpm_memory_sprom #(
        .MEMORY_SIZE        (D * W),
        .MEMORY_PRIMITIVE   ("blockram"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_INIT_FILE   ("scripts/int8rom_probe2/m96.mem"),
        .USE_MEM_INIT       (1),
        .WAKEUP_TIME        ("disable_sleep"),
        .READ_DATA_WIDTH_A  (W),
        .ADDR_WIDTH_A       (AW),
        .READ_LATENCY_A     (1),
        .RST_MODE_A         ("SYNC")
      ) u_rom (
        .sleep          (1'b0),
        .clka           (clk),
        .rsta           (1'b0),
        .ena            (1'b1),
        .regcea         (1'b1),
        .addra          (addr[AW-1:0]),
        .injectsbiterra (1'b0),
        .injectdbiterra (1'b0),
        .douta          (qr),
        .sbiterra       (),
        .dbiterra       ()
      );
      assign q = {{(128-W){1'b0}}, qr};
    end
  endgenerate
endmodule
