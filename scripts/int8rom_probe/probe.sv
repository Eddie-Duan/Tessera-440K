// Probe: BRAM cost of int8 weight ROM variants (out-of-context synth only).
// MODE=2 : current int4 packing, 28,736 x 64-bit words (16 nibbles/word) -> 64 RAMB36
// MODE=0 : int8 weights, 49,216 x 64-bit words (8 bytes/word)          -> 128 RAMB36
// MODE=1 : int8 weights, 43,748 x 72-bit words (9 bytes/word)          -> not run to completion (Vivado stuck)
// Run from project root after `python scripts/int8rom_probe/gen_mem.py`.
module int8rom_probe #(parameter int MODE = 0) (
  input  logic        clk,
  input  logic [15:0] addr,
  output logic [63:0] q64,
  output logic [71:0] q72
);
  localparam int W2 = 28736;
  localparam int W0 = 49216;
  localparam int W1 = 43748;
  (* rom_style = "block" *) logic [63:0] m2 [0:W2-1];
  (* rom_style = "block" *) logic [63:0] m0 [0:W0-1];
  (* rom_style = "block" *) logic [71:0] m1 [0:W1-1];
  initial begin
    $readmemh("scripts/int8rom_probe/rom64c.mem", m2);
    $readmemh("scripts/int8rom_probe/rom64.mem",  m0);
    $readmemh("scripts/int8rom_probe/rom72.mem",  m1);
  end
  if (MODE == 2) begin : g2
    always_ff @(posedge clk) q64 <= m2[addr];
    assign q72 = '0;
  end else if (MODE == 0) begin : g0
    always_ff @(posedge clk) q64 <= m0[addr];
    assign q72 = '0;
  end else begin : g1
    always_ff @(posedge clk) q72 <= m1[addr];
    assign q64 = '0;
  end
endmodule
