// probe4?64-bit ????? A ?? 6 ? 16,384?32 ??????? + 2 ???? mux?
// ????? 16,384?32 ????? 16K?2 ?????16 ?/?? ? 6?16 = 96 ? RAMB36??
//       ??? 64-bit/? ???49,152 ? 64-bit ? = 393,216 B???? BRAM ???
//   waddr = {pair[1:0], off[13:0]}?pair 0?{wa1,wa0}?1?{wa3,wa2}?2?{wa5,wa4}
module rom4_probe (
  input  logic        clk,
  input  logic [15:0] waddr,
  output logic [63:0] wdata
);
  (* rom_style = "block" *) logic [31:0] wa0 [0:16383];
  (* rom_style = "block" *) logic [31:0] wa1 [0:16383];
  (* rom_style = "block" *) logic [31:0] wa2 [0:16383];
  (* rom_style = "block" *) logic [31:0] wa3 [0:16383];
  (* rom_style = "block" *) logic [31:0] wa4 [0:16383];
  (* rom_style = "block" *) logic [31:0] wa5 [0:16383];

  initial begin
    $readmemh("results/synth_int8rom4/wa0.mem", wa0);
    $readmemh("results/synth_int8rom4/wa1.mem", wa1);
    $readmemh("results/synth_int8rom4/wa2.mem", wa2);
    $readmemh("results/synth_int8rom4/wa3.mem", wa3);
    $readmemh("results/synth_int8rom4/wa4.mem", wa4);
    $readmemh("results/synth_int8rom4/wa5.mem", wa5);
  end

  logic [31:0] q0, q1, q2, q3, q4, q5;
  logic [1:0]  sel_r;
  always_ff @(posedge clk) begin
    q0    <= wa0[waddr[13:0]];
    q1    <= wa1[waddr[13:0]];
    q2    <= wa2[waddr[13:0]];
    q3    <= wa3[waddr[13:0]];
    q4    <= wa4[waddr[13:0]];
    q5    <= wa5[waddr[13:0]];
    sel_r <= waddr[15:14];
  end
  assign wdata = (sel_r == 2'd0) ? {q1, q0} :
                 (sel_r == 2'd1) ? {q3, q2} : {q5, q4};
endmodule
