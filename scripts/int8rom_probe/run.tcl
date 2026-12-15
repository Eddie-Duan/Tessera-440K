# OOC BRAM probe for int8 weight ROM (run from project root):
#   python scripts/int8rom_probe/gen_mem.py
#   vivado -mode batch -source scripts/int8rom_probe/run.tcl
# Result (12/15): MODE 2 (28,736x64, current int4) = 64 RAMB36;
#                 MODE 0 (49,216x64, int8)        = 128 RAMB36.
# Vivado sizes a ROM to 2^ceil(log2(depth)): 28,736 -> 32,768 and 49,216 -> 65,536 words.
set root "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
set outdir "$root/results/synth_int8rom"
file mkdir $outdir
cd $root
foreach mode {2 0} {
  read_verilog -sv "$root/scripts/int8rom_probe/probe.sv"
  synth_design -top int8rom_probe -part xc7z020clg400-2 -mode out_of_context -generic "MODE=$mode"
  report_utilization -file "$outdir/util_mode$mode.rpt"
  puts "=== MODE $mode DONE ==="
  close_design
  remove_files [get_files]
}
puts "=== ALL MODES DONE ==="
