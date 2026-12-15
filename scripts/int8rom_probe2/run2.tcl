# Remaining probe2 modes: 5=512x128 plain, 10=XPM 24608x128, 11=XPM 49216x64, 12=XPM 32768x96
set root "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
set outdir "$root/results/synth_int8rom2"
file mkdir $outdir
cd $root
foreach mode {5 10 11 12} {
  puts "=== MODE $mode START ==="
  read_verilog -sv "$root/scripts/int8rom_probe2/probe2.sv"
  synth_design -top rom_probe2 -part xc7z020clg400-2 -mode out_of_context -generic "MODE=$mode"
  report_utilization -file "$outdir/util_mode$mode.rpt"
  puts "MODE=$mode RAMB36=[llength [get_cells -hier -filter {REF_NAME =~ RAMB36*}]] RAMB18=[llength [get_cells -hier -filter {REF_NAME =~ RAMB18*}]] LUT=[llength [get_cells -hier -filter {REF_NAME =~ LUT*}]]"
  puts "=== MODE $mode DONE ==="
  close_design
  remove_files [get_files]
}
puts "=== ALL MODES DONE ==="
