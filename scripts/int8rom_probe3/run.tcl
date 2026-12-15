# probe3：3 个 32-bit ROM 并行读 + mux（与 tess_axil/tess_top 的改法一致）
set root "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
set outdir "$root/results/synth_int8rom3"
file mkdir $outdir
cd $root
read_verilog -sv "$root/scripts/int8rom_probe3/probe3.sv"
synth_design -top rom3_probe -part xc7z020clg400-2 -mode out_of_context
report_utilization -file "$outdir/util.rpt"
puts "PROBE3 RAMB36=[llength [get_cells -hier -filter {REF_NAME =~ RAMB36*}]] RAMB18=[llength [get_cells -hier -filter {REF_NAME =~ RAMB18*}]] LUT=[llength [get_cells -hier -filter {REF_NAME =~ LUT*}]]"
