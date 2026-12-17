# probe4：6 个 16,384×32 数组并行读 + 2 位组 mux → 64-bit 口（验证 16K 深度数组的块数）
set root "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
set outdir "$root/results/synth_int8rom4"
file mkdir $outdir
cd $root
read_verilog -sv "$root/scripts/int8rom_probe4/probe4.sv"
synth_design -top rom4_probe -part xc7z020clg400-2 -mode out_of_context
report_utilization -file "$outdir/util.rpt"
puts "PROBE4 RAMB36=[llength [get_cells -hier -filter {REF_NAME =~ RAMB36*}]] RAMB18=[llength [get_cells -hier -filter {REF_NAME =~ RAMB18*}]] LUT=[llength [get_cells -hier -filter {REF_NAME =~ LUT*}]]"
