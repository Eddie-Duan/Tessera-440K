set root "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
set outdir "$root/results/synth_mem"
file mkdir $outdir
set_property include_dirs [list "$root/rtl"] [current_fileset]
read_verilog -sv "$root/rtl/mem_probe.sv"
synth_design -top mem_probe -part xc7z020clg400-2 -mode out_of_context
report_utilization -file "$outdir/utilization.rpt"
puts "=== MEM SYNTH DONE ==="
