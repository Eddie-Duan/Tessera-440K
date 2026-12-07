set root "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
set outdir "$root/results/synth_norom"
file mkdir $outdir
set srcs [glob -nocomplain "$root/rtl/*.sv"]
set_property include_dirs [list "$root/rtl"] [current_fileset]
set_property verilog_define {NO_ROM} [current_fileset]
read_verilog -sv $srcs
read_xdc "$root/xdc/tessera.xdc"
synth_design -top tess_top -part xc7z020clg400-2 -mode out_of_context
report_utilization -file "$outdir/utilization.rpt"
report_timing_summary -file "$outdir/timing.rpt"
puts "=== NOROM SYNTH DONE ==="

