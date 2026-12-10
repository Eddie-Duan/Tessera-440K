# Tessera-440K · Vivado 批处理综合（非工程模式）
# 用法：D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\build.tcl
# 产物：results/synth/ 下的综合报告与利用率

set root      [file normalize [file join [file dirname [info script]] ..]]
set part      "xc7z020clg400-2"
set outdir    [file join $root results synth]
file mkdir $outdir

# 源码：先读参数包，再读 RTL
set srcs [concat \
  [glob -nocomplain [file join $root rtl "*.sv"]] \
]

set_property include_dirs [list [file join $root rtl]] [current_fileset]
read_verilog -sv $srcs
read_xdc [file join $root xdc tessera.xdc]

# 权重与字模（综合时作为 ROM 初值）
set memdir [file join $root mem]
foreach f {w.mem font.mem silu_lut.mem exp_lut.mem rope_cos.mem rope_sin.mem} {
  if {[file exists [file join $memdir $f]]} { add_files -norecurse [file join $memdir $f] }
}

synth_design -top tess_top -part $part -mode out_of_context
write_checkpoint -force [file join $outdir post_synth.dcp]
report_utilization  -file [file join $outdir utilization_synth.rpt]
report_timing_summary -file [file join $outdir timing_synth.rpt]
report_power        -file [file join $outdir power_synth.rpt]

puts "=== SYNTH DONE ==="

