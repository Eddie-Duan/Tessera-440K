# Tessera-440K · 时序探测（直接打开 post_synth.dcp，不重跑综合）
# 用法：vivado.bat -mode batch -source scripts\timing_probe.tcl [-tclargs <dcp> <outrpt>]
# 产物：results/timing_paths.rpt（默认）

set root [file normalize [file join [file dirname [info script]] ..]]
set dcp  [file join $root results synth post_synth.dcp]
set rpt  [file join $root results timing_paths.rpt]

if {[llength $argv] >= 1} { set dcp [lindex $argv 0] }
if {[llength $argv] >= 2} { set rpt [lindex $argv 1] }

open_checkpoint $dcp

# 最差 20 条 max（setup）路径
report_timing -max_paths 20 -nworst 20 -file $rpt

# 最差 20 条 max（setup）路径（按唯一目的引脚）
report_timing -max_paths 40 -nworst 40 -unique_pins \
  -file [file join $root results timing_paths_unique.rpt]

# 按路径组各取最差若干（便于看是不是只有一处违例）
report_timing -max_paths 10 -nworst 10 -sort_by group \
  -file [file join $root results timing_paths_groups.rpt]

# 汇总
report_timing_summary -file [file join $root results timing_paths_summary.rpt]

puts "=== TIMING PROBE DONE ==="
