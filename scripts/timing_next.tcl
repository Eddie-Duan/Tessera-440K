# Tessera-440K · 下一层违例（排除已定位的 sc_val 锥形域）
set root [file normalize [file join [file dirname [info script]] ..]]
set dcp  [file join $root results synth post_synth.dcp]
if {[llength $argv] >= 1} { set dcp [lindex $argv 0] }

open_checkpoint $dcp

# slack 在 (-8, +2) 之间的最差路径：即去掉 -9.016 那条后的第二名及之后
report_timing -max_paths 40 -nworst 40 -unique_pins -slack_greater_than -8.0 \
  -file [file join $root results timing_paths_next.rpt]

puts "=== NEXT PROBE DONE ==="
