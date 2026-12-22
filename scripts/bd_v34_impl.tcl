# v34 impl-only 重建：synth_1 已完成（20:54，dcp 在 prj/tessera_ps_v34/.../synth_1/），
# 上一轮 batch（20:55:31 launch impl_1 后）卡在 wait_on_run 且 impl 子进程未起来。
# 本脚本：open 工程 → (必要时 reset_run impl_1) → launch impl_1 → 报告 → 导出 xsa。
set proj_dir  "prj/tessera_ps_v34"
set proj_name "tessera_ps_v34"
set res_dir   "results/exp"
file mkdir [file join $res_dir synth_ps]
open_project [file join $proj_dir ${proj_name}.xpr]

if {[catch {launch_runs impl_1 -to_step write_bitstream -jobs 8} err]} {
  puts "launch failed: $err -> reset_run impl_1 后重试"
  reset_run impl_1
  launch_runs impl_1 -to_step write_bitstream -jobs 8
}
wait_on_run impl_1
set prog [get_property PROGRESS [get_runs impl_1]]
puts "=== impl_1 progress: $prog status: [get_property STATUS [get_runs impl_1]] ==="

open_run impl_1
report_utilization    -file [file join $res_dir synth_ps utilization_impl.rpt]
report_timing_summary -file [file join $res_dir synth_ps timing_impl.rpt]
set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
puts "=== post-impl WNS = $wns ns ==="
close_design

set bit [glob -nocomplain [file join $proj_dir ${proj_name}.runs impl_1 *.bit]]
if {[llength $bit] == 0} { error "没有生成 .bit" }
puts "=== BITSTREAM: [lindex $bit 0] ==="
set xsa [file join $proj_dir ${proj_name}.xsa]
if {[catch {write_hw_platform -fixed -include_bit -force $xsa} xsa_err]} {
  puts "WARNING: 导出 .xsa 失败：$xsa_err"
} else {
  puts "=== XSA: $xsa ==="
}
puts "=== BD IMPL DONE ==="
exit 0
