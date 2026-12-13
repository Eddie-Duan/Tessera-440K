# v10 上板：dump 槽 96..127（layer1 norm 输出 / layer0 输出 / K gemm shn+acc）
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v10.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
mw 0x43C00000 2
after 300
mw 0x43C00004 8
mw 0x43C00008 0x100
foreach b {122 122 122 122 122 122 122 122} { mw 0x43C00008 $b }
mw 0x43C00000 1
for {set i 0} {$i < 4000} {incr i} { if {[rd 0x43C0000C] & 0x2} { break }; after 1 }
puts [format "DBG104=%08x" [rd 0x43C00104]]
for {set k 32} {$k < 64} {incr k} {
    mw 0x43C00108 $k
    puts [format "BOARDT2 slot=%d rec=%08x" [expr {64+$k}] [rd 0x43C00108]]
}
puts "BOARD_T2_DONE"
exit
