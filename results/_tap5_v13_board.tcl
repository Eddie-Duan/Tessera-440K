# v13 上板：槽 80..95 = Q_CP2 拷贝 dims 64..127；槽 112..127 = R1 残差写 X dims 0..63；槽 48/49 = ksh/ss
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v13.bit"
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
for {set k 16} {$k < 32} {incr k} {
    mw 0x43C00108 $k
    puts [format "BOARDCP slot=%d rec=%08x" [expr {64+$k}] [rd 0x43C00108]]
}
for {set k 48} {$k < 64} {incr k} {
    mw 0x43C00108 $k
    puts [format "BOARDR1 slot=%d rec=%08x" [expr {64+$k}] [rd 0x43C00108]]
}
for {set k 48} {$k < 50} {incr k} {
    mw 0x43C00100 $k
    puts [format "BOARDK slot=%d rec=%08x" $k [rd 0x43C00100]]
}
puts "BOARD_V13_DONE"
exit
