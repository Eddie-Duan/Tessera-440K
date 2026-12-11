# 板上大范围 dump：P 0..1023、KVK/KVV 0..31、X 0..63（v8 内存窗口）
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc dumpreg {rgn from to} {
  for {set o $from} {$o < $to} {incr o} {
    mw 0x43C0010C [expr {(($rgn << 12) | $o)}]
    puts [format "BOARDWIN r=%d off=%d lo=%08x hi=%08x" $rgn $o [rd 0x43C0010C] [rd 0x43C00110]]
  }
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v8.bit"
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
dumpreg 4 0 1024
dumpreg 2 0 32
dumpreg 3 0 32
dumpreg 0 0 64
puts "BOARD_BIG_DONE"
exit
