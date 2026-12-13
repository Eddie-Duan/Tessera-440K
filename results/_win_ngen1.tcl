# NGEN=1 临时 bit：dump layer0 KV pos0..7（offsets 0..31）+ 抓取槽 32..47
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/results/bit_ngen1.bin"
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
for {set s 0} {$s < 4} {incr s} {
  for {set j 0} {$j < 4} {incr j} {
    mw 0x43C00100 [expr {32 + 4*$s + $j}]
    puts [format "NG1STEP step=%d i=%d rec=%08x" $s $j [rd 0x43C00100]]
  }
}
for {set rgn 2} {$rgn <= 3} {incr rgn} {
  for {set o 0} {$o < 32} {incr o} {
    mw 0x43C0010C [expr {(($rgn << 12) | $o)}]
    puts [format "NG1WIN r=%d off=%d lo=%08x hi=%08x" $rgn $o [rd 0x43C0010C] [rd 0x43C00110]]
  }
}
puts "NG1_DONE"
exit
