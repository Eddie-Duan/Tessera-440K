# v9 自证：tap 写入值 vs 内存实际值（绝对地址走 region 0，避开 layer 歧义）
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
# 绝对地址读 amem 字（region 0 = X 区，基址恒 0）
proc memabs {addr} {
  mw 0x43C0010C [expr {$addr}]
  return [rd 0x43C0010C]
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v9.bit"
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
# 1) tap 槽 64..79
for {set k 0} {$k < 16} {incr k} {
    mw 0x43C00108 $k
    set rec [rd 0x43C00108]
    set seq [expr {($rec >> 27) & 0xF}]
    set lay [expr {($rec >> 26) & 1}]
    set st [expr {($rec >> 23) & 7}]
    set ad [expr {($rec >> 8) & 0x7FFF}]
    set dt [expr {$rec & 0xFF}]
    set word [memabs $ad]
    puts [format "TAPVS slot=%d seq=%d layer=%d st=%d addr=%d tapdata=%02x memword=%08x membyte0=%02x MATCH=%s" \
          [expr {64+$k}] $seq $lay $st $ad $dt $word [expr {$word & 0xFF}] [expr {($word & 0xFF) == $dt ? "YES" : "NO"}]]
}
# 2) 绝对地址 dump：layer0 K 1024..1055、layer1 K 1536..1567（32 字）
for {set o 1024} {$o < 1056} {incr o} {
    puts [format "ABSKV lo=0 addr=%d word=%08x" $o [memabs $o]]
}
for {set o 1536} {$o < 1568} {incr o} {
    puts [format "ABSKV hi=0 addr=%d word=%08x" $o [memabs $o]]
}
puts "SELFPROOF_DONE"
exit
