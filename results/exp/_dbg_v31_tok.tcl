# 诊断：v31 FirstNL token 丢失 —— 测 mrd 轮询延迟 + 记录每 token 到达时刻
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v31.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
# 1) 测 mrd 轮询耗时（FIFO 空，读 0x10 不会丢 token）
set t0 [clock milliseconds]
for {set i 0} {$i < 50} {incr i} { rd 0x43C00010 }
set t1 [clock milliseconds]
puts "DBG mrd50_ms=[expr {$t1-$t0}]"
set t0 [clock milliseconds]
for {set i 0} {$i < 50} {incr i} { mrd -force 0x43C00010 }
set t1 [clock milliseconds]
puts "DBG rawmrd50_ms=[expr {$t1-$t0}]"
# 2) FirstNL 3 次：记录 duration / token 数 / 序列
for {set att 1} {$att <= 3} {incr att} {
    mw 0x43C00000 2
    after 300
    mw 0x43C00004 6
    mw 0x43C00008 0x200
    foreach b {36 152 155 27 1 1} { mw 0x43C00008 $b }
    set t0 [clock milliseconds]
    mw 0x43C00000 1
    set toks {}
    for {set i 0} {$i < 1500} {incr i} {
        set v [rd 0x43C00010]
        if {!($v & 0x200)} { lappend toks [expr {$v & 0x1FF}] }
        if {[llength $toks] >= 48} { break }
    }
    set t1 [clock milliseconds]
    puts "DBG FirstNL att=$att ms=[expr {$t1-$t0}] n=[llength $toks] : $toks"
    after 500
}
# 3) zzzzzzzz 1 次对照
mw 0x43C00000 2
after 300
mw 0x43C00004 8
mw 0x43C00008 0x200
foreach b {86 86 86 86 86 86 86 86} { mw 0x43C00008 $b }
set t0 [clock milliseconds]
mw 0x43C00000 1
set toks {}
for {set i 0} {$i < 1500} {incr i} {
    set v [rd 0x43C00010]
    if {!($v & 0x200)} { lappend toks [expr {$v & 0x1FF}] }
    if {[llength $toks] >= 48} { break }
}
set t1 [clock milliseconds]
puts "DBG zzz ms=[expr {$t1-$t0}] n=[llength $toks] : $toks"
puts "DBG_DONE"
exit
