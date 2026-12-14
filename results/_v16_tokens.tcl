# v16 上板：抓完整 token 序列（边跑边抽 16 深 FIFO）
# 用法: 脚本内改 prompt（默认 zzzzzzzz）
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc run_prompt {name bytes np} {
    mw 0x43C00000 2
    after 300
    mw 0x43C00004 $np
    mw 0x43C00008 0x100
    foreach b $bytes { mw 0x43C00008 $b }
    mw 0x43C00000 1
    set toks {}
    set done 0
    for {set i 0} {$i < 4000} {incr i} {
        set v [rd 0x43C00010]
        if {!($v & 0x100)} { lappend toks [expr {$v & 0xFF}] }
        if {($i % 8) == 0} {
            if {[rd 0x43C0000C] & 0x2} { set done 1; break }
        }
    }
    # 收尾：把 FIFO 抽干
    for {set j 0} {$j < 40} {incr j} {
        set w [rd 0x43C00010]
        if {$w & 0x100} { break }
        lappend toks [expr {$w & 0xFF}]
    }
    puts [format "TOKENS %s done=%d n=%d : %s" $name $done [llength $toks] $toks]
    puts [format "CYCLES %s = %d" $name [rd 0x43C00014]]
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v16.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
run_prompt zzzzzzzz {122 122 122 122 122 122 122 122} 8
run_prompt FirstNL {70 105 114 115 116 58 10 10} 8
puts "TOKENS_DONE"
exit
