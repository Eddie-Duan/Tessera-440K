# v18 上板：贪心（CTRL[2]=0）与采样（CTRL[2]=1, CTRL[3]=T2）完整 token 序列对照
# v18 = v16 权重 + 温度校准后的采样 RTL（T=1 shift=11, T=2 shift=12）；贪心应与 v16 金标逐位一致；采样前 8 token 应与 tb_sample 一致（T=1: 101 32 116 104 101 32 115 101；T=2: 101 32 116 104 101 32 114 101）
# 用法: xsdb.bat -source results/_v18_board_all.tcl
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc run_prompt {name bytes np ctrl} {
    mw 0x43C00000 2
    after 300
    mw 0x43C00004 $np
    mw 0x43C00008 0x100
    foreach b $bytes { mw 0x43C00008 $b }
    mw 0x43C00000 $ctrl
    set toks {}
    set done 0
    for {set i 0} {$i < 4000} {incr i} {
        set v [rd 0x43C00010]
        if {!($v & 0x100)} { lappend toks [expr {$v & 0xFF}] }
        if {($i % 8) == 0} {
            if {[rd 0x43C0000C] & 0x2} { set done 1; break }
        }
    }
    for {set j 0} {$j < 40} {incr j} {
        set w [rd 0x43C00010]
        if {$w & 0x100} { break }
        lappend toks [expr {$w & 0xFF}]
    }
    puts [format "TOKENS %s ctrl=%d done=%d n=%d : %s" $name $ctrl $done [llength $toks] $toks]
    puts [format "CYCLES %s ctrl=%d = %d" $name $ctrl [rd 0x43C00014]]
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v18.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
# 1) 贪心：应与 v16 金标一致（CTRL=1）
run_prompt greedy_zzzzzzzz {122 122 122 122 122 122 122 122} 8 1
run_prompt greedy_FirstNL {70 105 114 115 116 58 10 10} 8 1
run_prompt greedy_ROMEO {82 79 77 69 79 58} 6 1
# 2) 采样 T=1（CTRL=5）
run_prompt sample1_zzzzzzzz {122 122 122 122 122 122 122 122} 8 5
run_prompt sample1_zzzzzzzz_again {122 122 122 122 122 122 122 122} 8 5
run_prompt sample1_ROMEO {82 79 77 69 79 58} 6 5
run_prompt sample1_FirstNL {70 105 114 115 116 58 10 10} 8 5
# 3) 采样 T=2（CTRL=13）
run_prompt sample2_zzzzzzzz {122 122 122 122 122 122 122 122} 8 13
run_prompt sample2_ROMEO {82 79 77 69 79 58} 6 13
puts "TOKENS_DONE"
exit

