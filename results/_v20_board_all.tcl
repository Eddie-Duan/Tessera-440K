# v20 上板（int8 权重 trained_i8 / FFN=320）：贪心 48 token ×3 prompt + 采样 T=1（两次一致）与 T=2
# golden: results/vectors/golden_board_prompts.json（int8）
# 用法: D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -source results/_v20_board_all.tcl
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
    for {set j 0} {$j < 48} {incr j} {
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
fpga -file "$repo/prj/tessera_ps/tessera_ps_v20.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
# 1) 贪心（CTRL=1）：应与 int8 golden 逐位一致 48/48
run_prompt greedy_zzzzzzzz {122 122 122 122 122 122 122 122} 8 1
run_prompt greedy_FirstNL {70 105 114 115 116 58 10 10} 8 1
run_prompt greedy_ROMEO {82 79 77 69 79 58} 6 1
# 2) 采样 T=1（CTRL=5）：两次一致；前 8 token 应 = tb_sample T=1（101 100 32 116 104 101 32 109）
run_prompt sample1_zzzzzzzz {122 122 122 122 122 122 122 122} 8 5
run_prompt sample1_zzzzzzzz_again {122 122 122 122 122 122 122 122} 8 5
# 3) 采样 T=2（CTRL=13）：应 = tb_sample T=2（105 110 103 32 116 104 101 32）
run_prompt sample2_zzzzzzzz {122 122 122 122 122 122 122 122} 8 13
puts "TOKENS_DONE"
exit
