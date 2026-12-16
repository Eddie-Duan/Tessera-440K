# v24 ???v21 ??/?????E5 ??? 4 ?/????? ? 5 + ?? T=1/T=2?golden ? v21 ??
# ???JTAG ? FIFO ? xsdb ?? mrd ?????FIFO ? 16?v24 ?? 2.3 ms/token ? ??? ~37 ms??
#       ?? mrd ???? token?n<48?? ? prompt ???? 5 ?????? 48 ? token?? token ? JTAG ??????? RTL??
# ??: D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results/_v24_board_all.tcl
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc run_once {ids np ctrl} {
    mw 0x43C00000 2
    after 300
    mw 0x43C00004 $np
    mw 0x43C00008 0x200
    foreach b $ids { mw 0x43C00008 $b }
    mw 0x43C00000 $ctrl
    set toks {}
    for {set i 0} {$i < 1500} {incr i} {
        set v [rd 0x43C00010]
        if {!($v & 0x200)} { lappend toks [expr {$v & 0x1FF}] }
        if {[llength $toks] >= 48} { break }
    }
    return $toks
}
proc run_prompt {name ids np ctrl} {
    set toks {}
    for {set att 1} {$att <= 5} {incr att} {
        set toks [run_once $ids $np $ctrl]
        if {[llength $toks] == 48} { break }
        puts "RETRY $name att=$att n=[llength $toks]"
    }
    puts [format "TOKENS %s ctrl=%d n=%d : %s" $name $ctrl [llength $toks] $toks]
    # 0x14 = ? 16 ??0x18 = ? 16 ?????????????
    set lo [rd 0x43C00014]
    set hi [rd 0x43C00018]
    puts [format "CYCLES %s ctrl=%d = %d (lo=%d hi=%d)" $name $ctrl [expr {$lo + $hi*65536}] $lo $hi]
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v24.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
# BPE ???tools/tessera/bpe/tokenizer.json??
#   "tessera!"   = 80 388 96 61 3            (5)
#   "First:\n\n" = 36 152 155 27 1 1         (6)
#   "ROMEO:"     = 48 45 43 35 45 27         (6)
#   "It was the best of times, it was" = 39 93 162 121 62 409 149 287 355 170 83 135 (12)
#   "zzzzzzzz"   = 86 x 8                    (8)
# 1) ???CTRL=1???? gen_board_prompts_9b.py golden ????
run_prompt greedy_tessera {80 388 96 61 3} 5 1
run_prompt greedy_FirstNL {36 152 155 27 1 1} 6 1
run_prompt greedy_ROMEO {48 45 43 35 45 27} 6 1
run_prompt greedy_ItWas {39 93 162 121 62 409 149 287 355 170 83 135} 12 1
run_prompt greedy_zzzzzzzz {86 86 86 86 86 86 86 86} 8 1
# 2) ?? T=1?CTRL=5????????? 8 token ? = tb_sample T=1
run_prompt sample1_zzzzzzzz {86 86 86 86 86 86 86 86} 8 5
run_prompt sample1_zzzzzzzz_again {86 86 86 86 86 86 86 86} 8 5
# 3) ?? T=2?CTRL=13??? = tb_sample T=2
run_prompt sample2_zzzzzzzz {86 86 86 86 86 86 86 86} 8 13
puts "TOKENS_DONE"
exit
