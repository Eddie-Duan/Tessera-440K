# v23 上板（v21 权重/协议不变，gemm_row 运行流水化）：贪心 × 5 + 采样 T=1/T=2；golden 与 v21 相同，拍数应显著下降
# 协议（docs/70 §18 / docs/66 §13）：
#   PROMPT 写 0x43C00008：0x200=清指针；否则 9-bit token id
#   TOKEN  读 0x43C00010：bit9=空，bits[8:0]=token id
#   CTRL   写 0x43C00000：1=贪心；5=采样 T=1；13=采样 T=2（bit2 采样，bit3 T=2）
#   CTRL   写 2=软复位（清 FIFO/状态）
# golden 由 tools/tessera/gen_board_prompts.py 生成（BPE token id，int8-BPE v21 权重）；默认 prompt 的 48 token 见 results/fw/v21_report.md §5
# 注意：tessera! 贪心首 token = EOS id 0；JTAG 读 FIFO 仍读到 48 token（RTL 不因 EOS 停），串口固件则按 EOS 早停
# 用法: D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -source results/_v23_board_all.tcl
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc run_prompt {name ids np ctrl} {
    mw 0x43C00000 2
    after 300
    mw 0x43C00004 $np
    mw 0x43C00008 0x200
    foreach b $ids { mw 0x43C00008 $b }
    mw 0x43C00000 $ctrl
    set toks {}
    set done 0
    for {set i 0} {$i < 6000} {incr i} {
        set v [rd 0x43C00010]
        if {!($v & 0x200)} { lappend toks [expr {$v & 0x1FF}] }
        if {($i % 8) == 0} {
            if {[rd 0x43C0000C] & 0x2} { set done 1; break }
        }
    }
    for {set j 0} {$j < 48} {incr j} {
        set w [rd 0x43C00010]
        if {$w & 0x200} { break }
        lappend toks [expr {$w & 0x1FF}]
    }
    puts [format "TOKENS %s ctrl=%d done=%d n=%d : %s" $name $ctrl $done [llength $toks] $toks]
    # 0x14 = 低 16 位、0x18 = 高 16 位（tess_axil.sv:542-543）；必须拼起来才是完整拍数
    set lo [rd 0x43C00014]
    set hi [rd 0x43C00018]
    puts [format "CYCLES %s ctrl=%d = %d (lo=%d hi=%d)" $name $ctrl [expr {$lo + $hi*65536}] $lo $hi]
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
rst -system
after 2000
fpga -file "$repo/prj/tessera_ps/tessera_ps_v23.bit"
source "$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl"
ps7_init
ps7_post_config
catch {stop}
# BPE 编码（tools/tessera/bpe/tokenizer.json）：
#   "tessera!"   = 80 388 96 61 3            (5)
#   "First:\n\n" = 36 152 155 27 1 1         (6)
#   "ROMEO:"     = 48 45 43 35 45 27         (6)
#   "It was the best of times, it was" = 39 93 162 121 62 409 149 287 355 170 83 135 (12)
#   "zzzzzzzz"   = 86 x 8                    (8)
# 1) 贪心（CTRL=1）：应与 gen_board_prompts_9b.py golden 逐位一致
run_prompt greedy_tessera {80 388 96 61 3} 5 1
run_prompt greedy_FirstNL {36 152 155 27 1 1} 6 1
run_prompt greedy_ROMEO {48 45 43 35 45 27} 6 1
run_prompt greedy_ItWas {39 93 162 121 62 409 149 287 355 170 83 135} 12 1
run_prompt greedy_zzzzzzzz {86 86 86 86 86 86 86 86} 8 1
# 2) 采样 T=1（CTRL=5）：两次应一致；前 8 token 应 = tb_sample T=1
run_prompt sample1_zzzzzzzz {86 86 86 86 86 86 86 86} 8 5
run_prompt sample1_zzzzzzzz_again {86 86 86 86 86 86 86 86} 8 5
# 3) 采样 T=2（CTRL=13）：应 = tb_sample T=2
run_prompt sample2_zzzzzzzz {86 86 86 86 86 86 86 86} 8 13
puts "TOKENS_DONE"
exit
