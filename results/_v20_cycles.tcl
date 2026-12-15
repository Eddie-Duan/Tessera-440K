# v20 板级全 32 位 CYCLES 复测（8-token prompt 与 6-token prompt，各生成 48 token）
set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc cycles {} { return [expr {([rd 0x43C00018] << 16) + [rd 0x43C00014]}] }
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
    puts [format "TOKENS %s n=%d : %s" $name [llength $toks] $toks]
    puts [format "CYCLES %s = %d" $name [cycles]]
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
run_prompt greedy8_zzzzzzzz {122 122 122 122 122 122 122 122} 8 1
run_prompt greedy6_ROMEO {82 79 77 69 79 58} 6 1
puts "CYCLES_DONE"
exit
