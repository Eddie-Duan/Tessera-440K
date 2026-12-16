set repo "C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
proc rd {a} { set s [mrd -force $a]; set l [string trim [lindex $s end]]; set l [string map {"0x" "" "0X" ""} $l]; return [expr "0x$l"] }
proc mw {a v} { catch {mwr -force $a $v} }
proc run_prompt {id} {
    mw 0x43C00000 2
    after 300
    mw 0x43C00004 6
    mw 0x43C00008 0x200
    foreach b {36 152 155 27 1 1} { mw 0x43C00008 $b }
    mw 0x43C00000 1
    set toks {}
    for {set i 0} {$i < 400} {incr i} {
        set w [rd 0x43C00010]
        if {!($w & 0x200)} { lappend toks [expr {$w & 0x1FF}] }
        if {[llength $toks] >= 48} { break }
    }
    puts "RUN$id n=[llength $toks] : $toks"
}
connect
targets -set -filter {name =~ "ARM*#0"}
run_prompt 1
run_prompt 2
exit
