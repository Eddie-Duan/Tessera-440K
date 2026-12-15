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
}
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
after 200
array set P {
  p1 "It was the best of times, it was"
  p2 "It was the best of times, it "
  p3 "Once upon a time, there was a "
  p4 "Call me Ishmael. Some years ago "
  p5 "It is a truth universally acknow"
  p6 "All happy families are alike; "
  p7 "To be, or not to be, that is th"
  p8 "The sun rose over the quiet town"
  p9 "When the old man woke that morn"
  p10 "She opened the door and saw the "
  p11 "There was once a young girl who "
  p12 "It was a dark and stormy night, "
  p13 "A long time ago, in a land far "
  p14 "The old house stood at the end "
  p15 "On a cold winter morning, the "
  p16 "ROMEO:"
  p17 "First:\n\n"
}
foreach k [lsort -dictionary [array names P]] {
  set str $P($k)
  set bytes {}
  foreach ch [split $str ""] { lappend bytes [scan $ch %c] }
  set np [llength $bytes]
  run_prompt $k $bytes $np 5
}
puts "PROMPT_SWEEP_DONE"
exit
