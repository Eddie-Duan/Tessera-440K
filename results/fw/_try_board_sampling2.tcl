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
  q1 "It was the best of times, it w"
  q2 "It was the best of times, it wa"
  q3 "The man walked into the room an"
  q4 "He walked into the room and saw"
  q5 "She walked into the room and s"
  q6 "It was a bright cold day in Apri"
  q7 "In the beginning God created th"
  q8 "The sun was setting behind the "
  q9 "It was the best of times, it was"
  q10 "All happy families are alike; "
  q11 "The old man and the sea was a "
  q12 "Once upon a time there lived a "
  q13 "Once upon a time, in a small tow"
  q14 "There was a young man named John"
  q15 "The wind was cold and the sky wa"
  q16 "It was a sunny morning in the "
  q17 "At the beginning of the story, "
  q18 "The story begins on a cold night"
}
foreach k [lsort -dictionary [array names P]] {
  set str $P($k)
  set bytes {}
  foreach ch [split $str ""] { lappend bytes [scan $ch %c] }
  set np [llength $bytes]
  run_prompt $k $bytes $np 5
}
puts "PROMPT_SWEEP2_DONE"
exit
