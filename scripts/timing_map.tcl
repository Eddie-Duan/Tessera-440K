# Tessera-440K · timing map: aggregate violations by module (ASCII only)
set root [file normalize [file join [file dirname [info script]] ..]]
set dcp  [file join $root results synth post_synth.dcp]
if {[llength $argv] >= 1} { set dcp [lindex $argv 0] }

open_checkpoint $dcp

set outp [open [file join $root results timing_map.txt] w]
set paths [get_timing_paths -delay_type max -max_paths 4000 -nworst 4000 -slack_lesser_than 6.0]

# unique by endpoint pin, keep worst slack
set best [dict create]
foreach p $paths {
  set sl [get_property SLACK $p]
  set ep [get_property ENDPOINT_PIN $p]
  set lv [get_property LOGIC_LEVELS $p]
  if {![dict exists $best $ep] || $sl < [lindex [dict get $best $ep] 0]} {
    dict set best $ep [list $sl $lv]
  }
}

# aggregate by module instance (first hierarchy level under the design)
set mods [dict create]
foreach ep [dict keys $best] {
  set v  [dict get $best $ep]
  set sl [lindex $v 0]
  set lv [lindex $v 1]
  set mod "top"
  if {[regexp {^(u_[a-z0-9_]+)/} $ep -> m]} { set mod $m }
  if {![dict exists $mods $mod]} { dict set mods $mod [list 0 99 0] }
  set cur [dict get $mods $mod]
  dict set mods $mod [list [expr {[lindex $cur 0]+1}] \
                           [expr {min([lindex $cur 1],$sl)}] \
                           [expr {max([lindex $cur 2],$lv)}]]
}

puts $outp "=== unique endpoints: [dict size $best] ==="
puts $outp "count  worst_slack   max_levels  module"
foreach m [dict keys $mods] {
  set v [dict get $mods $m]
  puts $outp [format "%5d  %10.3f  %8d  %s" [lindex $v 0] [lindex $v 1] [lindex $v 2] $m]
}

puts $outp ""
puts $outp "=== 40 worst unique endpoint paths ==="
set rows {}
foreach ep [dict keys $best] {
  set v [dict get $best $ep]
  lappend rows [list [lindex $v 0] [lindex $v 1] $ep]
}
foreach r [lrange [lsort -real -index 0 $rows] 0 39] { puts $outp $r }
close $outp
puts "=== TIMING MAP DONE ==="
