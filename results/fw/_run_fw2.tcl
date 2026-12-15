# _run_fw2.tcl ?? ?? ELF?PL ?? v18???????stop ? dow ? con
connect
targets -set -filter {name =~ "ARM*#0"}
catch {stop}
after 200
set r [catch {dow {C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K/prj/vitis_gui/tess_app/Debug/tess_app.elf}} e]
puts "DOW rc=$r $e"
if {$r == 0} {
  con
  after 1500
  puts "=== FIRMWARE RUNNING, state=[state] ==="
} else { puts "=== DOW FAILED ===" }
