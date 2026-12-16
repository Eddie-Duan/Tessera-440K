# v25?v21 ??/?????? E5 ??? 4 ?/?????v25 bit + v21 ?? ELF?BOOT MODE=JTAG?
# ???xsdb.bat results\_program_v25.tcl
connect
targets -set -filter {name =~ "APU*"}
rst -system
targets -set -filter {name =~ "ARM*#0"}
stop
puts "=== HALTED EARLY ==="
source {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\prj\vitis_ws\tess_plat\hw\ps7_init.tcl}
ps7_init
ps7_post_config
puts "=== PS7 INIT OK ==="
fpga -file {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\results\bit_v25\tessera_ps_v25.bit}
puts "=== BIT OK ==="
dow {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\prj\vitis_gui\tess_app\Debug\tess_app.elf}
puts "=== ELF OK ==="
con
after 2500
puts "=== RUN ==="
exit

