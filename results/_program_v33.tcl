# v33?v21 ??/?????? E5 ??? 4 ?/?????v33 bit + v21 ?? ELF?BOOT MODE=JTAG?
# ???xsdb.bat results\_program_v33.tcl
connect
targets -set -filter {name =~ "APU*"}
rst -system
targets -set -filter {name =~ "ARM*#0"}
stop
puts "=== HALTED EARLY ==="
source {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\results\exp\ps7_init_v33.tcl}
ps7_init
ps7_post_config
puts "=== PS7 INIT OK ==="
fpga -file {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\results\bit_v33\tessera_ps_v33.bit}
puts "=== BIT OK ==="
dow {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\prj\vitis_gui\tess_app\Debug\tess_app.elf}
puts "=== ELF OK ==="
con
after 2500
puts "=== RUN ==="
exit

