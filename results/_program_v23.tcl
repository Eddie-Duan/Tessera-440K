# v23（v21 权重/协议不变，仅 gemm_row 运行双缓冲流水）烧录：v23 bit + v21 固件 ELF（BOOT MODE=JTAG）
# 用法：xsdb.bat results\_program_v23.tcl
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
fpga -file {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\prj\tessera_ps\tessera_ps_v23.bit}
puts "=== BIT OK ==="
dow {C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\prj\vitis_gui\tess_app\Debug\tess_app.elf}
puts "=== ELF OK ==="
con
after 2500
puts "=== RUN ==="
exit
