# ============================================================================
#  Tessera-440K · PS(Block Design) 工程脚本
#
#  用法：
#    D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\bd.tcl `
#        -log results\bd_vivado.log -journal results\bd_vivado.jou -tclargs [bd|synth|impl|bitstream]
#
#    bd        : 只建 BD + validate_bd_design（~1 分钟，验证连通性）
#    synth     : 再加综合（0 error 才算过）
#    impl      : 再加实现（到 route_design）
#    bitstream : 默认，跑到 write_bitstream
#
#  产物：
#    prj/tessera_ps/                        Vivado 工程
#    results/bd_utilization_synth.rpt       综合后资源
#    results/synth_ps/utilization.rpt       综合后资源（任务要求路径）
#    results/synth_ps/utilization_impl.rpt  实现后资源
#    prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit   比特流
#
#  BD 结构：
#    processing_system7 (FCLK_CLK0 = 55 MHz（v33 P3 提频，12/21；v32 及以前为 50）/ UART0 MIO14..15 115200 = 板上 CH340 控制台
#                        / UART1 MIO48..49 115200 保留 / M_AXI_GP0)
#                        两者参考时钟都从 IO PLL 显式取 100 MHz（PCW_UART_PERIPHERAL_FREQMHZ=100）
#      └─ M_AXI_GP0 ─ axi_interconnect (1 SI / 1 MI) ─ tess_axil/S_AXI @0x43C0_0000
#    proc_sys_reset 由 FCLK_CLK0 + FCLK_RESET0_N 产生 peripheral_aresetn
#    tess_axil 用 create_bd_cell -type module -reference 作为普通 RTL 模块加入
#      （引用的顶层是 rtl/tess_axil.v 的 Verilog 薄壳；Vivado 2020.2 不接受
#        SystemVerilog 作为 module reference 的顶层文件，见 filemgmt 56-195）
#     LCD 引脚外部化，由 xdc/tessera_ps.xdc 约束；原来 sys_clk/sys_rst_n 的引脚
#      约束已删除（改由 PS 供时钟与复位）。
#
#  本机环境注记（实测）：
#    这台机器上 Vivado 2020.2 的 rsb / design-assist / IP-GUI 加载器会随机报
#      "couldn't read file <安装目录下的 .tcl>: no such file or directory"
#    而文件其实存在、用 PowerShell 连读 2000 次也不会失败——是工具内部
#    多线程读安装目录造成的偶发失败（同一份脚本重跑，报错的文件每次都不一样）。
#    规避措施：
#      ① 建 BD 时先放 IP 单元、后 add_files（fileset 为空时几乎不触发该加载器）；
#      ② 每个易失步骤（create_bd_design / create_bd_cell / validate）本地重试。
#    仍然失败的话，把整个脚本重跑一次即可（prj/ 会被 -force 重建）。
# ============================================================================

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir ..]]
set part       "xc7z020clg400-2"
set proj_name  "tessera_ps_v34"
set proj_dir   [file join $repo_root prj $proj_name]
set res_dir    [file join $repo_root results]

set target "bitstream"
if {[llength $argv] >= 1} { set target [lindex $argv 0] }
puts "=== Tessera PS build: target=$target  part=$part ==="

file mkdir $res_dir
file mkdir [file join $res_dir synth_ps]

# ------------------------------------------------------------------ 重试助手
proc mk_ip_cell {name vlnv} {
  for {set i 1} {$i <= 6} {incr i} {
    catch {delete_bd_objs [get_bd_cells -quiet $name]}
    if {![catch {create_bd_cell -type ip -vlnv $vlnv $name} err]} { return $name }
    puts "WARNING: create ip cell '$name' attempt $i failed: $err"
    after 800
  }
  return ""
}

proc mk_mod_cell {name ref} {
  for {set i 1} {$i <= 6} {incr i} {
    catch {delete_bd_objs [get_bd_cells -quiet $name]}
    if {![catch {create_bd_cell -type module -reference $ref $name} err]} { return $name }
    puts "WARNING: create module cell '$name' attempt $i failed: $err"
    after 800
  }
  return ""
}

# ------------------------------------------------------------------ 工程
create_project -force $proj_name $proj_dir -part $part
set_property target_language Verilog [current_project]
set_property simulator_language Mixed [current_project]

# ------------------------------------------------------------------ Block Design
set bd_ok 0
for {set attempt 1} {$attempt <= 6} {incr attempt} {
  if {![catch {create_bd_design system} bd_err]} { set bd_ok 1; break }
  puts "WARNING: create_bd_design attempt $attempt failed: $bd_err"
  catch {close_bd_design [current_bd_design]}
  catch {remove_files -fileset sources_1 [get_files -quiet *system.bd]}
  catch {file delete -force [file join $proj_dir ${proj_name}.srcs sources_1 bd system]}
  after 1500
}
if {!$bd_ok} { error "create_bd_design 连续失败（本机 rsb 加载器不稳定，重跑脚本即可）" }
puts "=== create_bd_design ok (attempt $attempt) ==="

# ---- 先放 IP 单元（此时 fileset 为空，最稳）----
set ps [mk_ip_cell processing_system7_0 xilinx.com:ip:processing_system7:5.5]
if {$ps eq ""} { error "PS7 IP 创建失败" }
# 串口：这块 ZYNQ MicroSYS V1.3 板载 CH340 只接到 PS 的 UART0（MIO14/15），
# 所以裸机控制台必须用 UART0；UART1（MIO48/49）没有引出，保留使能不冲突。
#
# UART 参考时钟必须**显式**写死，不能只依赖 IP 默认值：
#   实测症状（2026-12-08 重建 BD 后）：COM11 零字节输出，停机读 PS UART0
#     CR=0x114 MR=0x20 BAUDGEN=0x7C 都正常，但 0xE0000030 读回 0 —— 当时被当成
#     "SR=0 / TXEMPTY=0，TX FIFO 永不排空"，指向 UART 参考时钟被关。
#   复核结论见 docs/30_build.md §8：0xE0000030 是 FIFO 寄存器，SR 在 0x2C；
#     0xF8000154（UART_CLK_CTRL）写的是 0x1203（CLKACT0/1=1、SRCSEL=IO PLL、
#     DIVISOR=18），时钟本来就在跑。但这条配置原先只是 IP 默认值，重建 BD 时
#     一旦默认值随 IP 版本/顺序变化就会悄悄变成别的值，所以在这里显式固定：
#       PCW_UART_PERIPHERAL_FREQMHZ = 100 MHz、CLKSRC = IO PLL、UART0 115200。
#   FCLK_CLK0：v32 及以前 50 MHz（PL 侧 AXI 时序按 50 MHz 收敛）；**v33（P3 提频，12/21）改 55 MHz**：
#   v32 后 WNS +2.643 ns（周期 20 ns）→ 理论极限 ≈56.4 MHz；55 MHz（周期 18.18 ns）留 ~1.6 ns 余量。
#   注意：请求 55 MHz 时 PS7 经 PLL 反算的实际 FCLK0 = 54.545456 MHz（PCW_ACT_FPGA0=54.545456）；
#   所以 rtl/tess_axil.sv/.v 里 sys_clk 的 X_INTERFACE_PARAMETER FREQ_HZ 必须同步改成 54545456，
#   否则 validate_bd_design 报 FREQ_HZ does not match（tess_axil 50000000 vs FCLK_CLK0 54545456）。
set_property -dict [list \
  CONFIG.PCW_USE_M_AXI_GP0 {1} \
  CONFIG.PCW_USE_S_AXI_HP0 {0} \
  CONFIG.PCW_EN_CLK0_PORT {1} \
  CONFIG.PCW_EN_RST0_PORT {1} \
  CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {55} \
  CONFIG.PCW_USE_FABRIC_INTERRUPT {0} \
  CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
  CONFIG.PCW_UART1_UART1_IO {MIO 48 .. 49} \
  CONFIG.PCW_UART1_BAUD_RATE {115200} \
  CONFIG.PCW_UART0_PERIPHERAL_ENABLE {1} \
  CONFIG.PCW_UART0_UART0_IO {MIO 14 .. 15} \
  CONFIG.PCW_UIPARAM_DDR_MEMORY_TYPE {DDR 3 (Low Voltage)} \
  CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K256M16 RE-125} \
  CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {32 Bit} \
  CONFIG.PCW_UIPARAM_DDR_DEVICE_CAPACITY {4096 MBits} \
  CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333333} \
  CONFIG.PCW_UIPARAM_DDR_SPEED_BIN {DDR3_1066F} \
  CONFIG.PCW_UIPARAM_DDR_ROW_ADDR_COUNT {15} \
  CONFIG.PCW_UIPARAM_DDR_COL_ADDR_COUNT {10} \
  CONFIG.PCW_UIPARAM_DDR_BANK_ADDR_COUNT {3} \
] [get_bd_cells $ps]

# UART 参考时钟单独再设一遍（放独立 set_property + catch：万一某个参数名在本机
# IP 版本里不被接受，只告警，不至于把整个 BD 配置回滚）。设完立即回读当证据。
if {[catch {set_property -dict [list \
    CONFIG.PCW_UART_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_UART_PERIPHERAL_CLKSRC {IO PLL} \
    CONFIG.PCW_UART0_BAUD_RATE {115200} \
  ] [get_bd_cells $ps]} uartclk_err]} {
  puts "WARNING: 设置 UART 参考时钟参数失败（保持 IP 默认值）：$uartclk_err"
} else {
  puts "=== UART ref clk locked: 100 MHz / IO PLL / UART0 115200 ==="
}

# ---- PS 时钟回读（写进 build log 当证据，PS7 的 ACT_* 是 IP 反算出来的实际值）----
foreach pcw {PCW_UART_PERIPHERAL_FREQMHZ PCW_UART_PERIPHERAL_CLKSRC \
             PCW_UART0_BAUD_RATE PCW_ACT_UART_PERIPHERAL_FREQMHZ \
             PCW_FPGA0_PERIPHERAL_FREQMHZ PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ} {
  if {[catch {get_property CONFIG.$pcw [get_bd_cells $ps]} v]} { set v "<n/a>" }
  puts "=== PS7 $pcw = $v ==="
}

set ic [mk_ip_cell axi_interconnect_0 xilinx.com:ip:axi_interconnect:2.1]
if {$ic eq ""} { error "axi_interconnect 创建失败" }
set_property -dict [list CONFIG.NUM_MI {1} CONFIG.NUM_SI {1}] [get_bd_cells $ic]

set rst [mk_ip_cell rst_ps7_50M xilinx.com:ip:proc_sys_reset:5.0]
if {$rst eq ""} { error "proc_sys_reset 创建失败" }

# ---- 然后加源码 / 约束（module reference 需要它们在 fileset 里）----
add_files -norecurse [glob -nocomplain [file join $repo_root rtl *.sv]]
add_files -norecurse [glob -nocomplain [file join $repo_root rtl *.v]]
# 头文件也必须进 fileset：create_bd_cell -type module -reference 要求被 include 的
# .svh 与某个 fileset 关联，否则报 HDDASrcFileProxy 内部错误。
add_files -norecurse [glob -nocomplain [file join $repo_root rtl *.svh]]
set_property include_dirs [list [file join $repo_root rtl]] [get_filesets sources_1]
add_files -fileset constrs_1 -norecurse [file join $repo_root xdc tessera_ps.xdc]
update_compile_order -fileset sources_1

# $readmemh("mem/hex/*.mem") 是相对路径，Vivado 按"当前工作目录"解析，
# 而工程模式下每个综合 run（尤其是 module reference 的 OOC run）都在自己的
# run 目录里跑（<proj>.runs/<bd>_<cell>_0_synth_1）。所以必须把 mem/ 复制到
# **每一个** run 目录，否则 ROM 初值读不到（综合仍 0 error，但比特流里权重全 0）。
# 这里在 launch_runs 之前把所有 run 的 DIRECTORY 都建好并放一份 mem。
proc file_equal_strict {a b} {
  if {[file size $a] != [file size $b]} { return 0 }
  set fa [open $a r]; set A [read $fa]; close $fa
  set fb [open $b r]; set B [read $fb]; close $fb
  return [expr {$A eq $B}]
}

proc stage_mem_all_runs {mem_src} {
  # 每次构建都**强制**用仓库 mem/ 覆盖 run 目录里的旧副本，并逐字节校验。
  # 旧版只在 "$d/mem 不存在" 时才 copy → 会沿用上一次（可能是旧权重）的 hex，
  # 综合不报错、$readmem 也能读到文件，但比特流里嵌的仍是旧权重（12/9 的坑）。
  # int8（v20 起）：权重 ROM = w0..w2（3×32768×32-bit）+ gram（64×64-bit）；不再有 hex/w.mem
  # v21（BPE 9-bit）起：+ detok.mem（512×64-bit 去 token 化表），同样强制同步
  # v28（64-bit 权重口）起：权重 ROM = w0..w5（6×16384×32-bit，同址读拼 64-bit 字）
  set src_w [file join $mem_src hex w0.mem]
  foreach f {w0.mem w1.mem w2.mem w3.mem w4.mem w5.mem gram.mem detok.mem} {
    if {![file exists [file join $mem_src hex $f]]} {
      error "仓库 mem/hex/$f 不存在（先跑 run_all + make_hexmem）"
    }
  }
  foreach r [get_runs] {
    set d [get_property DIRECTORY $r]
    if {[string length $d] == 0} { continue }
    file mkdir $d
    set dst [file join $d mem]
    if {[file exists $dst]} { file delete -force $dst }
    file copy -force $mem_src $d
    foreach f {w0.mem w1.mem w2.mem w3.mem w4.mem w5.mem gram.mem detok.mem} {
      if {![file exists [file join $dst hex $f]] || ![file_equal_strict [file join $mem_src hex $f] [file join $dst hex $f]]} {
        error "mem/ 强制同步失败：$dst/hex/$f 与仓库 mem_src 不一致"
      }
    }
    puts "staged mem/ (forced) -> $d"
  }
}

# ---- Tessera 作为普通 RTL 模块 ----
set tess [mk_mod_cell tess_axil_0 tess_axil]
if {$tess eq ""} { error "tess_axil module reference 创建失败" }

# ---- 时钟 / 复位网络 ----
proc safe_net {a b} {
  set pa [get_bd_pins -quiet $a]
  set pb [get_bd_pins -quiet $b]
  if {($pa ne "") && ($pb ne "")} {
    catch {connect_bd_net $pa $pb}
  } else {
    puts "NOTE: skip net $a -> $b"
  }
}
proc safe_intf {a b} {
  set pa [get_bd_intf_pins -quiet $a]
  set pb [get_bd_intf_pins -quiet $b]
  if {($pa ne "") && ($pb ne "")} {
    connect_bd_intf_net $pa $pb
  } else {
    error "BD interface missing: $a / $b"
  }
}

foreach p [list "$ic/ACLK" "$ic/S00_ACLK" "$ic/M00_ACLK" \
                "$rst/slowest_sync_clk" "$tess/sys_clk" \
                "$ps/M_AXI_GP0_ACLK"] {
  safe_net "$ps/FCLK_CLK0" $p
}

safe_net "$ps/FCLK_RESET0_N" "$rst/ext_reset_in"
foreach p [list "$ic/ARESETN" "$ic/S00_ARESETN" "$ic/M00_ARESETN" "$tess/rst_n"] {
  safe_net "$rst/peripheral_aresetn" $p
}

safe_intf "$ps/M_AXI_GP0" "$ic/S00_AXI"
safe_intf "$ic/M00_AXI" "$tess/S_AXI"

# ---- 地址：tess_axil 4 KB @ 0x43C00000 ----
set seg [get_bd_addr_segs -quiet "${tess}/S_AXI/reg0"]
if {$seg eq ""} { set seg [get_bd_addr_segs -quiet "*${tess}/S_AXI/reg0"] }
if {$seg eq ""} { error "找不到 tess_axil 的地址段，AXI 接口可能没被识别" }
assign_bd_address -offset 0x43C00000 -range 4K \
    -target_address_space [get_bd_addr_spaces "$ps/Data"] $seg -force
puts "=== address seg: [get_bd_addr_segs -quiet *${tess}/S_AXI/reg0] ==="

# ---- 外部端口 ----
make_bd_intf_pins_external -name DDR      [get_bd_intf_pins "$ps/DDR"]
make_bd_intf_pins_external -name FIXED_IO [get_bd_intf_pins "$ps/FIXED_IO"]
foreach pin {lcd_rgb lcd_de lcd_hs lcd_vs lcd_clk lcd_bl lcd_rst} {
  make_bd_pins_external -name $pin [get_bd_pins "$tess/$pin"]
}

# ---- 校验（同样可能被加载器偶发打断，重试）----
set val_ok 0
for {set i 1} {$i <= 4} {incr i} {
  if {![catch {validate_bd_design -force} verr]} { set val_ok 1; break }
  puts "WARNING: validate_bd_design attempt $i failed: $verr"
  after 1000
}
if {!$val_ok} { error "validate_bd_design 连续失败" }
save_bd_design
puts "=== validate_bd_design PASSED ==="

set bd_file [get_files system.bd]
if {$target eq "bd"} {
  puts "=== STOP after validate_bd_design (target=bd) ==="
  exit 0
}
# 关键：把 BD 的综合模式设成 None（不拆 OOC 子 run）。
# 否则 module reference（tess_axil）会被单独拉一个 <bd>_<cell>_0_synth_1 run，
# 在自己的 run 目录里跑，$readmemh("mem/hex/*.mem") 找不到文件 → ROM 初值为空，
# 综合依然 0 error、但比特流里权重全是 0。
if {[catch {set_property synth_checkpoint_mode None [get_files system.bd]} cpm_err]} {
  puts "WARNING: 设置 synth_checkpoint_mode 失败：$cpm_err"
} else {
  puts "=== BD synth_checkpoint_mode = [get_property synth_checkpoint_mode [get_files system.bd]] ==="
}

generate_target all $bd_file
set wrapper [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper
set_property top system_wrapper [current_fileset]
set_property top_auto_set 0 [current_fileset]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ 综合
# 时序收敛是全设计已知问题（PL 版 WNS 已是负的），这里只要求 0 error。
# 先把 mem/ 铺到每个综合 run 的目录（OOC run 的 $readmemh 靠它）
stage_mem_all_runs [file join $repo_root mem]

launch_runs synth_1 -jobs 8
wait_on_run synth_1
set prog [get_property PROGRESS [get_runs synth_1]]
puts "=== synth_1 progress: $prog status: [get_property STATUS [get_runs synth_1]] ==="
if {$prog ne "100%"} { error "synth_1 未完成：$prog" }

# 硬检查：任何 run 的 log 里出现 "$readmem ... could not open" 就判失败，
# 因为那意味着 ROM 初值为空、比特流里的权重是 0（综合本身不会报错）。
set runs_root [file join $proj_dir ${proj_name}.runs]
set bad_readmem 0
foreach lg [glob -nocomplain [file join $runs_root * runme.log]] {
  if {[catch {open $lg r} fh] == 0} {
    set txt [read $fh]
    close $fh
    if {[regexp {could not open \$readmem} $txt]} {
      puts "ERROR: $lg 里有 \$readmem 读不到文件（ROM 初值会变 0）"
      set bad_readmem 1
    }
  }
}
if {$bad_readmem} { error "ROM 初值未读入，检查 mem/ 是否铺到了所有 run 目录" }
puts "=== \$readmem check PASSED (all runs) ==="


open_run synth_1 -name synth_1
report_utilization    -file [file join $res_dir bd_utilization_synth.rpt]
report_utilization    -file [file join $res_dir synth_ps utilization.rpt]
report_timing_summary -file [file join $res_dir synth_ps timing_synth.rpt]
set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
puts "=== post-synth WNS = $wns ns ==="
close_design

if {$target eq "synth"} {
  puts "=== STOP after synth (target=synth) ==="
  exit 0
}

# ------------------------------------------------------------------ 实现
if {$target eq "impl"} {
  launch_runs impl_1 -to_step route_design -jobs 8
} else {
  launch_runs impl_1 -to_step write_bitstream -jobs 8
}
wait_on_run impl_1
set prog [get_property PROGRESS [get_runs impl_1]]
puts "=== impl_1 progress: $prog status: [get_property STATUS [get_runs impl_1]] ==="

open_run impl_1
report_utilization    -file [file join $res_dir synth_ps utilization_impl.rpt]
report_timing_summary -file [file join $res_dir synth_ps timing_impl.rpt]
set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
puts "=== post-impl WNS = $wns ns ==="
close_design

if {$target eq "bitstream"} {
  set bit [glob -nocomplain [file join $proj_dir ${proj_name}.runs impl_1 *.bit]]
  if {[llength $bit] == 0} { error "没有生成 .bit" }
  puts "=== BITSTREAM: [lindex $bit 0] ==="
  # 顺便导出给 Vitis 的硬件平台（.xsa，包含比特流），省得用户再手工跑一次
  set xsa [file join $proj_dir ${proj_name}.xsa]
  if {[catch {write_hw_platform -fixed -include_bit -force $xsa} xsa_err]} {
    puts "WARNING: 导出 .xsa 失败（可以在 GUI 里手写导出）：$xsa_err"
  } else {
    puts "=== XSA: $xsa ==="
  }
}

puts "=== BD FLOW DONE ($target) ==="
