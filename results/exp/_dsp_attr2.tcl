open_checkpoint C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K/prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper_routed.dcp
set ds [get_cells -hier -filter {REF_NAME =~ DSP48*}]
set names [get_property NAME $ds]
puts "DSP_TOTAL=[llength $names]"
foreach n $names {
  puts "CELL $n"
}
close_design

