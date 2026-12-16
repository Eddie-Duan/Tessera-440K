import io,os
pairs = [
 ("results/_program_v25.tcl","results/_program_v26.tcl"),
 ("results/_v25_board_all.tcl","results/_v26_board_all.tcl"),
 ("results/_v25_verify_board.py","results/_v26_verify_board.py"),
 ("results/exp/run_e1e2_v25.ps1","results/exp/run_e1e2_v26.ps1"),
]
for src,dst in pairs:
    s = io.open(src,encoding="utf-8").read().replace("v25","v26")
    io.open(dst,"w",encoding="utf-8").write(s)
    print(dst, len(s))
