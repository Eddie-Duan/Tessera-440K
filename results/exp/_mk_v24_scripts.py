import io, os
pairs = [
 ("results/_program_v23.tcl", "results/_program_v24.tcl"),
 ("results/_v23_board_all.tcl", "results/_v24_board_all.tcl"),
 ("results/_v23_verify_board.py", "results/_v24_verify_board.py"),
 ("results/exp/run_e1e2_v23.ps1", "results/exp/run_e1e2_v24.ps1"),
]
for src, dst in pairs:
    s = io.open(src, encoding="utf-8").read()
    s = s.replace("v23", "v24")
    s = s.replace("双缓冲/预取", "行并行 4 行/拍")
    s = s.replace("gemm_row 运行双缓冲流水", "E5 行并行 4 行/拍")
    s = s.replace("gemm_row 运行流水化", "E5 行并行 4 行/拍")
    tmp = dst + ".tmp"
    io.open(tmp, "w", encoding="utf-8").write(s)
    os.replace(tmp, dst)
    print("wrote", dst)
