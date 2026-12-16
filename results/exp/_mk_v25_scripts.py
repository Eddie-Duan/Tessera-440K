# 生成 v25 板级脚本（由 v24 脚本替换标签；权重/golden 与 v24 相同：LM Head 逐位等价）
import io, os

R = "results"
E = "results/exp"
pairs = [
    (R + "/_program_v24.tcl", R + "/_program_v25.tcl"),
    (R + "/_v24_board_all.tcl", R + "/_v25_board_all.tcl"),
    (R + "/_v24_verify_board.py", R + "/_v25_verify_board.py"),
    (E + "/run_e1e2_v24.ps1", E + "/run_e1e2_v25.ps1"),
]
for src, dst in pairs:
    s = io.open(src, encoding="utf-8").read()
    s = s.replace("bit_v24", "bit_v25").replace("tessera_ps_v24", "tessera_ps_v25")
    s = s.replace("hw_measure_v24", "hw_measure_v25")
    s = s.replace("_v24_", "_v25_").replace("v24", "v25")
    io.open(dst, "w", encoding="utf-8", newline="\n").write(s)
    print("wrote", dst, len(s))
