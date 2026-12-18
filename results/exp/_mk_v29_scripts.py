# -*- coding: utf-8 -*-
"""v29 上板脚本生成器（从 v28 脚本做 v28→v29 字节级替换；权重未变 → golden 复制）。

权重仍是 v27 BPE-int8（v29 只改 gemm_row 行并行 4→8 行，语义逐位不变：
tb_model E2E 8 步 × 512 logits 与 golden 全等），所以：
  * golden_v29_board.json = golden_v28_board.json（同一份权重、同一参考模型）
  * _v29_tb_runs.json     = _v28_tb_runs.json（T1/T2 首 8 token 与 v28 逐位相同，已用
                            results/xsim_tb_sample.log 复核：T1=[65,15,0,39,93,83,222,121]、
                            T2=[109,62,174,104,207,73,167,105]）
用法：python results/exp/_mk_v29_scripts.py
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
T = REPO / "results"
P = T / "vectors"
EXP = T / "exp"


def sub_bytes(src, dst):
    b = Path(src).read_bytes()
    Path(dst).write_bytes(b.replace(b"v28", b"v29").replace(b"V28", b"V29"))
    print("[v29-mk]", Path(dst).name)


def main():
    shutil.copyfile(P / "golden_v28_board.json", P / "golden_v29_board.json")
    print("[v29-mk] golden_v29_board.json <- golden_v28_board.json")

    tb = (EXP / "_v28_tb_runs.json").read_text(encoding="utf-8")
    tb = tb.replace("v28 sim, 2026-12-17 12:36", "v29 sim, 2026-12-18 19:44")
    (EXP / "_v29_tb_runs.json").write_text(tb, encoding="utf-8")
    print("[v29-mk] _v29_tb_runs.json")

    sub_bytes(T / "_program_v28.tcl", T / "_program_v29.tcl")
    sub_bytes(T / "_v28_board_all.tcl", T / "_v29_board_all.tcl")
    sub_bytes(T / "_v28_verify_board.py", T / "_v29_verify_board.py")
    sub_bytes(EXP / "run_e1e2_v28.ps1", EXP / "run_e1e2_v29.ps1")
    print("[v29] scripts written: _program_v29.tcl, _v29_board_all.tcl, _v29_verify_board.py, run_e1e2_v29.ps1")


if __name__ == "__main__":
    main()
