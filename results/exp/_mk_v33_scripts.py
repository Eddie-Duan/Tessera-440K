# -*- coding: utf-8 -*-
"""v33（= v32 RTL + P3 提频到 54.545 MHz）上板脚本生成器（构建完、上板前运行）。

与 v32 的差别：
  * 时钟：FCLK_CLK0 请求 55 MHz → PS7 反算实际 54.545456 MHz；ps7_init 必须用新 XSA 里的那份
    （旧 ps7_init 把 FCLK 配回 50 MHz，bit 是按 54.545 MHz 收敛的 → 必须配对），
    所以本脚本从 prj/tessera_ps/tessera_ps.xsa 解出 ps7_init → results/exp/ps7_init_v33.tcl，
    并把 _program_v33.tcl / _v33_board_all.tcl 的 source 改成它。
  * golden / tb_runs / 逻辑全部与 v32 相同（RTL 逻辑未变）。
  * E1/E2：{TTFT/TPOT} 是墙钟，周期变短 → 换算回拍数用 54.545 MHz（54545.45）而不是 50000。
用法：python -X utf8 results/exp/_mk_v33_scripts.py
"""
import json
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
T = REPO / "results"
EXP = T / "exp"
P = T / "vectors"
sys.path.insert(0, str(REPO / "tools" / "tessera"))
sys.path.insert(0, str(REPO / "tools" / "tessera" / "bpe"))

PROMPTS = {
    "zzzzzzzz": "zzzzzzzz",
    "First:\n\n": "First:\n\n",
    "ROMEO:": "ROMEO:",
    "tessera!": "tessera!",
    "It was the best of times, it was": "It was the best of times, it was",
}


def sub(src, dst, extra=()):
    b = Path(src).read_bytes()
    b = b.replace(b"v32", b"v33").replace(b"V32", b"V33")
    for a, c in extra:
        b = b.replace(a, c)
    Path(dst).write_bytes(b)
    print(f"[v33] {Path(dst).name} <- {Path(src).name}")


def main():
    # ---- 1) golden：从 mem/ 参考模型重算（与 v32 同权重；重算比复制更稳）
    import ref_int as R
    import emit_rtl_tables as BPE
    m = R.Tessera.from_mem(REPO / "mem")
    res = {}
    for name, text in PROMPTS.items():
        pr = BPE.encode_text(text)
        m.reset()
        st = m.forward(pr, n_steps=47)
        toks = [int(x) for _, x in st]
        assert len(toks) == 48, (name, len(toks))
        res[name] = {"prompt": pr, "tokens": toks, "text": BPE.decode_display(toks)}
        print(f"[v33-golden] {name}: first8={toks[:8]}")
    (P / "golden_v33_board.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # 与 v32 golden 逐位一致（权重没变）
    old = json.loads((P / "golden_v32_board.json").read_text(encoding="utf-8"))
    assert all(res[k]["tokens"] == old[k]["tokens"] for k in old), "golden 与 v32 不一致！"
    print("[v33] golden == v32 golden (逐位一致)")

    # ---- 2) tb runs：逻辑与 v32 相同，复制并改 source 注记
    tb = json.loads((EXP / "_v32_tb_runs.json").read_text(encoding="utf-8"))
    tb["source"] = "results/xsim_tb_sample.log (v32/v33 同一 RTL 逻辑；v33 = v32 + 时钟约束 54.545 MHz)"
    (EXP / "_v33_tb_runs.json").write_text(json.dumps(tb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v33] _v33_tb_runs.json")

    # ---- 3) ps7_init from new XSA
    xsa = REPO / "prj" / "tessera_ps" / "tessera_ps.xsa"
    with zipfile.ZipFile(xsa) as z:
        names = [n for n in z.namelist() if n.endswith("ps7_init.tcl")]
        assert names, "XSA 里没找到 ps7_init.tcl"
        data = z.read(names[0]).decode("utf-8", errors="replace")
    # ps7_init.tcl 里没有频率数字，只有 SLCR 寄存器值：FCLK0 分频寄存器 0xF8000170 写
    # 0x00600600（旧 XSA / 50 MHz）→ 0x00102100（新 XSA / DIVISOR0=0x21 / 54.545 MHz）。
    assert "0x00102100" in data and "0XF8000170" in data, \
        "新 XSA 的 ps7_init.tcl 里 FCLK0 配置未见 0x00102100（可能仍是旧的 50 MHz 值 0x00600600）！"
    (EXP / "ps7_init_v33.tcl").write_text(data, encoding="utf-8")
    print(f"[v33] ps7_init_v33.tcl <- XSA:{names[0]} ({len(data)} chars, 含 54.545 配置)")

    # ---- 4) tcl 脚本
    old_ps7 = r"Tessera-440K\prj\vitis_ws\tess_plat\hw\ps7_init.tcl"
    new_ps7 = r"Tessera-440K\results\exp\ps7_init_v33.tcl"
    sub(T / "_program_v32.tcl", T / "_program_v33.tcl", [(old_ps7.encode(), new_ps7.encode())])
    sub(T / "_v32_board_all.tcl", T / "_v33_board_all.tcl",
        [(b"$repo/prj/vitis_gui/tess_app/_ide/psinit/ps7_init.tcl",
          b"$repo/results/exp/ps7_init_v33.tcl")])
    # 确认 source 已指向 v33 ps7_init
    for f in ("_program_v33.tcl", "_v33_board_all.tcl"):
        s = (T / f).read_text(encoding="utf-8", errors="replace")
        assert "ps7_init_v33.tcl" in s, f"{f}: ps7_init 路径没换成功"

    # ---- 5) verify / E1E2 / merge / run
    sub(T / "_v32_verify_board.py", T / "_v33_verify_board.py")
    sub(EXP / "run_e1e2_v32.ps1", EXP / "run_e1e2_v33.ps1")
    sub(EXP / "run_v32_board.ps1", EXP / "run_v33_board.ps1")

    # merge：时钟系数 50000 -> 54545.45；E0 注释换成 v33 文案
    mg = (EXP / "_merge_hw_measure_v32.py").read_text(encoding="utf-8")
    mg = mg.replace('"v32"', '"v33"').replace("v32", "v33")
    mg = mg.replace("* 50000", "* 54545.45")
    assert "* 54545.45" in mg
    mg = mg.replace("v33 安静固件 E1/E2 并入", "v33（54.545 MHz）安静固件 E1/E2 并入")
    note = ("v33 生产（L4F104 权重同 v30；RTL 同 v32：P1 softmax_row 流水 + P2 FIFO 反压/计数；"
            "**P3 提频：FCLK0 请求 55 → PS7 反算 54.545456 MHz**）：拍数同 v32（prefill(12) 158,568；"
            "decode 均值 58,506 拍/词）；墙钟 = 拍数 / 54.545 MHz（较 v32 ×0.9166）；精度同 v30（old 2.64957 / new 2.52177）")
    key = '"notes": "'
    k = mg.index("v33 生产（")
    a = mg.rindex(key, 0, k) + len(key)
    b = mg.index('"})', k)
    mg = mg[:a] + json.dumps(note, ensure_ascii=False)[1:-1] + mg[b:]
    assert "P3 提频" in mg
    (EXP / "_merge_hw_measure_v33.py").write_text(mg, encoding="utf-8")
    print("[v33] _merge_hw_measure_v33.py（时钟 54545.45，E0 文案已换）")

    print("[v33] scripts done。")


if __name__ == "__main__":
    main()
