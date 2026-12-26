# -*- coding: utf-8 -*-
"""v35 上板脚本生成器（新权重：q15 尾数 + 长标定；RTL/时钟同 v34 54.545 MHz）。

在 export（run_all.py）+ sim（scripts/sim.ps1）之后运行：
  results/vectors/golden_v35_board.json     5 个 prompt 的 48-token 贪心 golden（从 mem/ 参考模型回读）
  results/exp/_v35_tb_runs.json             tb_sample RUN1/RUN3 首 8 token（从 results/xsim_tb_sample.log 解析）
  results/exp/ps7_init_v35.tcl              新 XSA 里的 ps7_init（FCLK0 0x00102100 = 54.545 MHz）
  results/_program_v35.tcl                  v35 bit + 现有 ELF 烧录
  results/_v35_board_all.tcl                5 greedy + 采样 T=1×2/T=2（JTAG FIFO 读，重试 30）
  results/_v35_verify_board.py              对拍 hw_v35_all.log vs golden + tb RUN1/RUN3
  results/exp/run_e1e2_v35.ps1              串口 E1/E2（COM11 安静固件）
  results/exp/_merge_hw_measure_v35.py      E1/E2 并入 results/hw_measure.csv（54.545 MHz 换算）

用法：
  python -X utf8 results/exp/_mk_v35_scripts.py --golden-only
  python -X utf8 results/exp/_mk_v35_scripts.py --acc-old 2.6xxx --acc-new 2.5xxx
"""
import argparse
import json
import os
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TD = REPO / "tools" / "tessera"
BPE_DIR = TD / "bpe"
for p in (str(TD), str(BPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("TESS_LAYERS", "4")
os.environ.setdefault("TESS_FFN", "104")

import ref_int as R  # noqa: E402
import emit_rtl_tables as BPE  # noqa: E402

P = REPO / "results" / "vectors"
T = REPO / "results"
EXP = T / "exp"

PROMPTS = {
    "zzzzzzzz": "zzzzzzzz",
    "First:\n\n": "First:\n\n",
    "ROMEO:": "ROMEO:",
    "tessera!": "tessera!",
    "It was the best of times, it was": "It was the best of times, it was",
}


def sub(src, dst, extra=()):
    b = Path(src).read_bytes()
    b = b.replace(b"v34", b"v35").replace(b"V34", b"V35")
    for a, c in extra:
        b = b.replace(a, c)
    Path(dst).write_bytes(b)
    assert b"v34" not in b.lower(), f"{Path(dst).name} 里还有 v34"
    print(f"[v35] {Path(dst).name} <- {Path(src).name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-only", action="store_true")
    ap.add_argument("--acc-old", default="")
    ap.add_argument("--acc-new", default="")
    a = ap.parse_args()

    # ---- 1) golden from new mem/
    m = R.Tessera.from_mem(REPO / "mem")
    res = {}
    for name, text in PROMPTS.items():
        pr = BPE.encode_text(text)
        m.reset()
        st = m.forward(pr, n_steps=47)
        toks = [int(x) for _, x in st]
        assert len(toks) == 48, (name, len(toks))
        res[name] = {"prompt": pr, "tokens": toks, "text": BPE.decode_display(toks)}
        print(f"[v35-golden] {name}: prompt={pr} first8={toks[:8]}")
    (P / "golden_v35_board.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.golden_only:
        print("[v35] golden-only done")
        return

    # ---- 2) tb_sample RUN1/RUN3 first8 from sim log
    log = (T / "xsim_tb_sample.log").read_text(encoding="utf-8", errors="ignore")
    runs = re.findall(r"tokens: ([0-9 ]+)", log)
    assert len(runs) == 4, len(runs)
    toks = [[int(x) for x in r.split()] for r in runs]
    tb_runs = {
        "source": "results/xsim_tb_sample.log (v35 sim, L4F104 + q15/long-calib weights)",
        "greedy_first8": toks[0][:8],
        "t1_first8": toks[1][:8],
        "t2_first8": toks[3][:8],
    }
    (EXP / "_v35_tb_runs.json").write_text(
        json.dumps(tb_runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v35] _v35_tb_runs.json:", tb_runs)

    # ---- 3) ps7_init from new XSA（FCLK0 必须仍是 54.545 MHz 配置）
    xsa = REPO / "prj" / "tessera_ps_v35" / "tessera_ps_v35.xsa"
    with zipfile.ZipFile(xsa) as z:
        names = [n for n in z.namelist() if n.endswith("ps7_init.tcl")]
        assert names, "XSA 里没找到 ps7_init.tcl"
        data = z.read(names[0]).decode("utf-8", errors="replace")
    assert "0x00102100" in data and "0XF8000170" in data, \
        "新 XSA 的 ps7_init.tcl 里 FCLK0 配置未见 0x00102100（可能不是 54.545 MHz 构建）！"
    (EXP / "ps7_init_v35.tcl").write_text(data, encoding="utf-8")
    print(f"[v35] ps7_init_v35.tcl <- XSA:{names[0]} ({len(data)} chars)")

    # ---- 4) tcl 脚本（v34 → v35；bit 路径与 ps7_init 名一并换）
    sub(T / "_program_v34.tcl", T / "_program_v35.tcl")
    sub(T / "_v34_board_all.tcl", T / "_v35_board_all.tcl")
    for f in ("_program_v35.tcl", "_v35_board_all.tcl"):
        s = (T / f).read_text(encoding="utf-8", errors="replace")
        assert "ps7_init_v35.tcl" in s and "v35" in s, f"{f}: 路径没换成功"
        # v35 构建走了独立工程 prj/tessera_ps_v35，bit 归档在 results/bit_v35/（board_all 不再引用 prj/tessera_ps/）
        s = s.replace("prj/tessera_ps/tessera_ps_v35.bit", "results/bit_v35/tessera_ps_v35.bit")
        (T / f).write_text(s, encoding="utf-8")

    # ---- 5) verify script（全部 5 个 prompt 从新 golden 读，不再硬编码）
    ver = '''# -*- coding: utf-8 -*-
"""v35 上板对拍：hw_v35_all.log vs golden_v35_board.json（5 greedy 48/48）+ 采样 T=1/T=2。"""
import json, re
log = open('results/hw_v35_all.log', encoding='utf-8', errors='ignore').read()
board = {}
for m in re.finditer(r'TOKENS (\\S+) ctrl=(\\d+)(?: done=(\\d+))? n=(\\d+) : ([0-9 ]+)', log):
    board[m.group(1)] = [int(x) for x in m.group(5).split()]
g = json.load(open('results/vectors/golden_v35_board.json', encoding='utf-8'))
exp = {'greedy_FirstNL': g['First:\\n\\n']['tokens'], 'greedy_ROMEO': g['ROMEO:']['tokens'],
       'greedy_zzzzzzzz': g['zzzzzzzz']['tokens'],
       'greedy_ItWas': g['It was the best of times, it was']['tokens'],
       'greedy_tessera': g['tessera!']['tokens']}
ok = 0
for k, e in exp.items():
    b = board.get(k)
    match = (b == e)
    ok += match
    print(f'{k}: {"OK 48/48" if match else "MISMATCH"}  n={len(b) if b else 0}')
    if not match and b:
        for i, (x, y) in enumerate(zip(b, e)):
            if x != y:
                print(f'  first diff at {i}: board={x} exp={y}')
                break
print(f'greedy: {ok}/5 -> {"ALL 48/48" if ok == 5 else "FAIL"}')
s1 = board.get('sample1_zzzzzzzz'); s1a = board.get('sample1_zzzzzzzz_again'); s2 = board.get('sample2_zzzzzzzz')
print('sample T1 deterministic:', s1 == s1a, 'first8:', s1[:8] if s1 else None)
print('sample T2 first8:', s2[:8] if s2 else None)
try:
    tb = json.load(open('results/exp/_v35_tb_runs.json', encoding='utf-8'))
    print('T1 == tb RUN1:', (s1[:8] if s1 else []) == tb['t1_first8'], '| T2 == tb RUN3:', (s2[:8] if s2 else []) == tb['t2_first8'])
except OSError:
    print('T1/T2 vs tb: (_v35_tb_runs.json 缺失，跳过)')
print('T1 differs greedy:', s1 != board.get('greedy_zzzzzzzz'), '| T2 differs greedy:', s2 != board.get('greedy_zzzzzzzz'))
print('all tokens 0..511:', all(0 <= t <= 511 for lst in board.values() for t in lst))
'''
    (T / "_v35_verify_board.py").write_text(ver, encoding="utf-8")
    print("[v35] _v35_verify_board.py written")

    # ---- 6) E1/E2 + board 流程脚本
    sub(EXP / "run_e1e2_v34.ps1", EXP / "run_e1e2_v35.ps1")
    sub(EXP / "run_v34_board.ps1", EXP / "run_v35_board.ps1")

    # ---- 7) merge 脚本（54.545 MHz 换算；E0 文案换 v35）
    mg = (EXP / "_merge_hw_measure_v34.py").read_text(encoding="utf-8")
    mg = mg.replace("v34", "v35")
    assert "* 54545.45" in mg
    old_note_marker = "v35 生产（"
    k = mg.index(old_note_marker)
    a0 = mg.rindex('"notes": "', 0, k) + len('"notes": "')
    b0 = mg.index('"})', k)
    acc = ""
    if a.acc_old and a.acc_new:
        acc = f"；精度 old {a.acc_old} / new {a.acc_new}（见 docs/90 §36）"
    note = ("v35 生产（L4F104 新权重：q15 重量化尾数 + 长标定 + EMA 0.997 影子权重；"
            "RTL/时钟同 v34（54.545 MHz））：拍数同 v34（prefill(12) 158,568；decode 均值 58,506 拍/词）"
            + acc)
    mg = mg[:a0] + json.dumps(note, ensure_ascii=False)[1:-1] + mg[b0:]
    (EXP / "_merge_hw_measure_v35.py").write_text(mg, encoding="utf-8")
    print("[v35] _merge_hw_measure_v35.py written")

    print("[v35] scripts done。")


if __name__ == "__main__":
    main()
