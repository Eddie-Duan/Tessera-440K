# -*- coding: utf-8 -*-
"""A 组 ckpt 的官方 eval_bpe_i8 CI 口径（12/22）：
  clong     : L4F104 30k 长标定（5-token 之外：128-token 自然窗）
  q15clong  : L4F104 30k q15 尾数 + 长标定
用法: python -X utf8 results/exp/_eval_abc.py clong q15clong
"""
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import train_distill as TD  # noqa: E402

LONG = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())

tags = sys.argv[1:] or ["clong", "q15clong"]
for tag in tags:
    ck = BPE / f"trained_bpe_i8_{tag}.npz"
    out = REPO / "results" / "exp" / f"eval_abc_{tag}.json"
    env = dict(os.environ)
    env["TESS_LAYERS"] = "4"
    env["TESS_FFN"] = "104"
    env["TESS_Q15"] = "1" if tag == "q15clong" else "0"
    env["TESS_CALIB_LONG"] = "1"
    cmd = [
        sys.executable, str(BPE / "eval_bpe_i8.py"),
        "--bpe-ckpt", str(ck),
        "--out", str(out),
        "--calib-tokens", LONG,
        "--byte-seqs", "",
        "--skip-gen", "--no-sensitivity", "--no-cross",
    ]
    print(f"=== {tag} ckpt={ck.name} TESS_Q15={env['TESS_Q15']} calib=long", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    log = REPO / "results" / "exp" / f"eval_abc_{tag}.log"
    log.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
    print(f"EXIT={r.returncode} log={log.name}", flush=True)
