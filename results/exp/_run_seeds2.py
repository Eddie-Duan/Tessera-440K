"""种子复现第二轮（12/18 晚）：calib_long vs norm_exact 追加 3 个种子（20261213/14/15）。

背景：12/18 首轮 3 种子（20261210/11/12）配对均值 new −0.0224/−0.0375、t=−1.46/−1.70 不显著；
用户批准"更大规模种子（≥6）验证 calib_long"（m12545）。本脚本追加 3 对（15k 步、同配方），
两两并发 → 总计 6 对；之后用 _eval_seeds2.py 统一跑 eval_bpe_i8 CI 口径。
预注册判定（见 docs/90 §27.4h）：主终点 new_1m bpb，n=6 配对单侧 t：
  mean Δ ≤ −0.02 且 t ≤ −2.015（p<0.05）→ 判真实收益 → 进入部署；否则关闭 calib_long。
"""
import pathlib
import subprocess
import sys
import threading

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
BPE = REPO / "tools" / "tessera" / "bpe"
sys.path.insert(0, str(REPO / "tools" / "tessera"))
sys.path.insert(0, str(BPE))
import train_distill as TD  # noqa: E402

LONG = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())


def run(variant, seed, name):
    cmd = [sys.executable, str(EXP / "_ablate_struct.py"), "--variant", variant,
           "--steps", "15000", "--seed", str(seed),
           "--ckpt", str(BPE / f"{name}.npz"), "--out", str(EXP / f"{name}.json")]
    if variant == "calib_long":
        cmd += ["--calib-tokens", LONG]
    log = open(EXP / f"{name}.log", "w", encoding="utf-8")
    r = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    log.close()
    print(name, "EXIT", r.returncode, flush=True)


def pair(seed):
    ts = []
    for variant, name in (("calib_long", f"abl_calib_long_s{seed}"),
                          ("norm_exact", f"abl_norm_exact_s{seed}")):
        t = threading.Thread(target=run, args=(variant, seed, name))
        t.start()
        ts.append(t)
    for t in ts:
        t.join()


for seed in (20261213, 20261214, 20261215):
    print(f"=== seed {seed} ===", flush=True)
    pair(seed)
print("SEEDS2_DONE", flush=True)
