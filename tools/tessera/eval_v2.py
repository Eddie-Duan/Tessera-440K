# -*- coding: utf-8 -*-
"""eval_v2.py — 部署口径全量评测尺：acc / CE / bpb + bootstrap 95% CI + 配对差 CI

口径（与 RTL 部署逐位一致的 hard=True 数值路径）
-----------------------------------------------
* 模型：`T.TessNet(hard=True)`，权重从 npz 载入（同 `train_distill.load_student(path, dev, hard=True)`：
  int4 权重格点 W_QMAX=7、int8 emb/γ、quantize.calibrate 的 SH 与 per-channel 表）；eval() + no_grad；
  显式关闭 TF32（hard 路径是整数值运算，TF32 会改结果）。
* 窗口：每个 eval 文件按**全量不重叠窗口**切分：x=tok[i:i+seq], y=tok[i+1:i+seq+1]，
  i = 0, seq, 2*seq, ...；n_win = (N-1)//seq，最后一个不足 seq+1 的窗口丢弃；tokens = n_win*seq。
  字节级模型里 1 token = 1 byte，EOS(0x02) 是普通 target byte，计入 tokens/bytes。
* acc：argmax(原始 logits) 逐 token 与 y 比较（与温度/归一化无关）。
* 温度 σ（每 ckpt、每 (eval 文件, seq) 独立测）：只取该 eval 文件**前 32 个窗口**（同 seq 的窗；
  不足 32 用全部）；逐 token 先减 vocab 均值 z = lg - mean(lg, -1)，取 z 在 vocab 维的 std，
  σ = 这些 token std 的均值，clamp 到 >= 1.0。全量窗口用这个固定 σ，不再变。
* CE_cal（own-σ，nats）：逐 token 保留减均值：z'=(lg-mean)/σ，CE_cal = cross_entropy(z', y) 的 token 均值。
  bpb_cal = CE_cal / ln2。**不同 ckpt 的 σ 不同，CE_cal 绝对值不可直接跨 ckpt 比**，只作各自校准后的
  bits/byte 参考（与旧 24-batch loss 同归一化口径，可直接对照旧 loss）。
* CE_uni / bpb_uni（统一温度，跨 ckpt 排名用）：σ_uni = v16 生产 ckpt `trained_distill.npz` 在同一
  (eval 文件, seq) 上按上面协议测得的 σ；所有 ckpt 都用这个固定 σ 重算 CE_uni = cross_entropy((lg-mean)/σ_uni, y)，
  bpb_uni = CE_uni / ln2。若本次 ckpt 列表含 trained_distill 就直接用它的 σ；否则自动加载
  trained_distill.npz 只跑前 32 窗测 σ（不占排名），保证不同批次写进 leaderboard 的 CE_uni 同温可比。
* CE_T1 / bpb_T1（raw，附录用，不进排名）：严格按 "真实 T=1" = `_normed_ce(lg, y, scale=1)`：
  cross_entropy(lg - mean, y)。注意 hard=True 的原始 logits 量级 ~3.5e4（旧训练的固定温度就是除它），
  raw softmax 极度过自信：CE_T1 ≈ 2 万 nats、bpb_T1 ≈ 3 万 bits/byte，衡量校准而非语言建模质量，
  仅作附录记录；排名用 acc + CE_uni/bpb_uni。
* 95% CI：按窗口有放回 bootstrap（n_boot 次）；每轮重采样 n_win 个窗口，用同一批窗口索引算各指标
  的窗口均值；报点估计 + bootstrap 均值 + [2.5%, 97.5%] 分位。窗口等长 ⇒ 窗口均值 = token 均值。
* 配对比较（--cmp A B ...）：Δ = B − A；同一轮 bootstrap 对两边用**同一批窗口索引**，
  报 Δacc、ΔCE_uni、Δbpb_uni、ΔCE_cal（各自 σ，仅参考）的 95% CI 与 P(Δ>0)。可与 --ckpt 同用。
* 自检 `--recheck-old24`（默认开）：在 `corpus_en.txt` 尾 100k 上按**旧 24-batch 口径**
  （24×32 随机窗口，seed 1234，T.val_eval，σ 取首窗 batch 的 z-std）复算 acc/loss，写进
  results.json 的 old24_recheck；leaderboard 用它区分「旧口径抽样差」与「配置/格点不同」。
* 非可部署 ckpt：`trained_i8.npz`（int8 权重 W_QMAX=127 训练）与 `trained_float.npz`（fp32 权重 hard=False
  训练）在部署口径（int4 W_QMAX=7 + hard=True）下载入会崩（~21% / ~16%）；表中标 `*`、不参与排名，
  仅保留参考；它们的历史 24-batch 数字（45.32% / 43.88%）是**各自非部署配置**下测的，脚注标 `‡`/`§`。

用法
----
  # 0) 依赖：仓库根目录运行；GPU 轻量（默认 batch=128 窗，约 1–2 GB 显存；train 在跑也可并发）
  cd C:\\Users\\DUANboyang\\Desktop\\HNLPU\\Tessera-440K
  $py = ".\\.venv_gpu\\Scripts\\python.exe"

  # 1) 一键复跑基线：默认 ckpt 5 个（distill/v2c/i8/float/from_mem）× 默认评测集
  #    （eval_old_100k.bin；eval_new_1m.bin 存在则自动加上）× seq 64 128
  & $py tools\\tessera\\eval_v2.py

  # 2) 只评指定 ckpt / 评测集 / seq（ckpt 相对路径按 cwd 或 tools/tessera/ 解析）
  & $py tools\\tessera\\eval_v2.py --ckpt trained_distill.npz --ckpt exp/S0.npz `
        --eval-file eval_old_100k.bin --seq 64 128

  # 3) 配对比较（Δ = B − A；--cmp 可重复，也可一次给多对）
  & $py tools\\tessera\\eval_v2.py --cmp trained_distill.npz exp/S0.npz `
        --eval-file eval_old_100k.bin --seq 64

  # 4) 新 exp ckpt 排名 + 与 v16 的配对差（旧 100k + 新 1M 两把尺）
  & $py tools\\tessera\\eval_v2.py --ckpt trained_distill.npz exp/S0.npz exp/S1.npz `
        --cmp trained_distill.npz exp/S0.npz --cmp trained_distill.npz exp/S1.npz

  # 5) 只评新 1M 集（data 代理产出 tools/tessera/data/eval_new_1m.bin 后；缺失会报错）
  & $py tools\\tessera\\eval_v2.py --eval-file eval_new_1m.bin --seq 64 128

  # 6) 冒烟/省时
  & $py tools\\tessera\\eval_v2.py --n-boot 200 --batch 64 --no-recheck-old24 --no-leaderboard

参数
----
--ckpt PATH|LABEL=PATH ...  要评的 ckpt（可多个/可重复；`label=path` 可自定义标签；相对路径依次按
                            cwd、tools/tessera/ 解析）。默认 = 基线 5 个（见 BASELINE_CKPTS）。
--cmp A B [C D ...]         配对比较，成对解释 Δ=B−A；可重复。A/B 写法同 --ckpt。可与 --ckpt 同用。
--seq INT ...               评测窗长，默认 64 128。
--eval-file F ...           评测文件（可多个/可重复；相对路径按 tools/tessera/data/，绝对路径直接用）。
                            默认 = eval_old_100k.bin + eval_new_1m.bin（缺失的新集跳过并提示；
                            若 eval_old_100k.bin 尚未产出，内存回退 corpus_en.txt 尾 100k，只读不落盘）。
                            显式指定时：eval_new_1m.bin 等缺失直接报错；eval_old_100k.bin 仍允许回退。
--device {cuda,cpu,auto}    默认 cuda（不可用告警回退 cpu）。
--n-boot INT                bootstrap 次数，默认 1000。
--batch INT                 每次前向的窗口数（只影响显存/速度，不影响数字），默认 128。
--seed INT                  bootstrap RNG 种子，默认 1234。
--out-dir PATH              结果目录，默认 results/eval_v2/。
--no-leaderboard            只写 results.json，不重写 leaderboard.md。
--no-recheck-old24          跳过旧 24-batch 口径复算（省 ~10 s/次；leaderboard 该列会缺本次复算值）。
--tag STR                   本次运行备注（写进 runs 记录，不参与去重键）。

产物（默认 results/eval_v2/）
----------------------------
* results.json     所有历史结果，按 `ckpt|eval|seq` 去重合并；配对差按 `A|B|eval|seq`；
                   另有 `eval_sets`、`old24_recheck`、`runs`。重复运行会覆盖同 key（如 eval 文件更新、
                   ckpt 更新），可安全反复跑。
* leaderboard.md   由 results.json 重生成：主榜（acc 主排名，含 CE_cal/bpb_cal 与 CE_uni/bpb_uni）、
                   配对比较、旧 24-batch 对照、raw T=1 附录、协议与复跑命令。
* last_run.log     最近一次控制台输出。
* 跨 tokenizer（BPE）：若 `results/bpe/bpe_vs_byte.json` 存在会自动并入 leaderboard 的 BPE 对照小节。
  schema：{"rows": [{"label": "bpe_xxx", "eval": "eval_old_100k", "seq": 128,
                     "ce_cal": <nats/token>, "bpb_cal": <bits/byte>, "avg_bytes_per_token": <float>,
                     "n_tokens": <int>, "n_windows": <int>, "temp_own": <float>, "note": "..."}], "note": "..."}
  BPE 侧协议与字节侧完全一致（全量不重叠窗、前 32 窗测 own-σ、去均值 z/σ → CE_cal；
  0x02 独立 token 且计入字节；bpb = CE_cal / (ln2 * avg_bytes_per_token)）；跨 tokenizer 用 own-σ，
  不套用字节的 σ_uni。

可 import 的纯函数（BPE / 其他脚本可复用）
----------------------------------------
  make_windows(tok, seq) -> (x, y)            # 全量不重叠窗（uint8 视图）
  measure_temp(logits_batches) / temper 协议   # 见 docstring 上方 σ 定义
  bootstrap_means(arrs: dict[str, np.ndarray], n_boot, seed) -> dict[str, np.ndarray]
  summarize(win_arr, boot_arr) -> {"point", "ci", "boot_mean"}
  bpb(ce, bytes_per_token=1.0) -> ce / (ln2 * bytes_per_token)
  BPE 若用同款 TessNet 前向可复用 eval_windows(net, x, y, seq, dev, batch, temps)；
  若自己算 logits，只需按上面 σ/CE 公式：z=lg-mean(-1); σ=mean(first32 windows z.std(-1), clamp>=1)；
  CE_cal=mean(F.cross_entropy((z/σ).view(-1,V), y.view(-1)))。
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import sys
import time
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent          # .../tools/tessera
ROOT = HERE.parents[1]                          # .../Tessera-440K
sys.path.insert(0, str(HERE))
import train_distill as TD                      # noqa: E402  只读复用 load_student / 数据 / 旧口径
import train as T                               # noqa: E402
import ref_int as R                             # noqa: E402

V = R.V
LN2 = math.log(2.0)
DATA_DIR = HERE / "data"
CORPUS = DATA_DIR / "corpus_en.txt"
DEFAULT_OUT = ROOT / "results" / "eval_v2"
DEFAULT_EVAL_FILES = ["eval_old_100k.bin", "eval_new_1m.bin"]
FALLBACK_OLD_NAME = "eval_old_100k.bin"
FALLBACK_OLD_N = 100_000
N_TEMP_WIN = 32                                 # 温度 σ 只用 eval 文件前 32 个窗口
REF_CKPT = "trained_distill"                    # 统一温度 σ_uni 的参考 ckpt（v16 生产）
V16_SHA16 = "c4a36f807aeb169d"                  # v16 生产权重（git HEAD；本榜评测时点 18:34:37 之前）
BEST30K_SHA16 = "785e8cbc2e748086"              # exp/best_S3_30k（30k 满跑；18:34:00 落盘）
NON_DEPLOYABLE = {"trained_i8", "trained_float"}  # 格点/训练配置与部署口径不匹配，仅参考
BASELINE_CKPTS = [
    "trained_distill.npz",      # v16 生产
    "trained_v2c.npz",
    "trained_i8.npz",           # * 非可部署（int8 权重口径）
    "trained_float.npz",        # * 非可部署（fp32 口径）
    "trained_from_mem.npz",
]
HARD = True
WQMAX = 7

# 旧 24-batch 口径历史数字（acc%，seq64 / seq128）—— 仅作对照；配置列说明它是不是部署口径。
# 来源：results/_improve_plan.md（distill/v2c/i8/float）与 results/eval_v2_final.log（from_mem/v2/v2b）。
OLD_24B = {
    "trained_distill": (44.06, 42.74, "deploy"),
    "trained_v2c": (43.88, 42.55, "deploy"),
    "trained_from_mem": (40.55, 39.34, "deploy"),
    "trained_v2": (41.67, 41.83, "deploy"),
    "trained_v2b": (41.51, 41.72, "deploy"),
    "trained_i8": (45.32, 44.05, "i8"),
    "trained_float": (43.88, 43.20, "float"),
}
OLD_24B_CONFIG = {
    "deploy": "部署口径（int4 W_QMAX=7, hard=True）",
    "i8": "int8 权重口径（W_QMAX=127, hard=True）—— 非部署口径",
    "float": "fp32 口径（hard=False + 浮点权重）—— 非部署口径",
}
OLD_24B_MARK = {"deploy": "", "i8": "‡", "float": "§"}
OLD_24B_SRC = ("旧 24-batch 口径 = va(corpus_en.txt 尾 100k) 上 24×32 随机窗口（seed 1234，有重叠，"
               "49,152 token，T.val_eval，σ 取首窗 batch 的 z-std）；数字来源 results/_improve_plan.md "
               "与 results/eval_v2_final.log。旧 1σ ≈ 0.22 点。")

# leaderboard「配置」列注记（按 label 精确匹配，或 fnmatch 通配）。exp/S* 配置见 task-3 / results/exp。
CKPT_NOTES = {
    "trained_distill": "v16 生产（30k，seq64，corpus_en；docs/65_distill.md:112）",
    "trained_v2c": "v2c（seq64, corpus_en）",
    "trained_i8": "int8 权重训练（非部署）",
    "trained_float": "fp32 训练（非部署）",
    "trained_from_mem": "from_mem（旧蒸馏路线）",
    "trained_v2": "v2（seq64）",
    "trained_v2b": "v2b（seq128）",
    "trained_v2d": "v2d",
    "trained_v3": "v3",
    "exp/S0": "S0: seq64, corpus_en, 8k",
    "exp/S1": "S1: seq128, corpus_en, 8k",
    "exp/S2": "S2: seq64, corpus_v2, 8k",
    "exp/S3": "S3: seq128, corpus_v2, 8k",
    "exp/smoke": "smoke: 300 步",
    "exp/best_*": "best: S3 配置 30k（seq128×b32, corpus_v2；best-val @27500）",
}


def ckpt_note(label: str) -> str:
    if label in CKPT_NOTES:
        return CKPT_NOTES[label]
    for pat, note in CKPT_NOTES.items():
        if "*" in pat and fnmatch.fnmatch(label, pat):
            return note
    return "—"


# ====================================================================== 小工具
def log(msg: str = "") -> None:
    print(msg, flush=True)
    _LOG_LINES.append(msg)


_LOG_LINES: list[str] = []


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha16_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def sha16_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def resolve_ckpt(s: str) -> Path:
    p = Path(s)
    if p.is_absolute():
        return p
    for cand in (Path.cwd() / p, HERE / p):
        if cand.exists():
            return cand.resolve()
    return (HERE / p).resolve()


def label_for(p: Path) -> str:
    """默认标签：tools/tessera/ 下相对路径去后缀（exp/S0 等）；仓库外文件用 stem。"""
    try:
        rel = p.resolve().relative_to(HERE.resolve())
    except ValueError:
        return p.stem
    if len(rel.parts) == 1:
        return p.stem
    return "/".join(rel.parts[:-1] + (rel.stem,))


def parse_ckpt_arg(s: str) -> tuple[str, Path]:
    """PATH | LABEL=PATH"""
    if "=" in s:
        lab, rest = s.split("=", 1)
        if lab and not any(ch in lab for ch in "\\/:"):
            return lab, resolve_ckpt(rest)
    p = resolve_ckpt(s)
    return label_for(p), p


def build_specs(a) -> tuple[list[tuple[str, Path]], dict[Path, str], list[tuple[str, str]]]:
    raw_ckpt = list(a.ckpt) if a.ckpt else []
    cmp_raw: list[tuple[str, str]] = []
    if a.cmp:
        flat = [x for grp in a.cmp for x in grp]
        if len(flat) % 2:
            raise SystemExit("[eval-v2] --cmp 需要成对的 ckpt（A B [C D ...]）")
        cmp_raw = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
    if not raw_ckpt and not cmp_raw:
        raw_ckpt = list(BASELINE_CKPTS)
    specs: list[tuple[str, Path]] = []
    path_label: dict[Path, str] = {}
    used: set[str] = set()

    def add(s: str) -> str:
        lab, p = parse_ckpt_arg(s)
        if not p.exists():
            raise SystemExit(f"[eval-v2] ckpt 不存在: {s} -> {p}")
        if p in path_label:
            return path_label[p]
        if lab in used:
            lab = f"{lab}~{sha16_file(p)[:6]}"
        used.add(lab)
        path_label[p] = lab
        specs.append((lab, p))
        return lab

    for s in raw_ckpt:
        add(s)
    pairs: list[tuple[str, str]] = []
    for sa, sb in cmp_raw:
        la, lb = add(sa), add(sb)
        if la == lb:
            raise SystemExit(f"[eval-v2] --cmp 两边是同一个 ckpt（{la}），跳过无意义")
        pairs.append((la, lb))
    return specs, path_label, pairs


# ====================================================================== 评测集
def load_eval(name_or_path: str, data_dir: Path, corpus: Path, allow_fallback: bool = True):
    """返回 (label, tok(uint8), info) 或 None（文件缺失且不可回退）。"""
    p = Path(name_or_path)
    if not p.is_absolute():
        cand = data_dir / p
        if cand.exists():
            p = cand
        elif p.exists():
            p = p.resolve()
        else:
            p = cand
    label = p.stem
    if not p.exists():
        if allow_fallback and p.name == FALLBACK_OLD_NAME and corpus.exists():
            raw = corpus.read_bytes()[-FALLBACK_OLD_N:]
            info = {
                "path": None,
                "source": f"fallback: {corpus.name} 尾 {FALLBACK_OLD_N:,} B 内存切片（{FALLBACK_OLD_NAME} 尚未产出）",
                "bytes": len(raw),
                "sha256_16": sha16_bytes(raw),
                "identical_to_corpus_tail": True,
                "corpus_tail_sha256_16": sha16_bytes(raw),
            }
            return label, np.frombuffer(raw, dtype=np.uint8), info
        return None
    raw = p.read_bytes()
    info = {
        "path": str(p.resolve()),
        "source": "file",
        "bytes": len(raw),
        "sha256_16": sha16_bytes(raw),
    }
    if p.name == FALLBACK_OLD_NAME and corpus.exists():
        ctail = corpus.read_bytes()[-FALLBACK_OLD_N:]
        info["identical_to_corpus_tail"] = bool(ctail == raw)
        info["corpus_tail_sha256_16"] = sha16_bytes(ctail)
    return label, np.frombuffer(raw, dtype=np.uint8), info


# ====================================================================== 核心数学（可 import）
def make_windows(tok: np.ndarray, seq: int) -> tuple[np.ndarray, np.ndarray]:
    """全量不重叠窗：x=tok[i:i+seq], y=tok[i+1:i+seq+1], i=0,seq,2seq,...; n_win=(N-1)//seq。"""
    tok = np.ascontiguousarray(tok, dtype=np.uint8)
    n = int(tok.size)
    n_win = (n - 1) // seq
    if n_win < 1:
        raise ValueError(f"eval 数据太短: {n} B < seq+1={seq + 1}")
    w = np.lib.stride_tricks.sliding_window_view(tok, seq)
    x = w[0:n_win * seq:seq]
    y = w[1:n_win * seq + 1:seq]
    assert x.shape == (n_win, seq) and y.shape == (n_win, seq)
    return x, y


def bpb(ce: float, bytes_per_token: float = 1.0) -> float:
    """bits per byte。字节级模型 bytes_per_token=1；BPE 用 avg bytes/token。"""
    return float(ce) / (LN2 * float(bytes_per_token))


def bootstrap_means(arrs: dict[str, np.ndarray], n_boot: int, seed: int,
                    chunk_tokens: int = 4_000_000) -> dict[str, np.ndarray]:
    """按窗口有放回 bootstrap：每轮重采 n_win 个窗口，算 arrs 各数组的窗口均值。
    arrs 的所有数组等长（n_win）。配对比较时传差值数组即可（同一批索引）。"""
    keys = list(arrs)
    n = int(arrs[keys[0]].size)
    for k in keys:
        assert arrs[k].size == n, f"bootstrap 数组长度不一致: {k}"
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    per = max(1, min(n_boot, chunk_tokens // max(n, 1)))
    for s in range(0, n_boot, per):
        e = min(s + per, n_boot)
        idx = rng.integers(0, n, size=(e - s, n))
        for k in keys:
            out[k][s:e] = arrs[k][idx].mean(axis=1)
    return out


def summarize(win_arr: np.ndarray, boot_arr: np.ndarray) -> dict:
    """点估计（窗口均值）+ bootstrap 均值 + [2.5%, 97.5%] 分位。"""
    lo, hi = np.percentile(boot_arr, [2.5, 97.5])
    return {"point": float(win_arr.mean()), "boot_mean": float(boot_arr.mean()),
            "ci": [float(lo), float(hi)]}


def scale_stat(st: dict, k: float) -> dict:
    """线性缩放一个 stat（CE → bpb 除以 ln2）。"""
    return {"point": st["point"] * k, "boot_mean": st["boot_mean"] * k,
            "ci": [st["ci"][0] * k, st["ci"][1] * k]}


# ====================================================================== 前向
def pick_device(s: str) -> torch.device:
    if s == "auto":
        s = "cuda" if torch.cuda.is_available() else "cpu"
    if s == "cuda" and not torch.cuda.is_available():
        log("[eval-v2] 警告: CUDA 不可用，回退 CPU")
        s = "cpu"
    # hard=True 路径是整数值运算；TF32 会改结果，显式关闭（与 train_distill.pick_device 一致）
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = torch.device(s)
    if d.type == "cuda":
        log(f"[dev] cuda:0 {torch.cuda.get_device_name(0)} (torch {torch.__version__}, "
            f"TF32={'on' if torch.backends.cuda.matmul.allow_tf32 else 'off'})")
    else:
        log(f"[dev] cpu (torch {torch.__version__})")
    return d


def load_net(path: Path, dev: torch.device):
    # 2026-12-15：FFN 宽度按 ckpt 形状推断（L0.gate [FFN,128]），同进程混合评 320/384/448
    try:
        with np.load(str(path)) as sd:
            ffn = int(sd["L0.gate"].shape[0])
        if ffn != R.F:
            R.configure_ffn(ffn)
    except Exception as exc:  # 旧 ckpt 无 L0.gate 时保持当前默认
        log(f"[warn] 无法从 ckpt 推断 FFN，保持 FFN={R.F}: {exc}")
    net = TD.load_student(str(path), dev, hard=HARD)
    net.eval()
    return net


def measure_temp(net, x: np.ndarray, seq: int, dev: torch.device, batch: int,
                 n_win: int = N_TEMP_WIN) -> tuple[float, float]:
    """σ = 前 n_win 个窗口上、逐 token z=lg-mean 的 vocab std 的均值（clamp>=1.0）；返回 (σ, raw)。"""
    n = min(n_win, int(x.shape[0]))
    stds = []
    with torch.no_grad():
        for s in range(0, n, batch):
            e = min(s + batch, n)
            xb = torch.from_numpy(x[s:e].astype(np.int64)).to(dev)
            lg = net(xb)
            z = lg - lg.mean(-1, keepdim=True)
            stds.append(z.std(-1).detach().float().cpu().numpy().ravel())
    raw = float(np.mean(np.concatenate(stds)))
    return max(raw, 1.0), raw


def eval_windows(net, x: np.ndarray, y: np.ndarray, seq: int, dev: torch.device,
                 batch: int, temps: dict[str, float]):
    """全量窗口前向。temps: {name: 温度}，各温度下按 CE=mean cross_entropy((z)/temp, y) 算逐窗均值。
    返回 (win_acc[n_win], {name: win_ce[n_win]})；acc 用原始 logits 的 argmax。"""
    n_win = int(x.shape[0])
    win_acc = np.empty(n_win, dtype=np.float64)
    win_ce = {k: np.empty(n_win, dtype=np.float64) for k in temps}
    with torch.no_grad():
        for s in range(0, n_win, batch):
            e = min(s + batch, n_win)
            xb = torch.from_numpy(x[s:e].astype(np.int64)).to(dev)
            yb = torch.from_numpy(y[s:e].astype(np.int64)).to(dev)
            lg = net(xb)
            win_acc[s:e] = (lg.argmax(-1) == yb).sum(-1).double().cpu().numpy() / seq
            z = lg - lg.mean(-1, keepdim=True)
            flat_y = yb.reshape(-1)
            for k, t in temps.items():
                ce = F.cross_entropy((z / t).reshape(-1, V), flat_y, reduction="none")
                win_ce[k][s:e] = ce.view(e - s, seq).double().sum(-1).cpu().numpy() / seq
    return win_acc, win_ce


def recheck_old24(net, va: np.ndarray, seq: int, dev: torch.device) -> dict:
    """旧 24-batch 口径复算（24×32 随机窗 seed 1234，T.val_eval，σ 取首窗 batch z-std）。"""
    vb = list(TD.batches(va, seq, 32, 24, 1234))
    with torch.no_grad():
        z = TD.student_z(net(vb[0][0].to(dev)))
        sc = max(float(z.detach().std(-1).mean()), 1.0)
    vl, vacc = T.val_eval(net, va, seq, vb, dev, sc)
    net.eval()
    return {"acc_pct": round(float(vacc) * 100.0, 3), "loss_scaled": round(float(vl), 4),
            "sigma": round(float(sc), 1), "n_tokens": 24 * 32 * seq}


# ====================================================================== 结果读写
def load_results(path: Path) -> dict:
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d.setdefault("entries", {})
                d.setdefault("comparisons", {})
                d.setdefault("old24_recheck", {})
                d.setdefault("eval_sets", {})
                d.setdefault("runs", [])
                return d
        except Exception as exc:  # 损坏则重建
            log(f"[warn] results.json 读取失败，重建: {exc}")
    return {"tool": "tools/tessera/eval_v2.py", "protocol": {}, "entries": {},
            "comparisons": {}, "old24_recheck": {}, "eval_sets": {}, "runs": []}


def save_results(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


# ====================================================================== 格式化
def _w(s: str) -> int:
    return sum(2 if ord(c) > 127 else 1 for c in str(s))


def fmt_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    if aligns is None:
        aligns = ["l"] * len(headers)
    cols = len(headers)
    ws = [max([_w(headers[i])] + [_w(r[i]) for r in rows]) for i in range(cols)]

    def pad(s, w, al):
        s = str(s)
        gap = w - _w(s)
        return (" " * gap + s) if al == "r" else (s + " " * gap)

    lines = ["  ".join(pad(headers[i], ws[i], aligns[i]) for i in range(cols))]
    lines.append("  ".join("-" * max(1, ws[i]) for i in range(cols)))
    for r in rows:
        lines.append("  ".join(pad(r[i], ws[i], aligns[i]) for i in range(cols)))
    return "\n".join(lines)


def f_acc(e: dict) -> str:
    return f"{e['acc'] * 100:.3f} [{e['acc_ci'][0] * 100:.3f}, {e['acc_ci'][1] * 100:.3f}]"


def f_ce(e: dict, k: str) -> str:
    return f"{e[k]:.4f} [{e[k + '_ci'][0]:.4f}, {e[k + '_ci'][1]:.4f}]"


def f_big(v: float, nd: int = 1) -> str:
    return f"{v:,.{nd}f}"


def f_big_ci(e: dict, k: str) -> str:
    return f"{f_big(e[k], 0)} [{f_big(e[k + '_ci'][0], 0)}, {f_big(e[k + '_ci'][1], 0)}]"


def f_delta(d: float, nd: int = 3) -> str:
    return f"{d:+.{nd}f}"


def f_signed_pct(d: float) -> str:
    return f"{d * 100:+.2f}"


def is_deployable(label: str, e: dict | None = None) -> bool:
    if e is not None and "deployable" in e:
        return bool(e["deployable"])
    return label not in NON_DEPLOYABLE


# ====================================================================== 排行榜（markdown）
def eval_sort_key(elabel: str) -> tuple:
    return (0 if elabel == "eval_old_100k" else (1 if elabel == "eval_new_1m" else 2), elabel)


def _eval_note(es: dict) -> str:
    bits = [f"{es.get('bytes', 0):,} B", f"sha256:16=`{es.get('sha256_16', '?')}`"]
    if es.get("source", "").startswith("file"):
        bits.append("source=file")
    else:
        bits.append(f"source={es.get('source', '?')}")
    if es.get("identical_to_corpus_tail") is True:
        bits.append("== corpus_en.txt 尾 100k ✓")
    elif es.get("identical_to_corpus_tail") is False:
        bits.append("⚠ ≠ corpus_en.txt 尾 100k")
    return "，".join(bits)


def v16_disk_state() -> dict:
    """检查磁盘上 v16 生产权重是否仍为 v16（git HEAD = c4a36f80…）。

    18:34:49 起部署流程曾把 trained_distill.npz / trained.npz 误替换成 exp/best_S3_30k（785e8cbc…），
    mem/ 也随 best 重生。本榜 trained_distill 行与 σ_uni 来自替换前（18:34:37 前）的读取，
    由 results.json 的 entries[*].ckpt_sha16 / runs[-1].ckpt_sha16 可证（= c4a36f80…）。"""
    out = {}
    for rel in ("tools/tessera/trained_distill.npz", "tools/tessera/trained.npz"):
        fp = ROOT / rel
        out[rel] = sha16(fp) if fp.exists() else None
    return out


def render_leaderboard(res: dict) -> str:
    entries = res.get("entries", {})
    cmps = res.get("comparisons", {})
    old24 = res.get("old24_recheck", {})
    evalsets = res.get("eval_sets", {})
    now = now_iso()
    L: list[str] = []
    A = L.append

    A("# eval-v2 leaderboard — 部署口径（int4 W_QMAX=7, hard=True）全量评测 + bootstrap 95% CI")
    A("")
    A(f"> 自动生成：`tools/tessera/eval_v2.py`（重生成见文末「复跑」）；更新时间 {now}；"
      f"数据源 `results/eval_v2/results.json`。")
    A("> 主排名指标 = **acc**（部署口径 hard=True，argmax 原始 logits，不受温度影响）+ **CE_uni / bpb_uni**"
      "（统一温度 σ_uni，跨 ckpt 可比）；`CE_cal / bpb_cal` 是各 ckpt 自校准（own-σ）参考，"
      "与旧 24-batch loss 同口径；raw T=1 见附录（不入排名）。")
    A("")

    # ---- v16 权重替换告警（磁盘 vs 评测时点；回退后自动消失）
    _live = v16_disk_state()
    _bad = [rel for rel, s in _live.items() if s != V16_SHA16]
    if _bad:
        A(f"> ⚠ **v16 生产权重替换告警（{now} 磁盘快照）**：磁盘 `trained_distill.npz`/`trained.npz` 的 sha16 = "
          f"`{_live['tools/tessera/trained_distill.npz']}`（= `exp/best_S3_30k` 30k 满跑权重），**不是**本榜 "
          f"`trained_distill` 行与 σ_uni 所用的 v16（sha16 `{V16_SHA16}`，评测于 18:34:37 之前；"
          f"`results.json` 的 `entries[*].ckpt_sha16` / `runs[-1].ckpt_sha16` 记录为 `{V16_SHA16}`）。"
          "**在回退 v16 前不要对 `trained_distill.npz` 重评或执行 C.3 的「一键复跑基线」**，否则 best 的数字会覆盖 v16 缓存行、σ_uni 也会变。"
          "回退：权重 `git checkout -- tools/tessera/trained_distill.npz tools/tessera/trained.npz`（HEAD 两者均 = `c4a36f80…` v16）；"
          "`mem/` 与 `rtl/params.svh` 从 `results/mem_v16_backup/`（12-15 12:44 备份）恢复，**勿 `git checkout mem/`**"
          "（HEAD 的 mem 是 12-11 v7 旧版，会坏板）；`tools/tessera/distill_meta.json` 用 `git checkout HEAD --` 恢复；"
          "`results/vectors/golden_board_prompts.json` 需按恢复后的 mem 重跑 `tools/tessera/gen_board_prompts.py`。")
        A("")

    # ---------------- 协议速览
    A("## 0. 口径速览")
    A("")
    A("- 模型：`T.TessNet(hard=True)` + `train_distill.load_student(path, hard=True)`（int4 权重 W_QMAX=7、"
      "int8 emb/γ、quantize.calibrate 的 SH/per-channel 表；TF32 off）；与 RTL 部署逐位一致。")
    A("- 窗口：全量**不重叠** `x=tok[i:i+seq], y=tok[i+1:i+seq+1]`，`i=0,seq,2seq,...`，`n_win=(N-1)//seq`，"
      "尾部不足窗丢弃；`tokens=n_win*seq`。字节级 1 token=1 byte，EOS(0x02) 计入。")
    A("- `acc`：argmax(原始 logits) 逐 token 命中率。")
    A("- `σ_own`（温度）：每 ckpt 只用该 eval 文件**前 32 个窗口**；逐 token `z=lg−mean(lg)`，"
      "取 `z.std(vocab)` 的均值，clamp `≥1`；全量窗口用该固定 σ。")
    A("- `CE_cal / bpb_cal`：`CE_cal = mean cross_entropy((lg−mean)/σ_own, y)`（nats）；`bpb_cal = CE_cal/ln2`。"
      "**各 ckpt 的 σ 不同 → CE_cal 绝对值不能直接跨 ckpt 比**（仅作各自校准后的 bits/byte 参考，"
      "可与旧 24-batch loss 对照）。")
    A("- `CE_uni / bpb_uni`（跨 ckpt 排名用）：`σ_uni` = v16 `trained_distill.npz` 在同一 (eval, seq) 上按同协议"
      "测得的 σ；所有 ckpt 用同一 σ_uni 重算 `cross_entropy((lg−mean)/σ_uni, y)`。")
    A("- CI：按窗口有放回 bootstrap（n_boot 次，同一窗口索引同时算 acc/CE）；报点估计 [2.5%, 97.5%] 分位。")
    A("- `*` = 非可部署 ckpt（格点/训练配置与部署口径不匹配；仅保留参考，不参与排名）。")
    A("- 旧 24-batch 脚注：`‡` = 历史数字来自 int8 权重口径（W_QMAX=127, hard=True）；"
      "`§` = 历史数字来自 fp32 口径（hard=False + 浮点权重）。无脚注 = 部署口径历史数字。")
    A("")

    # ---------------- 主榜
    A("## 1. 主榜（部署口径；每组按 acc 降序，非可部署 ckpt 置底不排名）")
    A("")
    have_any = False
    eval_labels = sorted({e["eval"] for e in entries.values()}, key=eval_sort_key)
    for elabel in eval_labels:
        es = evalsets.get(elabel, {})
        sub = [e for e in entries.values() if e["eval"] == elabel]
        seqs = sorted({int(e["seq"]) for e in sub})
        A(f"### {elabel} — {_eval_note(es)}")
        A("")
        for seq in seqs:
            rows_e = [e for e in sub if int(e["seq"]) == seq]
            dep = [e for e in rows_e if is_deployable(e["label"], e)]
            nod = [e for e in rows_e if not is_deployable(e["label"], e)]
            dep.sort(key=lambda e: (-e["acc"], e.get("ce_uni", 0.0), e["label"]))
            nod.sort(key=lambda e: (-e["acc"], e["label"]))
            have_any = True
            uni = dep[0].get("temp_uni") if dep else (rows_e[0].get("temp_uni") if rows_e else None)
            uni_src = dep[0].get("temp_uni_source") if dep else (rows_e[0].get("temp_uni_source") if rows_e else "")
            n_win = rows_e[0]["n_windows"] if rows_e else 0
            n_tok = rows_e[0]["n_tokens"] if rows_e else 0
            A(f"**{elabel} | seq={seq}** — n_win={n_win:,}，tokens={n_tok:,}，"
              f"σ_uni={uni:.1f}（{uni_src}）" if uni is not None else
              f"**{elabel} | seq={seq}** — n_win={n_win:,}，tokens={n_tok:,}")
            A("")
            A("| # | ckpt | 配置 | acc% [95% CI] | CE_cal nats [CI] | bpb_cal [CI] | CE_uni nats [CI] | bpb_uni [CI] | σ_own | 旧24b acc% | 新−旧 (pt) |")
            A("|---:|---|---|---|---|---|---|---|---:|---:|---:|")
            for i, e in enumerate(dep, 1):
                rows_md = _rank_row(i, e, old24)
                A(rows_md)
            for e in nod:
                A(_rank_row("—", e, old24))
            A("")
            if dep:
                best = dep[0]
                A(f"> 本组 acc 第一：`{best['label']}` {best['acc'] * 100:.3f}% "
                  f"[{best['acc_ci'][0] * 100:.3f}, {best['acc_ci'][1] * 100:.3f}]"
                  + (f"；CE_uni 最低：`{min(dep, key=lambda x: x['ce_uni'])['label']}` "
                     f"{min(dep, key=lambda x: x['ce_uni'])['ce_uni']:.4f} nats"
                     f"（{min(dep, key=lambda x: x['ce_uni'])['bpb_uni']:.4f} bpb）" if len(dep) > 1 else ""))
                A("")
    if not have_any:
        A("（暂无结果）")
        A("")

    # ---------------- 配对比较
    A("## 2. 配对比较（同窗口集；Δ = B − A；同一轮 bootstrap 两边用同一批窗口索引）")
    A("")
    if cmps:
        items = sorted(cmps.values(), key=lambda c: (eval_sort_key(c["eval"]), int(c["seq"]),
                                                     c.get("pair_order", 0)))
        A("| A | B | eval | seq | Δacc (pt) [95% CI] | P(Δacc>0) | ΔCE_uni (nats) [95% CI] | P(ΔCE_uni<0) | Δbpb_uni [CI] |")
        A("|---|---|---|---:|---|---:|---|---:|---|")
        for c in items:
            A(f"| {c['a']} | {c['b']} | {c['eval']} | {c['seq']} | "
              f"{c['d_acc'] * 100:+.3f} [{c['d_acc_ci'][0] * 100:+.3f}, {c['d_acc_ci'][1] * 100:+.3f}] | "
              f"{c['p_dacc_gt0']:.3f} | "
              f"{c['d_ce_uni']:+.4f} [{c['d_ce_uni_ci'][0]:+.4f}, {c['d_ce_uni_ci'][1]:+.4f}] | "
              f"{c['p_dce_uni_lt0']:.3f} | "
              f"{c['d_bpb_uni']:+.4f} [{c['d_bpb_uni_ci'][0]:+.4f}, {c['d_bpb_uni_ci'][1]:+.4f}] |")
        A("")
        A("> 判读：Δacc>0 且 CI 不含 0（或 P(Δacc>0) ≥ 0.975）→ B 的 acc 显著更高；ΔCE_uni<0 且 CI 不含 0 → "
          "B 的统一温度 CE（自然度/校准）显著更低。`ΔCE_cal`（各自 σ，仅参考）与 `ΔCE_T1` 见 results.json。")
    else:
        A("（本次/历史结果里没有配对比较；用 `--cmp A.npz B.npz` 生成）")
    A("")

    # ---------------- 旧 24-batch 对照
    A("## 3. 旧 24-batch 口径对照（历史数字 vs 本次部署口径复算 vs 新全量）")
    A("")
    A(f"> {OLD_24B_SRC}")
    A("")
    labels_seen: list[str] = []
    for e in entries.values():
        if e["label"] not in labels_seen:
            labels_seen.append(e["label"])

    def _new_pct(label: str, seq: int) -> tuple[float, float, float] | None:
        e = entries.get(f"{label}|eval_old_100k|{seq}")
        if not e:
            return None
        return e["acc"] * 100.0, e["acc_ci"][0] * 100.0, e["acc_ci"][1] * 100.0

    old_rows = []
    old_notes = []
    for lab in labels_seen:
        hist = OLD_24B.get(lab)
        r64 = old24.get(f"{lab}|64")
        r128 = old24.get(f"{lab}|128")
        n64, n128 = _new_pct(lab, 64), _new_pct(lab, 128)
        if hist is None and r64 is None and r128 is None and n64 is None and n128 is None:
            continue
        cfg = OLD_24B_CONFIG[hist[2]] if hist else f"部署口径（int4 W_QMAX=7, hard=True）；{ckpt_note(lab)}"
        mark = OLD_24B_MARK[hist[2]] if hist else ""
        hist_s = f"{hist[0]:.2f} / {hist[1]:.2f}{mark}" if hist else "— / —"
        rec_s = (f"{r64['acc_pct']:.2f} / {r128['acc_pct']:.2f}"
                 if (r64 and r128) else "— / —")
        new64_s = f"{n64[0]:.2f} [{n64[1]:.2f}, {n64[2]:.2f}]" if n64 else "—"
        new128_s = f"{n128[0]:.2f} [{n128[1]:.2f}, {n128[2]:.2f}]" if n128 else "—"
        dep = is_deployable(lab)
        deltas = []
        if hist and n64:
            deltas.append(n64[0] - hist[0])
        if hist and n128:
            deltas.append(n128[0] - hist[1])
        d_s = " / ".join(f"{d:+.2f}" for d in deltas) if deltas else "—"
        if not dep:
            verdict = f"**非可部署（格点不匹配）**：部署口径实测崩到 {n64[0]:.2f}% / {n128[0]:.2f}%" if (n64 and n128) else "**非可部署**"
        elif hist and deltas:
            mx = max(abs(d) for d in deltas)
            if mx >= 0.5:
                verdict = f"⚠ 与历史差 {mx:.2f} 点（≥0.5，超出旧 24-batch 抽样噪声，需查口径）"
            else:
                verdict = f"一致（|Δ|≤{mx:.2f} pt；旧 24-batch 抽样 1σ≈0.22 pt）"
        elif r64 and n64:
            dr = [n64[0] - r64["acc_pct"]]
            if n128 and r128:
                dr.append(n128[0] - r128["acc_pct"])
            verdict = f"无历史数；复算 vs 新全量 |Δ|≤{max(abs(x) for x in dr):.2f} pt（抽样噪声内）"
        else:
            verdict = "—"
        old_rows.append([lab + ("" if dep else " *"), hist_s, rec_s, new64_s, new128_s, d_s, cfg, verdict])
        if hist and n64 and n128:
            old_notes.append((lab, hist, n64[0], n128[0], dep, r64, r128))

    if old_rows:
        A("| ckpt | 旧24b 历史 (64/128) | 旧24b 复算 (64/128) | 新全量 seq64 acc% [CI] | 新全量 seq128 acc% [CI] | 新−旧 (pt) | 历史配置 | 判读 |")
        A("|---|---|---|---|---|---|---|---|")
        for r in old_rows:
            A("| " + " | ".join(r) + " |")
        A("")
        # 自动判读
        dep_deltas = [(lab, abs(n64 - hist[0]), abs(n128 - hist[1]))
                      for lab, hist, n64, n128, dep, _r64, _r128 in old_notes if dep]
        if dep_deltas:
            mx_lab, mx, _ = max(dep_deltas, key=lambda x: x[1])
            mx128 = max(dep_deltas, key=lambda x: x[2])
            A(f"- **部署口径 ckpt 的旧 vs 新**：最大偏差 `{mx_lab}` seq64 {mx:+.2f} pt，"
              f"`{mx128[0]}` seq128 {mx128[2]:+.2f} pt。"
              + ("**差异 ≥0.5 点（>2σ_旧），需要点明：旧 44.06% 与新全量口径不同源/不同抽样**；" if max(mx, mx128[2]) >= 0.5 else
                 "均在旧 24-batch 抽样噪声（1σ≈0.22 pt，~2σ 内）内 → 旧数字可作为量级参照，但**判读 0.2 点级差异必须用新全量 CI**。"))
            A("- 旧 24-batch 只抽 49,152 token（有重叠随机窗），新全量覆盖 99,968 token 且不重叠；"
              "旧 24-batch 的 1σ≈0.22 点，新全量 CI 半宽 ≈ 0.3 点（因不重叠窗前向仅一次，无重叠相关），"
              "两者对 0.2–0.4 点级差异都不够；**新尺用 bootstrap CI 判读，CI 重叠即不可判读**。")
            A("- 旧数字与新全量的 **CE** 也不能混用：旧 `loss`（~2.5 nats）是 `_normed_ce(scale=σ_旧)`（σ_旧≈35044，"
              "取首窗 batch 的 z-std），等价于本表 `CE_cal`（本表 σ_own 取前 32 窗）；本表 `CE_uni` 用 v16 的 σ_uni 统一重算，"
              "是跨 ckpt 比较 CE 的依据。")
        for lab, hist, n64, n128, dep, _r64, _r128 in old_notes:
            if not dep:
                A(f"- `{lab}` 历史 24-batch {hist[0]:.2f}%/{hist[1]:.2f}% 是 **{OLD_24B_CONFIG[hist[2]]}** 下测的；"
                  f"按部署口径（int4 W_QMAX=7, hard=True）载入实测 {n64:.2f}%/{n128:.2f}% —— 权重格点与训练不一致，"
                  f"**不可部署**，只作历史参照（int8 装不进 64 块 ROM；fp32 无量化收益路线）。")
    else:
        A("（暂无 eval_old_100k 的评测结果）")
    A("")

    # ---------------- 附录 A：raw T=1
    A("## 附录 A：raw T=1 CE / bpb（严格按 `_normed_ce(..., scale=1)`；**不入排名**）")
    A("")
    A("> 背景：`hard=True` 的原始 logits 量级 ~3.5e4（旧训练/评测的固定温度 σ≈35044 就是在除它），"
      "raw softmax 极度过自信。T=1 下正确 token 的 CE≈0、错误 token 的 CE≈gap（均 ~2 万 nats），"
      "故 `CE_T1` ≈ 2 万 nats/token、`bpb_T1` ≈ 3 万 bits/byte，**不是压缩率**，只反映 raw 校准失真；"
      "语言建模质量看 `CE_cal/bpb_cal` 与 `CE_uni/bpb_uni`。")
    A("")
    A("| ckpt | eval | seq | CE_T1 (nats) [95% CI] | bpb_T1 [95% CI] | σ_own |")
    A("|---|---|---:|---|---|---:|")
    t1_entries = [e for e in entries.values() if "ce_t1" in e]
    t1_entries.sort(key=lambda e: (eval_sort_key(e["eval"]), int(e["seq"]), -e["acc"], e["label"]))
    for e in t1_entries:
        A(f"| {e['label']}{'' if is_deployable(e['label'], e) else ' *'} | {e['eval']} | {e['seq']} | "
          f"{f_big_ci(e, 'ce_t1')} | {f_big_ci(e, 'bpb_t1')} | {e['temp_own']:.1f} |")
    if not t1_entries:
        A("| — | — | — | — | — | — |")
    A("")

    # ---------------- 跨 tokenizer（BPE）
    bpe_eval = load_bpe_eval_jsons()
    bpe_rows = load_bpe_vs_byte()
    if bpe_eval:
        A("## 附录 B：跨 tokenizer bpb 对照（BPE vs 字节基线，同协议）")
        A("")
        A("> 同协议：全量不重叠窗、前 32 窗测 own-σ、逐 token 去均值 `cross_entropy((lg−mean)/σ, y)` → `CE_cal`；"
          "`bpb = CE_cal / (ln2 * avg_bytes_per_token)`（EOS=0x02 单 token 计 1 byte，avg 按 target token 覆盖字节算）。"
          "跨 tokenizer 温度基准不同，用各自 own-σ（不套 σ_uni）；字节基线取 v16 `trained_distill` 同 eval/ref_seq 的 own-σ `bpb_cal`。")
        A("")
        A("> 来源：`results/bpe/eval_{old,new}_seq{128,64,56,28}.json`（bpe 代理 `eval_bpe.py`，import 本脚本的 `eval_windows/measure_temp`，"
          "与本脚本同一代码路径）。BPE 学生 `tools/tessera/bpe/trained_bpe.npz`（v16 配方，seq128×b32；"
          f"sha `{sha16(ROOT / 'tools' / 'tessera' / 'bpe' / 'trained_bpe.npz')}`）。"
          "**ckpt 事实（bpe 代理确认）**：`trained_bpe.npz` = 训练期 best-val 权重，**step 10500 首次达 val 4.2864** 时保存（mtime 17:43:59）；"
          "其后 11000–20000 步 val 在 4.29–4.33 未再刷新（平台期）；训练于 ~step 20.0–20.5k 因**外部 GPU 争用** CUDA OOM 中断，原计划 30k 未跑完、**不续训**"
          "（val 7.5k–20k 平台，30k 预期增益 ≲0.02 bpb，不影响结论）。8 个 eval JSON 有效。")
        A("")
        A("| BPE ckpt | eval | BPE seq | 窗覆盖字节 | avg B/tok | BPE CE_cal (nats/tok) | BPE bpb_cal [95% CI] | BPE acc | 对照字节 seq | 字节 bpb_cal (v16 own-σ) | Δbpb (BPE−字节) | 相对 | 上下文对齐 |")
        A("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|")
        mis = []
        rows = []
        for d in bpe_eval:
            ev = "eval_old_100k" if d.get("eval") == "old" else "eval_new_1m"
            rows.append((ev, d))
        rows.sort(key=lambda r: (eval_sort_key(r[0]), -int(r[1]["bpe"]["seq"])))
        for ev, d in rows:
            b = d["bpe"]
            bs = int(b["seq"])
            ref = int(d.get("ref_seq", bs))
            br = d["byte_baseline"].get(f"seq{ref}") or d["byte_baseline"].get(str(ref)) or {}
            bb = (br.get("own") or {})
            byte_bpb = bb.get("bpb_cal")
            ref_e = entries.get(f"{REF_CKPT}|{ev}|{ref}")
            if byte_bpb is None or ref_e is None or abs(byte_bpb - ref_e["bpb_cal"]) > 0.002:
                mis.append(f"{ev}/{ref}")
            bo = b.get("own") or {}
            bpb_ci = bo.get("bpb_cal_ci") or [None, None]
            dbp = d["delta_own"]["bpb_byte_over_bpe"]
            rel = d["delta_own"]["relative_improvement_pct"]
            align = {56: "≈匹配（≈130B ↔ 128B）", 28: "≈匹配（≈65B ↔ 64B）",
                     128: "BPE 上下文 2.33×（≈298B ↔ 128B）", 64: "BPE 上下文 1.16×（≈149B ↔ 128B）"}.get(bs, "—")
            ci_s = (f"{bpb_ci[0]:.4f}, {bpb_ci[1]:.4f}" if bpb_ci[0] is not None else "—")
            A(f"| trained_bpe | {ev} | {bs} | {int(b.get('target_bytes', 0)):,} | {b.get('avg_bytes_per_token', 0):.3f} | "
              f"{bo.get('ce_cal', float('nan')):.4f} | {bo.get('bpb_cal', float('nan')):.4f} [{ci_s}] | {b.get('acc_pct', 0):.2f}% | "
              f"{ref} | {byte_bpb:.4f} | {dbp:+.4f} | {rel:+.2f}% | {align} |")
        A("")
        if mis:
            A(f"> 字节基线自检：⚠ 与主榜 v16 不一致 {len(mis)}/{len(rows)} 行：{', '.join(mis)}。")
        else:
            A(f"> 字节基线自检：**{len(rows)}/{len(rows)} 行与主榜 v16 `bpb_cal` 一致（|Δ|≤0.002）**，同协议可直接并表。")
        A("> 判读：`Δbpb = bpb_BPE − bpb_字节`（负 = BPE 更好）；同 eval 下 BPE 各 seq 的 bpb 基本持平（old 2.868–2.880、new 2.795–2.796），"
          "即 BPE 的相对优势不依赖窗长。对字节模型公平的口径看「上下文对齐」列：**old 56↔64 行 Δ≈+0.80 / new Δ≈+0.82 bpb**，"
          "BPE 学生比 v16 学生 bpb 低 **~21–23%**（bpb 3.67→2.87 / 3.62→2.80）；128↔128 行 BPE 上下文是字节的 2.33×，只作参考。"
          "BPE `acc` 12–14% 不可与字节 42–44% 直接比（词表 512、随机 0.2%），跨 tokenizer 只看 bpb。"
          "**归因警告（bpe 报告 §4 同款）**：该 Δ 是「BPE 词表 + corpus_v2(67.6MB)」相对 v16（byte, corpus_en 21.5MB）的**合并效应**；"
          "teacher 自然温度同上下文净效应仅 +0.07~+0.17 bpb（见 B.2），纯 tokenization 归因需 `byte-on-corpus_v2` 对照（未做），"
          "不可把 21–23% 全记在 tokenizer 头上。")
        A("")
        got = load_teacher_eval()
        if got:
            A("### B.2 自然温度参考（bayes/上限参考；**非 deploy 口径，不入排名**）")
            A("")
            A("> 来源 `results/bpe/teacher_eval.json`：teacher 为 float `Teacher` 类（不能走 `TessNet`/own-σ 路径），"
              "用 **raw softmax 自然温度** CE（不除 σ）；全量不重叠窗、同 seq。**混杂警告**：byte teacher `teacher.npz` 训于 "
              "corpus_en 21.5MB（seq64），BPE teacher `teacher_bpe.npz` 训于 corpus_v2 67.6MB（seq128）→ 仅作上限参考，"
              "不可与上表学生 own-σ 数字混比。")
            A("")
            A("| eval | 模型 | seq | acc | CE (nats/tok) | bpb (raw) | Δ(bpb 字节−BPE) |")
            A("|---|---|---:|---:|---:|---:|---:|")
            for ev_key in ("old", "new"):
                ev = "eval_old_100k" if ev_key == "old" else "eval_new_1m"
                ed = got.get("evals", {}).get(ev_key, {})
                for sq in (64, 128):
                    for kind, lab in (("byte", "teacher.npz (byte, float, seq64 训练)"),
                                      ("bpe", "teacher_bpe.npz (BPE, float, seq128 训练)")):
                        r = ed.get(f"{kind}_seq{sq}")
                        if not r:
                            continue
                        d = ed.get(f"delta_bpb_byte_minus_bpe_seq{sq}")
                        ds = f"{d:+.4f}" if isinstance(d, (int, float)) else "—"
                        A(f"| {ev} | {lab} | {sq} | {r.get('acc_pct', float('nan')):.2f}% | "
                          f"{r.get('ce_nats_per_token', float('nan')):.4f} | {r.get('bpb', float('nan')):.4f} | {ds} |")
            A("")
            A("> 判读：同 seq64 下 byte teacher 的 raw bpb 仍优于 BPE teacher（old 2.1614 vs 2.0910，Δ+0.07；new 1.9494 vs 1.7805，Δ+0.17）；"
              "同 seq128 下 byte teacher 退化到 2.7142(old)/2.5383(new)、acc 47.8%/50.8%（注意 `teacher.meta` 的 `val_loss_seq128` 其实是 seq64 上量的："
              "`train_distill.py:295` 用 `min(args.seq,128)`），而 BPE teacher 在 seq128 为 2.0737/1.7568 更稳。greedy 生成参考见 bpe 的 `gen.json`。")
            A("")
    elif bpe_rows is not None:
        A("## 附录 B：跨 tokenizer bpb 对照（BPE vs 字节基线，同协议）")
        A("")
        A("> 同协议：全量不重叠窗、前 32 窗测 own-σ、逐 token 去均值 `cross_entropy((lg−mean)/σ, y)` → `CE_cal`；"
          "EOS(0x02) 单独 token 且计 1 byte；`bpb = CE_cal / (ln2 * avg_bytes_per_token)`。"
          "跨 tokenizer 用各自 own-σ（温度基准不同，不套 σ_uni）。字节基线的 `bpb_cal`（own-σ）取自本表主榜，"
          "对照列取同 (eval, seq) 的 `trained_distill`。")
        A("")
        A("| label | eval | seq | CE_cal (nats/tok) | avg bytes/tok | bpb_cal | 字节基线 bpb_cal (v16) | Δbpb (BPE−字节) | note |")
        A("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in bpe_rows:
            lab = r.get("label", "?")
            ev = r.get("eval", "?")
            sq = r.get("seq", "?")
            ce = r.get("ce_cal")
            ab = r.get("avg_bytes_per_token")
            bp = r.get("bpb_cal")
            if bp is None and ce is not None and ab:
                bp = bpb(ce, ab)
            ref = entries.get(f"{REF_CKPT}|{ev}|{sq}")
            ref_bpb = ref.get("bpb_cal") if ref else None
            if bp is not None and ref_bpb is not None:
                dbp = f"{bp - ref_bpb:+.4f}"
                rb = f"{ref_bpb:.4f}"
            else:
                dbp = rb = "—"
            def _f(v, nd=4):
                return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"
            A(f"| {lab} | {ev} | {sq} | {_f(ce)} | {_f(ab, 3)} | {_f(bp)} | {rb} | {dbp} | {r.get('note', '')} |")
        A("")
        A("> 判读：Δbpb<0 → BPE 比字节基线压缩更好（同文本同 EOS 集；own-σ 校准后同协议可比）。"
          "注意两把尺的绝对 bpb 不可与旧 24-batch loss 混用。")
        A("")

    # ---------------- 备注
    A("## 备注")
    A("")
    A("- **温度不可比**：`σ_own` 因 ckpt 而异（v16 ≈ 35044；from_mem 曾 ≈ 1.1e5）；"
      "`CE_cal` 是各自校准后的可读值，跨 ckpt 比较请用 `CE_uni/bpb_uni`（统一 σ_uni = v16 的 σ）。")
    A("- **非可部署 ckpt**：`trained_i8.npz`（int8 权重 W_QMAX=127 训练）与 `trained_float.npz`（fp32 权重、"
      "hard=False 训练）按部署口径（int4 W_QMAX=7 + hard=True）载入会崩（~21% / ~16%）；"
      "它们的历史 24-batch 数字是在各自配置下测的（见第 3 节脚注），不是部署可得分数。")
    A("- **评测集**：`eval_old_100k.bin` = `corpus_en.txt` 尾 100,000 B（旧 val，旧模型没见过）；"
      "`eval_new_1m.bin` = 新语料留出书目（≥1M B，EOS 已插，任何训练不得使用）。"
      "若 `eval_old_100k.bin` 尚未产出，脚本回退 `corpus_en.txt` 尾 100k 内存切片（只读），文件出来后重跑覆盖同 key。")
    A("- **BPE 对齐**：BPE 侧按同协议（own-σ `CE_cal`、全量不重叠窗、`bpb=CE_cal/(ln2*avg_bytes_per_token)`）"
      "算好后把 `results/bpe/bpe_vs_byte.json` 放进仓库，重跑本脚本即自动并入附录 B；"
      "或直接把 `CE_cal`(nats/tok)、`avg_bytes_per_token`、`n_tokens`、`n_win`、`σ_own` 发给 eval 任务手工并入。")
    A("- **复跑**（仓库根目录，`.venv_gpu`）：")
    A("")
    A("```powershell")
    A('$py = ".\\.venv_gpu\\Scripts\\python.exe"')
    A("# 基线全量（默认 ckpt 5 个 × 默认评测集 × seq 64/128）")
    A("& $py tools\\tessera\\eval_v2.py")
    A("# exp ckpt 排名 + 与 v16 配对差")
    A("& $py tools\\tessera\\eval_v2.py --ckpt trained_distill.npz exp/S0.npz exp/S1.npz `")
    A("      --cmp trained_distill.npz exp/S0.npz --cmp trained_distill.npz exp/S1.npz")
    A("```")
    A("")
    A("> 历史运行记录见 `results.json` 的 `runs`；最近一次控制台输出见 `last_run.log`。")
    A("")

    # ---------------- 附录 C：终点汇总
    A("## 附录 C：终点汇总（定稿口径 / 数据源 sha256 / 温度协议 / 产物）")
    A("")
    A("### C.0 终局结论（定稿）")
    A("")
    A("- **部署建议：不替换生产，v16（`trained_distill.npz`）继续作为部署权重（v17 = 否）**。"
      "30k 满跑 `exp/best_S3_30k.npz`（S3 配置：seq128×b32 + corpus_v2_train + teacher.npz，30k 步，best-val @27500，sha `785e8cbc2e748086…`）"
      "在 4 个 (eval, seq) 格全部低于 v16：acc −0.39 ~ −1.85 pt（配对 Δacc 95% CI 全不含 0，P(Δ>0)=0.000），"
      "统一温度 CE_uni 差 +0.042 ~ +0.091 nats、bpb_uni 差 +0.060 ~ +0.131（全 P(Δ<0)=0.000，变差）。"
      "具体：v16→best Δacc old64 −1.545 [−1.760,−1.339]、old128 −0.389 [−0.622,−0.144]、new64 −1.851 [−1.921,−1.783]、new128 −0.562 [−0.635,−0.488]；"
      "Δbpb_uni old64 +0.1286、old128 +0.0600、new64 +0.1308、new128 +0.0615。")
    A("- **30k ≈ 8k（S3），配方已进平台**：相对 `exp/S3`（8k），new1m 两格 acc +0.012 [−0.052,+0.080] / −0.016 [−0.082,+0.048]（CI 跨 0，ns）且 CE_uni −0.0029（P(Δ<0)=1.000，仅微弱）；"
      "old100k 两格 acc −0.182 [−0.409,+0.013] / −0.354 [−0.553,−0.166] pt、CE_uni +0.0028 / +0.0039（略差）。"
      "疑似原因：teacher.npz 真实 seq128 仅 47.80%（附录 B.2；`teacher.meta` 的 seq128 读数实为 seq64），seq128 蒸馏上限被教师压住。")
    A("- **部署口径排名（主榜 acc）**：v16 `trained_distill`（old64 43.859 / new64 44.289 / old128 42.784 / new128 43.264）"
      "> `trained_v2c`（43.561 / 43.281 / 42.558 / 42.514，v16 高 0.23–1.01 pt）> `trained_from_mem`（40.697 / 37.850 / 39.515 / 36.841）"
      "> exp S0–S3 8k 与 best_S3_30k（old64 42.3–42.5、new64 42.4–42.5、old128 41.0–42.75、new128 41.3–42.7，均低于 v16 同格）"
      "≫ `trained_i8` *（21.2 / 21.8 / 20.6 / 21.3）> `trained_float` *（16.2 / 14.8 / 16.2 / 14.6，非部署口径仅参考）。")
    A("- **acc 与 bpb 的取舍**：`trained_v2c` 在 4 格的统一温度 CE_uni/bpb_uni 均低于 v16（old64 2.4628/3.5531 vs 2.5105/3.6219；old128 2.4908/3.5934 vs 2.5431/3.6689；"
      "new64 2.4260/3.5000 vs 2.4681/3.5608；new128 2.4562/3.5435 vs 2.5059/3.6152），但 acc 低 0.23–1.01 pt；主排名按 acc → v16 第一；若按压缩率（bpb）选则 v2c 最优，部署仍维持 v16。")
    A("- **BPE 跨 tokenizer（附录 B）**：`trained_bpe.npz`（V=512，best-val @10500）bpb_cal 2.79–2.88，对照字节基线 v16 3.56–3.67（同协议、以 bpb=bits/byte 对齐）；"
      "但 Δbpb −0.74 ~ −0.82（−20.5% ~ −22.7%）是「BPE 词表 + corpus_v2 67.6MB」相对 v16（byte + corpus_en 21.5MB）的合并效应，"
      "teacher 同上下文净效应仅 +0.07 ~ +0.17 bpb（B.2）；纯 tokenization 归因需 byte-on-corpus_v2 对照（未做）。")
    A("- **旧 44.06% 口径 vs 本榜全量口径**：v16 旧 24-batch（seq64，24×32 重叠窗、49,152 tok）44.06% vs 新全量 old100k seq64 43.859% [43.552, 44.196] → −0.20 pt（≈0.9σ，CI 重叠，属采样波动，**不显著**）；"
      "新留出集 new1m seq64 44.289% [44.184, 44.400] 略易（比 old100k +0.43 pt、比旧口径 +0.23 pt）；seq128 为 old100k 42.784%、new1m 43.264%（new 集 +0.48 pt）。"
      "结论：旧 44.06 与新全量差异不大；若拿旧 seq64 44.06 对比新 seq128 43.264（−0.80）是 seq 不可比，不是口径失真。")
    A("")
    A("### C.1 数据源与 ckpt 指纹（sha256 前 16 位；ckpt 行 = 评测时点记录 / 其余 = 生成时点磁盘快照）")
    A("")
    A("| 文件 | 字节数 | sha256[:16] | 备注 |")
    A("|---|---:|---|---|")
    _rec = {
        "tools/tessera/trained_distill.npz": "v16 生产（**评测时点** 18:34:37 前读取；HEAD 同；v16 行与 σ_uni 均由此权重算得）",
        "tools/tessera/trained.npz": "v16 生产（HEAD 同；= trained_distill.npz 同一权重）",
    }
    for p in ["tools/tessera/data/eval_old_100k.bin", "tools/tessera/data/eval_new_1m.bin",
              "tools/tessera/data/corpus_en.txt", "tools/tessera/data/corpus_v2_train.txt",
              "tools/tessera/trained_distill.npz", "tools/tessera/trained.npz", "tools/tessera/trained_v2c.npz",
              "tools/tessera/exp/S0.npz", "tools/tessera/exp/S1.npz", "tools/tessera/exp/S2.npz",
              "tools/tessera/exp/S3.npz", "tools/tessera/exp/best_S3_30k.npz",
              "tools/tessera/bpe/trained_bpe.npz", "results/vectors/golden_board_prompts.json"]:
        fp = ROOT / p
        if p in _rec:
            live = sha16(fp) if fp.exists() else None
            note = _rec[p]
            if live is not None and live != V16_SHA16:
                note += f"；**磁盘现为 `{live}`（已被 best_S3_30k 替换，见文首告警）**"
            elif live is None:
                note += "；磁盘缺失"
            A(f"| `{p}` | {fp.stat().st_size:,} | `{V16_SHA16}` | {note} |")
        elif fp.exists():
            A(f"| `{p}` | {fp.stat().st_size:,} | `{sha16(fp)}` | 生成时点磁盘快照 |")
        else:
            A(f"| `{p}` | — | — | 缺失 |")
    A("")
    A("> `trained_distill.npz` / `trained.npz` 两行的 sha 是 **评测时点（18:34:37 前）的 v16**（`c4a36f80…`），与 `results.json` 的 `ckpt_sha16` 一致；"
      "若磁盘后来被替换成 `best_S3_30k`（`785e8cbc…`），以本表记录与文首告警为准，**不要**用当前磁盘权重重算 v16 行。")
    A("> `best_S3_30k.npz` 训练中会被 best-val 覆盖，以训练结束后的 sha 为准；`eval_old_100k.bin` / `eval_new_1m.bin` 为固定留出集。")
    A("")
    A("### C.2 评测口径（写死）")
    A("")
    A("- **部署口径**：`T.TessNet(hard=True)` + npz 权重（int4 W_QMAX=7，硬量化前向，与 RTL 部署逐位一致）；argmax 用原始 logits。")
    A("- **全量不重叠窗**：`x=tok[i:i+seq], y=tok[i+1:i+seq+1]`，`i = 0, seq, 2seq, ...`；末尾不足 `seq+1` 的窗口丢弃。"
      "`eval_old_100k.bin`(100,000 B) → n_win 1562(seq64)/781(seq128)、tokens 99,968；`eval_new_1m.bin`(1,000,133 B) → n_win 15,627/7,813、tokens 1,000,128/1,000,064。")
    A("- **CE / bpb**：`CE_uni = mean CE((lg−mean)/σ_uni, y)`（σ_uni = v16 `trained_distill` 同 (eval,seq) 的 own-σ，跨 ckpt 同温可比）；"
      "`bpb_uni = CE_uni/ln2`（字节级模型 = 每字节比特数）；`CE_cal/bpb_cal` 用各自 own-σ（同 ckpt 同温度协议）、`σ_own` 为该 ckpt 在该 (eval,seq) 的前 32 窗 token logits 标准差（clamp≥1）。"
      "主排名用 acc + CE_uni/bpb_uni；raw T=1（`_normed_ce(scale=1)`）仅附录 A 记录（raw softmax 极度过自信，非压缩率）。")
    A("- **CI**：对窗口做 bootstrap（有放回重采样 `n_boot=1000` 次；每轮重采样窗口、窗口内 token 全取；acc 与 CE 都算），报均值与 [2.5%,97.5%] 分位；"
      "配对差用同一批重采样窗口索引（pair Δ = B − A）。RNG seed=1234。")
    A("- **温度协议**：`z = lg − mean(lg)`（逐 token 去均值）；`σ_own = std(z)`（前 32 窗）；`σ_uni` = v16 同 (eval,seq) 的 σ_own；"
      "跨 tokenizer 用各自 own-σ（BPE 侧 `bpb=CE_cal/(ln2*avg_bytes_per_token)`，EOS=0x02 计 1B）。")
    A("")
    A("### C.3 复跑命令（仓库根目录，`.venv_gpu`）")
    A("")
    A("> ⚠ 复跑前先确认 `trained_distill.npz` 与 `trained.npz` 的 sha16 = `c4a36f80…`（v16）；若磁盘现为 `785e8cbc…`（= `best_S3_30k`），"
      "先回退（权重 `git checkout -- tools/tessera/trained_distill.npz tools/tessera/trained.npz`；`mem/` 与 `rtl/params.svh` 从 `results/mem_v16_backup/` 恢复，**勿 `git checkout mem/`**，HEAD 的 mem 是 12-11 v7 旧版），"
      "否则「一键复跑基线」会把 best 的数字写进 `trained_distill` 行、覆盖 v16 缓存（且 σ_uni 变成 best 的）。")
    A("")
    A("```powershell")
    A('$py = ".\\.venv_gpu\\Scripts\\python.exe"')
    A("# 一键复跑基线（5 ckpt × 默认评测集 × seq 64/128）—— 仅在磁盘 trained_distill.npz = v16（c4a36f80…）时运行")
    A("& $py tools\\tessera\\eval_v2.py")
    A("# exp 排名 + 配对差（Δ = B − A）")
    A("& $py tools\\tessera\\eval_v2.py --ckpt exp/S3.npz --cmp trained_distill.npz exp/S3.npz --cmp exp/S1.npz exp/S3.npz")
    A("# 30k 满跑复评（best_S3_30k.npz 落盘后）")
    A("& $py tools\\tessera\\eval_v2.py --ckpt exp/best_S3_30k.npz --cmp trained_distill.npz exp/best_S3_30k.npz `")
    A("      --cmp exp/S3.npz exp/best_S3_30k.npz")
    A("# 只重生成 leaderboard（不重跑评测；含附录 B/C）")
    A("& $py tools\\tessera\\eval_v2.py --leaderboard-only")
    A("```")
    A("")
    A("### C.4 产物清单")
    A("")
    A("- `tools/tessera/eval_v2.py`（本脚本；用法见文件头 docstring）")
    A("- `results/eval_v2/leaderboard.md`（本表，含主榜/配对/旧口径对照/附录 A/B/C）、`results/eval_v2/results.json`（全部 entries + comparisons + runs，含 bootstrap CI；`entries[*].ckpt_sha16` / `runs[*].ckpt_sha16` 记录评测时点权重 sha，可证 v16 行来源）")
    A("- `results/bpe/eval_{old,new}_seq{128,64,56,28}.json`（BPE 跨 tokenizer 原始结果，附录 B 数据源）")
    A("- `results/exp/S*.log`、`results/exp/best_S3_30k.log`、`results/exp/train_log.md`（S0–S3 与 30k 满跑的训练配置/日志）")
    A("- 数据：`tools/tessera/data/eval_old_100k.bin` = `corpus_en.txt` 尾 100,000 B；`eval_new_1m.bin` = 留出书目（≥1M B，EOS 已插，未进任何训练）")
    A("")
    A("### C.5 生产权重替换事件记录（2026-12-15，已回退）")
    A("")
    A("- 18:34:00 落盘的 `exp/best_S3_30k.npz`（sha `785e8cbc…`）被部署流程误替换进生产：18:34:49 起 `trained_distill.npz`/`trained.npz` = `785e8cbc…`，"
      "`mem/` 与 `rtl/params.svh` 随之按 best 重生（18:34:49–18:35:20），`distill_meta.json` 被改写，`results/vectors/golden_board_prompts.json` 于 18:34:58 按 best mem 生成（旧 sha `5a9960e4…`）；"
      "**18:34:49–18:41 期间的仿真/板测跑在 best 上，须在 v16 上重跑**。")
    A("- **本榜 v16 行与 σ_uni 不受影响**：评测读取发生在 18:34:17–18:34:37（替换之前），`results.json` 的 `entries[*].ckpt_sha16` / `runs[-1].ckpt_sha16` 记录 `trained_distill = c4a36f807aeb169d`（v16），无需重评。")
    A("- **回退（18:41–18:42 完成）**：`trained_distill.npz`/`trained.npz` = `c4a36f807aeb169d`（git HEAD）；`mem/`（59 文件）与 `rtl/params.svh` 从 `results/mem_v16_backup/`（12-15 12:44 备份）恢复，逐文件 sha 与备份一致"
      "（现 `mem/emb.mem`=`e331f5b4…`、`mem/w.mem`=`b1af8d24…`、`mem/hex/w.mem`=`df5bf16e…`、`rtl/params.svh`=`1f1ac445…`）；"
      "`distill_meta.json` = `6bca6dc6…`（12,885 B，git HEAD）；`results/vectors/golden_board_prompts.json` 18:42:13 按 v16 mem 重生 = `d57eb619d36164f9`（1,789 B）；`python_selftest.log` 18:42:15 全部通过。"
      "**注意：`git checkout mem/` 会翻出 12-11 v7 旧版，须用 `results/mem_v16_backup/`。**")
    A("- 部署结论仍为 **v17=否，v16 生产**（见 C.0）；数字自此定稿。")
    A("")
    return "\n".join(L) + "\n"


def _rank_row(rank, e: dict, old24: dict) -> str:
    lab = e["label"] + ("" if is_deployable(e["label"], e) else " *")
    seq = int(e["seq"])
    note = ckpt_note(e["label"])
    hist = OLD_24B.get(e["label"])
    if hist and e["eval"] == "eval_old_100k":
        oldv = hist[0] if seq == 64 else (hist[1] if seq == 128 else None)
        if oldv is not None:
            old_s = f"{oldv:.2f}{OLD_24B_MARK[hist[2]]}"
            delta_s = f_signed_pct(e["acc"] - oldv / 100.0)
        else:
            old_s = delta_s = "—"
    else:
        old_s = delta_s = "—"
    return (f"| {rank} | {lab} | {note} | {f_acc(e)} | {f_ce(e, 'ce_cal')} | {f_ce(e, 'bpb_cal')} | "
            f"{f_ce(e, 'ce_uni')} | {f_ce(e, 'bpb_uni')} | {e['temp_own']:.1f} | {old_s} | {delta_s} |")


def load_bpe_vs_byte():
    """可选：读取 results/bpe/bpe_vs_byte.json（BPE 代理产出；schema 见文件头 docstring）。"""
    p = ROOT / "results" / "bpe" / "bpe_vs_byte.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    rows = d.get("rows", d) if isinstance(d, dict) else d
    return rows if isinstance(rows, list) else None


def sha16(path, n: int = 16) -> str:
    """sha256 前 n 位（文件不存在返回 MISSING）。"""
    p = Path(path)
    if not p.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def load_bpe_eval_jsons():
    """读取 bpe 代理产出的 results/bpe/eval_{old,new}_seq{128,64,56,28}.json（rich 附录 B）。"""
    d = ROOT / "results" / "bpe"
    out = []
    for tag in ("old", "new"):
        for sq in (128, 64, 56, 28):
            p = d / f"eval_{tag}_seq{sq}.json"
            if not p.exists():
                continue
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
    return out


def load_teacher_eval():
    """读取 bpe 代理产出的 results/bpe/teacher_eval.json（自然温度 teacher 参考，非 deploy 口径）。"""
    p = ROOT / "results" / "bpe" / "teacher_eval.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_leaderboard(res: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_leaderboard(res)
    p = out_dir / "leaderboard.md"
    p.write_text(md, encoding="utf-8")
    return p


# ====================================================================== 主流程
def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    epilog = (
        "示例：\n"
        "  python eval_v2.py                                   # 一键复跑基线（5 ckpt × 默认评测集 × seq 64/128）\n"
        "  python eval_v2.py --ckpt trained_distill.npz exp/S0.npz --eval-file eval_old_100k.bin\n"
        "  python eval_v2.py --cmp trained_distill.npz exp/S0.npz --seq 64 128\n"
        "  python eval_v2.py --eval-file eval_new_1m.bin\n"
        "注：--cmp A B 的 Δ = B − A；可重复多组（--cmp a b --cmp c d）。"
    )
    ap = argparse.ArgumentParser(
        description="eval-v2：部署口径 hard=True 全量评测 + bootstrap 95% CI + bpb + 配对差 CI",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=epilog)
    ap.add_argument("--ckpt", action="extend", nargs="+", default=None, metavar="PATH|LABEL=PATH",
                    help="要评的 ckpt（可多个/可重复）；默认基线 5 个")
    ap.add_argument("--cmp", action="append", nargs="+", default=None, metavar="A B [C D ...]",
                    help="配对比较（Δ=B−A，成对）；可重复")
    ap.add_argument("--seq", action="extend", nargs="+", type=int, default=None, metavar="INT",
                    help="评测窗长，默认 64 128")
    ap.add_argument("--eval-file", action="extend", nargs="+", default=None, metavar="FILE",
                    help="评测文件（相对 tools/tessera/data/ 或绝对）；默认 eval_old_100k.bin + eval_new_1m.bin")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=128, help="每次前向窗口数（只影响显存/速度）")
    ap.add_argument("--seed", type=int, default=1234, help="bootstrap RNG 种子")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--no-leaderboard", action="store_true")
    ap.add_argument("--no-recheck-old24", action="store_true")
    ap.add_argument("--leaderboard-only", action="store_true",
                    help="不重跑评测：只按已有 results.json 重新生成 leaderboard.md")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    if not out_dir.is_absolute():
        out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_json = out_dir / "results.json"
    if a.leaderboard_only:
        res = json.loads(results_json.read_text(encoding="utf-8"))
        lb = write_leaderboard(res, out_dir)
        print(f"[eval-v2] leaderboard 重生成 -> {lb}  (entries {len(res['entries'])}, comparisons {len(res['comparisons'])})")
        return 0
    seqs = a.seq if a.seq else [64, 128]
    seqs = list(dict.fromkeys(seqs))
    n_boot = int(a.n_boot)

    _LOG_LINES.clear()
    log(f"[eval-v2] {now_iso()}  device={a.device}  n_boot={n_boot}  seed={a.seed}  batch={a.batch}  hard={HARD}  wqmax={WQMAX}")
    log(f"[eval-v2] cwd={Path.cwd()}  out={out_dir}")

    specs, path_label, pairs = build_specs(a)
    labels = [lab for lab, _ in specs]
    log(f"[eval-v2] ckpt ({len(specs)}): " + ", ".join(labels))
    if pairs:
        log(f"[eval-v2] cmp ({len(pairs)}): " + "; ".join(f"{b}−{a_}" for a_, b in pairs))

    # ---- 评测集
    explicit = a.eval_file is not None
    names = list(a.eval_file) if explicit else list(DEFAULT_EVAL_FILES)
    eval_sets: list[tuple[str, np.ndarray, dict]] = []
    used_eval_labels: set[str] = set()
    for nm in names:
        r = load_eval(nm, DATA_DIR, CORPUS, allow_fallback=True)
        if r is None:
            if explicit:
                raise SystemExit(f"[eval-v2] 评测文件不存在: {nm}（相对 {DATA_DIR} 或绝对路径）")
            log(f"[eval-v2] 跳过不存在的默认评测文件: {nm}（data 代理尚未产出？）")
            continue
        label, tok, info = r
        if label in used_eval_labels:
            label = f"{label}_{info['sha256_16'][:6]}"
        used_eval_labels.add(label)
        eval_sets.append((label, tok, info))
        log(f"[eval] {label}: {info['bytes']:,} B  sha256:16={info['sha256_16']}  source={info['source']}"
            + (f"  identical_to_corpus_tail={info.get('identical_to_corpus_tail')}"
               if "identical_to_corpus_tail" in info else ""))
    if not eval_sets:
        raise SystemExit("[eval-v2] 没有可用的评测文件")

    # ---- 载入模型
    dev = pick_device(a.device)
    nets = {}
    ckpt_sha: dict[str, str] = {}
    for lab, p in specs:
        t0 = time.time()
        nets[lab] = load_net(p, dev)
        ckpt_sha[lab] = sha16_file(p)
        log(f"[load] {lab:24s} <- {p}  ({time.time() - t0:.2f}s)")

    # ---- 已有结果（合并）
    res = load_results(results_json)
    res["tool"] = "tools/tessera/eval_v2.py"
    res["protocol"] = {
        "hard": HARD, "wqmax": WQMAX,
        "windows": "full non-overlapping: x=tok[i:i+seq], y=tok[i+1:i+seq+1], i=0,seq,...; n_win=(N-1)//seq",
        "acc": "argmax(raw logits) vs y",
        "temp": "sigma_own = mean over first 32 windows of per-token z.std(vocab), z=lg-mean(lg,-1), clamp>=1",
        "ce_cal": "T=1 with temp=sigma_own: mean cross_entropy((lg-mean)/sigma_own, y), nats",
        "bpb_cal": "CE_cal / ln2",
        "ce_uni": "temp=sigma_uni (v16 trained_distill sigma on same eval/seq): mean cross_entropy((lg-mean)/sigma_uni, y)",
        "bpb_uni": "CE_uni / ln2",
        "ce_t1": "raw T=1: mean cross_entropy(lg-mean, y), nats (appendix only, not ranked)",
        "bootstrap": "window resample with replacement; same index matrix for all metrics & paired sides; quantiles [2.5,97.5]",
        "n_boot": n_boot, "boot_seed": int(a.seed),
    }
    entries = res["entries"]
    comparisons = res["comparisons"]
    old24 = res["old24_recheck"]
    evalsets = res["eval_sets"]
    run_rec = {
        "ts": now_iso(), "tag": a.tag, "ckpts": {lab: str(p) for lab, p in specs},
        "ckpt_sha16": dict(ckpt_sha), "evals": [el for el, _t, _i in eval_sets],
        "seqs": seqs, "n_boot": n_boot, "seed": int(a.seed), "batch": a.batch,
        "device": str(dev), "cmp": [list(pr) for pr in pairs],
        "recheck_old24": not a.no_recheck_old24,
    }

    # 温度参考（v16）网络懒加载
    ref_path = HERE / "trained_distill.npz"
    ref_net = None

    # ---- 旧 24-batch 口径复算（与 eval 文件无关，始终对 corpus_en tail 100k）
    if not a.no_recheck_old24:
        if CORPUS.exists():
            va_old = np.fromfile(CORPUS, dtype=np.uint8)[-FALLBACK_OLD_N:]
            log(f"\n[old24] 复算（部署口径 hard=True，corpus_en.txt 尾 {va_old.size:,} B；"
                f"24×32 随机窗 seed 1234，49,152 token）")
            for lab, p in specs:
                for seq in seqs:
                    key = f"{lab}|{seq}"
                    prev = old24.get(key)
                    if prev and prev.get("ckpt_sha16") == ckpt_sha[lab] and prev.get("wqmax") == WQMAX \
                            and prev.get("hard") is True and prev.get("n_tokens") == 24 * 32 * seq:
                        log(f"[old24] {lab:24s} seq{seq:3d} 复算缓存命中: acc {prev['acc_pct']:.2f}%  "
                            f"loss {prev['loss_scaled']:.4f}  σ={prev['sigma']:.1f}")
                        continue
                    t0 = time.time()
                    r = recheck_old24(nets[lab], va_old, seq, dev)
                    r.update({"ckpt": lab, "ckpt_path": str(p), "ckpt_sha16": ckpt_sha[lab],
                              "seq": seq, "hard": HARD, "wqmax": WQMAX,
                              "protocol": "24x32 random windows seed 1234 on corpus_en.txt tail 100k; "
                                          "T.val_eval; sigma from first-batch z-std",
                              "eval": "corpus_en.txt tail 100k (= eval_old_100k 同源)",
                              "ts": now_iso()})
                    old24[key] = r
                    log(f"[old24] {lab:24s} seq{seq:3d} acc {r['acc_pct']:.2f}%  loss {r['loss_scaled']:.4f}  "
                        f"σ={r['sigma']:.1f}  ({time.time() - t0:.2f}s)")
        else:
            log(f"[old24] 跳过：{CORPUS} 不存在")

    # ---- 主循环：eval 文件 → seq → ckpt
    for (elabel, tok, einfo) in eval_sets:
        evalsets[elabel] = {
            "path": einfo.get("path"), "bytes": einfo["bytes"], "sha256_16": einfo["sha256_16"],
            "source": einfo["source"],
            "identical_to_corpus_tail": einfo.get("identical_to_corpus_tail"),
            "corpus_tail_sha256_16": einfo.get("corpus_tail_sha256_16"),
        }
        for seq in seqs:
            x, y = make_windows(tok, seq)
            n_win = int(x.shape[0])
            n_tok = n_win * seq
            log("")
            log(f"=== {elabel} | seq={seq} | n_win={n_win:,} | tokens={n_tok:,} | "
                f"bytes={einfo['bytes']:,} sha16={einfo['sha256_16']} ---")
            # 1) 测各 ckpt 的 σ_own（仅前 32 窗）
            temp_own: dict[str, tuple[float, float]] = {}
            for lab, p in specs:
                temp_own[lab] = measure_temp(nets[lab], x, seq, dev, a.batch)
            # 2) 统一温度 σ_uni（v16）
            if REF_CKPT in temp_own:
                temp_uni = temp_own[REF_CKPT][0]
                uni_src = f"{REF_CKPT} (v16 生产)"
            elif ref_path.exists():
                if ref_net is None:
                    t0 = time.time()
                    ref_net = load_net(ref_path, dev)
                    log(f"[load] (温度参考) trained_distill <- {ref_path}  ({time.time() - t0:.2f}s)")
                temp_uni, _ = measure_temp(ref_net, x, seq, dev, a.batch)
                uni_src = f"{REF_CKPT} (v16 生产; 自动加载作温度参考)"
            else:
                temp_uni = float(np.median([v[0] for v in temp_own.values()]))
                uni_src = "median(本次 ckpt; v16 不在)"
            log("[temp] σ_own: " + "  ".join(f"{lab}={temp_own[lab][0]:.1f}" for lab in labels))
            log(f"[temp] σ_uni = {temp_uni:.1f}  <- {uni_src}")
            # 3) 全量前向 + bootstrap
            win_cache: dict[tuple[str, str, int], tuple[np.ndarray, dict[str, np.ndarray]]] = {}
            rows_out = []
            for lab, p in specs:
                t0 = time.time()
                tau, tau_raw = temp_own[lab]
                wa, wc = eval_windows(nets[lab], x, y, seq, dev, a.batch,
                                     {"cal": tau, "uni": temp_uni, "t1": 1.0})
                dt = time.time() - t0
                win_cache[(lab, elabel, seq)] = (wa, wc)
                boot = bootstrap_means(
                    {"acc": wa, "ce_cal": wc["cal"], "ce_uni": wc["uni"], "ce_t1": wc["t1"]},
                    n_boot, a.seed)
                st_acc = summarize(wa, boot["acc"])
                st_cal = summarize(wc["cal"], boot["ce_cal"])
                st_uni = summarize(wc["uni"], boot["ce_uni"])
                st_t1 = summarize(wc["t1"], boot["ce_t1"])
                e = {
                    "label": lab, "ckpt": str(p), "ckpt_sha16": ckpt_sha[lab],
                    "eval": elabel, "eval_path": einfo.get("path"),
                    "eval_sha16": einfo["sha256_16"], "eval_bytes": einfo["bytes"],
                    "deployable": is_deployable(lab),
                    "seq": seq, "n_windows": n_win, "n_tokens": n_tok,
                    "hard": HARD, "wqmax": WQMAX,
                    "temp_own": round(tau, 2), "temp_own_raw": round(tau_raw, 2),
                    "temp_uni": round(temp_uni, 2), "temp_uni_source": uni_src,
                    "acc": st_acc["point"], "acc_ci": st_acc["ci"], "acc_boot_mean": st_acc["boot_mean"],
                    "ce_cal": st_cal["point"], "ce_cal_ci": st_cal["ci"], "ce_cal_boot_mean": st_cal["boot_mean"],
                    "bpb_cal": bpb(st_cal["point"]), "bpb_cal_ci": [bpb(st_cal["ci"][0]), bpb(st_cal["ci"][1])],
                    "bpb_cal_boot_mean": bpb(st_cal["boot_mean"]),
                    "ce_uni": st_uni["point"], "ce_uni_ci": st_uni["ci"], "ce_uni_boot_mean": st_uni["boot_mean"],
                    "bpb_uni": bpb(st_uni["point"]), "bpb_uni_ci": [bpb(st_uni["ci"][0]), bpb(st_uni["ci"][1])],
                    "bpb_uni_boot_mean": bpb(st_uni["boot_mean"]),
                    "ce_t1": st_t1["point"], "ce_t1_ci": st_t1["ci"], "ce_t1_boot_mean": st_t1["boot_mean"],
                    "bpb_t1": bpb(st_t1["point"]), "bpb_t1_ci": [bpb(st_t1["ci"][0]), bpb(st_t1["ci"][1])],
                    "bpb_t1_boot_mean": bpb(st_t1["boot_mean"]),
                    "n_boot": n_boot, "boot_seed": int(a.seed), "device": str(dev),
                    "seconds": round(dt, 2), "ts": now_iso(),
                }
                entries[f"{lab}|{elabel}|{seq}"] = e
                rows_out.append(e)
                log(f"[eval] {lab:24s} acc {e['acc'] * 100:6.3f}% {f_acc_ci(e)}  CE_cal {e['ce_cal']:.4f}  "
                    f"bpb_cal {e['bpb_cal']:.4f}  CE_uni {e['ce_uni']:.4f}  ({dt:.1f}s)")
            # 4) 控制台表格（部署可评估按 acc 降序；非可部署置底）
            dep = [e for e in rows_out if is_deployable(e["label"], e)]
            nod = [e for e in rows_out if not is_deployable(e["label"], e)]
            dep.sort(key=lambda e: (-e["acc"], e.get("ce_uni", 0.0), e["label"]))
            nod.sort(key=lambda e: (-e["acc"], e["label"]))
            tbl_rows = []
            for i, e in enumerate(dep, 1):
                tbl_rows.append([f"{i}", e["label"], f_acc(e), f_ce(e, "ce_cal"), f_ce(e, "bpb_cal"),
                                 f_ce(e, "ce_uni"), f_ce(e, "bpb_uni"), f"{e['temp_own']:.1f}", f"{e['seconds']:.1f}"])
            for e in nod:
                tbl_rows.append(["*", e["label"] + " *", f_acc(e), f_ce(e, "ce_cal"), f_ce(e, "bpb_cal"),
                                 f_ce(e, "ce_uni"), f_ce(e, "bpb_uni"), f"{e['temp_own']:.1f}", f"{e['seconds']:.1f}"])
            log("")
            log(fmt_table(
                ["#", "ckpt", "acc% [95% CI]", "CE_cal [CI]", "bpb_cal [CI]", "CE_uni [CI]", "bpb_uni [CI]", "σ_own", "s"],
                tbl_rows,
                ["r", "l", "r", "r", "r", "r", "r", "r", "r"]))
            log("  (* = 非可部署 ckpt，仅参考不排名；acc 主排名；CE_uni/bpb_uni 用统一 σ_uni；CE_cal = own-σ 参考)")

            # 5) 配对比较
            for pi, (la, lb) in enumerate(pairs):
                wa_a, wc_a = win_cache[(la, elabel, seq)]
                wa_b, wc_b = win_cache[(lb, elabel, seq)]
                darr = {
                    "d_acc": wa_b - wa_a,
                    "d_ce_cal": wc_b["cal"] - wc_a["cal"],
                    "d_ce_uni": wc_b["uni"] - wc_a["uni"],
                    "d_ce_t1": wc_b["t1"] - wc_a["t1"],
                }
                cb = bootstrap_means(darr, n_boot, a.seed)
                sd = {k: summarize(v, cb[k]) for k, v in darr.items()}
                c = {
                    "a": la, "b": lb, "pair_order": pi,
                    "a_path": str(dict(specs)[la]), "b_path": str(dict(specs)[lb]),
                    "eval": elabel, "eval_sha16": einfo["sha256_16"], "seq": seq,
                    "n_windows": n_win, "n_tokens": n_tok,
                    "temp_own_a": round(temp_own[la][0], 2), "temp_own_b": round(temp_own[lb][0], 2),
                    "temp_uni": round(temp_uni, 2), "delta": "b - a",
                    "d_acc": sd["d_acc"]["point"], "d_acc_ci": sd["d_acc"]["ci"],
                    "d_acc_boot_mean": sd["d_acc"]["boot_mean"],
                    "p_dacc_gt0": float((cb["d_acc"] > 0).mean()),
                    "d_ce_cal": sd["d_ce_cal"]["point"], "d_ce_cal_ci": sd["d_ce_cal"]["ci"],
                    "p_dce_cal_lt0": float((cb["d_ce_cal"] < 0).mean()),
                    "d_ce_uni": sd["d_ce_uni"]["point"], "d_ce_uni_ci": sd["d_ce_uni"]["ci"],
                    "p_dce_uni_lt0": float((cb["d_ce_uni"] < 0).mean()),
                    "d_bpb_uni": sd["d_ce_uni"]["point"] / LN2,
                    "d_bpb_uni_ci": [sd["d_ce_uni"]["ci"][0] / LN2, sd["d_ce_uni"]["ci"][1] / LN2],
                    "d_ce_t1": sd["d_ce_t1"]["point"], "d_ce_t1_ci": sd["d_ce_t1"]["ci"],
                    "n_boot": n_boot, "boot_seed": int(a.seed), "device": str(dev),
                    "ts": now_iso(),
                }
                comparisons[f"{la}|{lb}|{elabel}|{seq}"] = c
                log(f"[cmp] {lb} − {la}:  Δacc {c['d_acc'] * 100:+.3f} pt "
                    f"[{c['d_acc_ci'][0] * 100:+.3f}, {c['d_acc_ci'][1] * 100:+.3f}]  P(Δacc>0)={c['p_dacc_gt0']:.3f} | "
                    f"ΔCE_uni {c['d_ce_uni']:+.4f} [{c['d_ce_uni_ci'][0]:+.4f}, {c['d_ce_uni_ci'][1]:+.4f}] "
                    f"P(CE↓)={c['p_dce_uni_lt0']:.3f} | Δbpb_uni {c['d_bpb_uni']:+.4f} "
                    f"[{c['d_bpb_uni_ci'][0]:+.4f}, {c['d_bpb_uni_ci'][1]:+.4f}]")

    # ---- 持久化
    res["updated"] = now_iso()
    res["runs"].append(run_rec)
    res["runs"] = res["runs"][-100:]
    save_results(results_json, res)
    log("")
    log(f"[eval-v2] JSON -> {results_json}  (entries {len(entries)}, comparisons {len(comparisons)})")
    if not a.no_leaderboard:
        lb = write_leaderboard(res, out_dir)
        log(f"[eval-v2] leaderboard -> {lb}")
    else:
        log("[eval-v2] --no-leaderboard：跳过重写 leaderboard.md")
    (out_dir / "last_run.log").write_text("\n".join(_LOG_LINES) + "\n", encoding="utf-8")
    return 0


def f_acc_ci(e: dict) -> str:
    return f"[{e['acc_ci'][0] * 100:.3f}, {e['acc_ci'][1] * 100:.3f}]"


if __name__ == "__main__":
    sys.exit(main())
