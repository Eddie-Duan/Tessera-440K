# -*- coding: utf-8 -*-
"""量化差距诊断（只读推理，不改 RTL / 不改 deployed 权重）。

问题：44.06% 这个天花板是「44 万参数容量」限制，还是「int4 权重 + int8 激活」量化限制？

同一 v16 权重（trained_distill.npz）、同一 24-batch 全量 val（seed 1234）、
seq 64 与 seq 128，只改量化口径：

  deploy      int8 激活 + int4 权重 per-tensor（当前部署口径，hard=True）
  int4_fp32   float 激活（不取整，±127 饱和仍留，hard=False ≡ TesseraFP32）+ int4 权重
  fp32_full   权重/激活全不量化（权重取训练 float 值 p，激活不裁剪；同一 Pow2 结构）
  int8_act    int8 激活 + int8 权重 per-tensor（10 个矩阵 int4→int8）
  int8_fp32   float 激活 + int8 权重 per-tensor
  pg4_deploy  int8 激活 + int4 权重 per-group（每行输入维 32 列一组，近似复用 int4 标定）
  pg4_fp32    float 激活 + per-group int4 权重

说明：
* 训练是在「整数单位」里做的：权重是 int4/int8 网格上的整数，激活量纲是 int8。
  所以「权重不量化」= 用训练 float 参数 p 除以 per-tensor 量化步长（等价 p/scale，
  即 int4 网格附近的实数），而不是直接拿 p 当权重（p 的量纲不同，SH 会全错）。
* fp32_full 把 ±127 的 sat8 裁剪也去掉（真正连续激活），softmax 用 exp(-d/STEP) 实数版、
  silu 用精确 sigmoid（与 hard=False 同一条路径，见 train.py:15-19「fp32 对照口径」）。
* int8 / pg4 的 SH/per-channel 表重标定：int8 用 recalibrate()；pg4 权重是分数、
  calibrate 只吃整数，故复用 int4 的标定（近似，量级同阶）。

用法: python diag_quant.py [--ckpt trained_distill.npz]
"""
import argparse
import sys
import time
import types
from pathlib import Path

HERE = Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\tools\tessera")
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import train_distill as TD
import train as T
import ref_int as R

PG = 32          # per-group int4 的组大小（沿输入维）


def _load_params(path):
    sd = np.load(path)
    return {k: torch.tensor(sd[k]) for k in sd.files}


def make_net(params, dev, hard, wmode, calib=None):
    """wmode: int4 | int8 | pg4 | fp32full"""
    net = T.TessNet(hard=hard, seed=0)
    with torch.no_grad():
        net.emb.copy_(params["emb"])
        for name, _o, _r, _c in R.LAYOUT:
            if name == "emb":
                continue
            net.W(name).copy_(params[name])
    net = net.to(dev)
    if wmode == "int8":
        def int_tensor8(self, name):
            p = self.W(name)
            if R.is_gamma(name):
                return T.q_gamma(p)
            return T.q_ste(p, 127, -127)
        net.int_tensor = types.MethodType(int_tensor8, net)
    elif wmode == "pg4":
        def int_tensor_pg4(self, name):
            p = self.W(name)
            if R.is_gamma(name):
                return T.q_gamma(p)
            r, c = p.shape
            s_ref = (p.abs().max() / 7.0).clamp_min(1e-12)
            flat = p.reshape(r, c // PG, PG)
            s_g = flat.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
            q = torch.clamp(torch.round(flat / s_g), -8, 7)
            return (q * s_g).reshape(r, c) / s_ref
        net.int_tensor = types.MethodType(int_tensor_pg4, net)
    elif wmode == "fp32full":
        def int_tensor_f(self, name):
            p = self.W(name)
            if R.is_gamma(name):
                return p                                    # γ 不取整
            return p / (p.abs().max() / 7.0).clamp_min(1e-12) / 7.0 * 7.0 / (p.abs().max() / 7.0).clamp_min(1e-12) if False else p / (p.abs().max() / 7.0).clamp_min(1e-12)
        net.int_tensor = types.MethodType(int_tensor_f, net)

        def int_emb_f(self):
            return self.emb / (self.emb.abs().max() / 127.0).clamp_min(1e-12)
        net.int_emb = types.MethodType(int_emb_f, net)

    if calib is None:
        TD.recalibrate(net)
    else:
        net.set_calib(calib[0], calib[1])
    return net.eval()


def get_calib(net):
    return (dict(net.sh), {k: (net.mul[k].detach().cpu().numpy(),
                               net.shq[k].detach().cpu().numpy()) for k in net.mul})


def eval_mode(net, va, seq, vb, dev):
    with torch.no_grad():
        z = TD.student_z(net(vb[0][0].to(dev)))
        sc = max(float(z.detach().std(-1).mean()), 1.0)
    return T.val_eval(net, va, seq, vb, dev, sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "trained_distill.npz"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = TD.pick_device(a.device)
    print(f"[dev] {dev}", flush=True)
    tok = TD.load_tokens(TD.DATA)
    va = tok[-TD.N_VAL:]
    params = _load_params(a.ckpt)
    print(f"[ckpt] {Path(a.ckpt).name}", flush=True)

    # 先算 int4 标定（deploy 与 pg4/fp32full 复用）
    net4 = make_net(params, dev, hard=True, wmode="int4")
    cal4 = get_calib(net4)
    rows = []

    for seq in (64, 128):
        vb = list(TD.batches(va, seq, 32, 24, 1234))
        modes = [
            ("deploy_int4",  net4,                                   True),
            ("int4_fp32act", make_net(params, dev, False, "int4"),   False),
            ("fp32_full",    make_net(params, dev, False, "fp32full", cal4), False),
            ("int8_int8act", make_net(params, dev, True,  "int8"),   True),
            ("int8_fp32act", make_net(params, dev, False, "int8"),   False),
            ("pg4_int8act",  make_net(params, dev, True,  "pg4", cal4), True),
            ("pg4_fp32act",  make_net(params, dev, False, "pg4", cal4), False),
        ]
        if seq == 64:
            for name, net, hard in modes:
                net.rs.sat8 = (lambda x: x) if name == "fp32_full" else T._RS(hard).sat8
        for name, net, hard in modes:
            if name == "fp32_full":
                orig_qg = T.q_gamma
                T.q_gamma = lambda p: p                  # γ 也不取整
            t0 = time.time()
            vl, vacc = eval_mode(net, va, seq, vb, dev)
            if name == "fp32_full":
                T.q_gamma = orig_qg
            rows.append((seq, name, vl, vacc))
            print(f"[diag] seq{seq:3d} {name:12s} loss {vl:.4f} acc {vacc*100:.2f}% "
                  f"({time.time()-t0:.1f}s)", flush=True)
    print("[done]")

    # 简短结论
    print("\n| seq | 模式 | loss | acc |")
    print("|---|---|---|---|")
    for seq, name, vl, vacc in rows:
        print(f"| {seq} | {name} | {vl:.4f} | {vacc*100:.2f}% |")


if __name__ == "__main__":
    main()
