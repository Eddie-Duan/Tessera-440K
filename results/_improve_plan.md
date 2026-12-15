# 能力提升实验计划（12/15 晚，lead 维护）

目标：在 393,728 参数 / int4 权重 / 64 块 ROM 约束内提升学生能力（下一字节准确率 + 生成文本质量），
把**确证收益**部署上板（新权重 → mem/hex → RTL sim → bit → 板上 48/48），并把不确定项做成可判读实验。

## 基准（旧尺，24-batch = 24×32×seq）
- `tools/tessera/trained_distill.npz`（v16，生产）：seq64 **44.06%** / seq128 42.74%
- 参照：`trained_v2c.npz` 43.88/42.55、`trained_i8.npz` 45.32/44.05（int8 装不下）、`trained_float.npz` 43.88/43.20
- 旧评测噪声：seq64 24×32×64 = 49,152 token → 1σ ≈ 0.22 点 → 0.18 点差异不可判读

## 新尺（eval-v2）
- 全量评测 + bootstrap 95% CI；同时报 acc、CE(nats)、bpb(=CE/ln2，字节模型按字节；BPE 按 字节/ token 折算)
- 固定评测集（任何训练不得使用）：
  - `tools/tessera/data/eval_old_100k.bin` = `corpus_en.txt` 最后 100,000 字节（=旧 val，旧模型没见过）
  - `tools/tessera/data/eval_new_1m.bin` = 新语料中留出书目（≥1,000,000 字节，EOS 已插）
- 评测口径：`TessNet(hard=True)` 部署口径（hard=True 逐位等价 RTL），greedy/acc 按部署语义

## 语料 v2（data 任务）
- 新增 ~60–80 本 Gutenberg 纯英文散文（book id 从 gutendex 流行英文书单挑，避开已有 37 本）
- `tools/tessera/data/corpus_v2_train.txt` = `corpus_en.txt[:-100000]` + 新书目清洗文本（不含留出书目）
- `tools/tessera/data/eval_old_100k.bin`、`eval_new_1m.bin`、`corpus_v2_meta.json`
- 不覆盖 `corpus_en.txt`；清洗规则同 `build_corpus.py`（ASCII、EOS=0x02、空行切段、非 ASCII>1% 丢段）

## 训练筛选（train 任务，GPU 串行）
统一：teacher.npz(v1)、T=1.0、α=0.5、lr 3e-4、warmup 500、recal 250、phase float、seed 20261210；
筛选用 **8k 步、4096 token/步**（seq64×batch64 或 seq128×batch32）：
- S0 control：seq64 + corpus_en
- S1：seq128 + corpus_en
- S2：seq64 + corpus_v2_train
- S3：seq128 + corpus_v2_train
→ eval-v2 排名 → 最优 1–2 组跑满 30k（可 batch64；记录 tokens/step）→ 交付 `tools/tessera/exp/best_*.npz`

## 并行不确定实验
- **BPE V=512**（bpe 任务）：无需改 RTL（V 仍 512）；比较 bpb 与生成质量；teacher(v1 配方)+student 30k
- **FFN 320→448**（arch 任务）：Python probe 先估收益（0.5–1 点？）；确认后再动 RTL（+49,152 int4 参数，ROM 字节不变）

## 确定的收益（收尾）
- eval-v2 尺子 + 基线表；语料 v2；seq128/新语料训练；固件 UI 清理（去 `got byte` 逐字符回显、`[tick]` 降频、`[perf]` 改纯 ASCII、默认 prose prompt）；文档 + commit/push
- 若新权重按新尺显著优于 v16（Δacc 超 CI / bpb 更低）→ 导出/量化 → sim ALL PASS → bit → 板上 48/48 → 更新 golden 与文档

## 约束
- **绝不写 SD 卡**；JTAG only；板子当前 v18 + 固件在跑（COM11，115200-8N1）
- 不覆盖生产权重/mem/rtl（除非明确说是部署步骤）；实验产物放 `tools/tessera/exp/`、`results/exp/`
- Python：`.venv_gpu\Scripts\python.exe`（torch 2.11+cu130，RTX 5070 Laptop 8GB）
- GPU 串行：train 任务负责主训练队列；BPE 在 data 完成后可并发（注意显存/算力争用）
