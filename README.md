# Tessera-440K

Zynq-7020 上的一个 44 万参数 Transformer 推理加速器：**用真实硬件走一遍 prefill / decode / KV cache 的数据流**，
并把 P0 里那些账（FLOPs、访存、算术强度、PPA）变成自己测出来的数。

> 目标板：**ZYNQ MicroSYS V1.3（xc7z020clg400-2）** + 4.3" 800×480 RGB LCD（ATK-4384，AWM 排线）
> 结论先行：**不需要 PS。** LCD 只是输出设备，不是主机；整套设计做成了纯 PL 独立运行
> （片上调度器 + UART 输入 + LCD 显示），上电即跑，不依赖 ARM 和 Vitis。

---

## 0. 当前状态（2026-12-26，**v35 = v34 权重 + EMA 0.997 影子权重（L4F104，部署）**：4 层 / FFN=104、390,144 参数；精度 old **2.58117**（−0.0087 vs v34）、new **2.45150**（−0.0144）bpb、acc 20.46/23.73%（v34 2.58984/2.46594、20.55/23.53% → new acc **+0.20 pp**，配对 CI 显著）；拍数/时序/资源同 v34（prefill(12) **158,568 拍**、decode **58,506 拍/词**、WNS **+1.002**@54.545 MHz、LUT 26,084）；仿真 10/10 ALL PASS；**v35 上板已验**（12/26 20:00–20:02：5/5 贪心 48/48、T1/T2 与 tb 一致、E1/E2 与 v34 一致））

| 项 | 状态 |
|---|---|
| **v35（12/26 19:27–19:54，v34 权重 + EMA 0.997 影子权重，部署）** | **只换权重、无 RTL/语义/形状改动**：`trained_bpe_i8_v35ema_997.npz` → `trained.npz`/`trained_distill.npz`（sha256 `22D9BE45…`）；`run_all.py` 默认（TESS_Q15=1、TESS_CALIB_LONG=1）裸跑 exit 0、15.01 s、11/11 PASS（`deploy_v35_run_all.log`）；`golden_v35_board.json` + tb golden 重填（`_fill_v35_tb_golden.py`）；**精度**：old **2.58117** [2.5623,2.5991] / acc 20.459% [20.03,20.91]、new **2.45150** [2.4459,2.4572] / acc 23.728% [23.58,23.87]；配对 vs v34：Δold **−0.00866** [−0.01041,−0.00694]、Δnew **−0.01444** [−0.01504,−0.01386]、new acc **+0.202 pp** [+0.126,+0.279]（均显著）；sim **10/10 ALL PASS**（`v35_sim.log`）；构建（隔离工程 `tessera_ps_v35`）post-synth WNS **+3.307**、impl **+1.002 / +0.060**（TNS/THS 0，0 违例）、LUT **26,084**（49.03%）、FF 10,165（9.55%）、BRAM 116.5（83.21%）、DSP 74（33.64%）；bit `results/bit_v35/tessera_ps_v35.bit`（SHA256 `AB3E00F3…EB249`，4,045,674 B）；`docs/90` §36 |
| **v35 上板（已验，12/26 20:00–20:02）** | **5/5 贪心 48/48**（FirstNL/ROMEO/zzzzzzzz/ItWas/tessera，无 RETRY；`hw_v35_all.log`/`hw_v35_verify.log`）；sample T1 确定 first8 `[150,94,149,66,135,80,137,121]`、T2 `[157,69,389,78,129,90,143,111]`；T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511；E1/E2 20 次全确定（`hw_measure_v35.csv`）：TTFT **1.037 / 1.037 / 1.14 / 1.246 / 1.577 / 1.985 / 2.907 / 2.673 / 5.122 / 8.095 ms**（NP 1/1/2/3/6/8/12/11/21/32）、TPOT **1.094–1.169 ms/tok**、e2e NP1 **52.474 ms（914.7 tok/s）** / ItWas **55.596 ms（863.3）** / NP32 **63.059 ms（761.1）**，与 v34 逐项一致；`hw_measure.csv` +21 → **254 行**；注：tcl 的 CYCLES 读数（`0x14` lo16/`0x18` hi16 分两次读）有拆读伪影（同 prompt 两次不同），以固件 `[5] done cycles` 为准（2,862,145–3,439,487，与 v34 逐项一致） |
| **v34（12/22 15:00–19:40，q15 重量化 + 128-token 自然窗标定，生产）** | **精度改动**：① `gemm_row` 重量化出口 16-bit MUL（`mulrom/mul_b` 7→16 bit，`f_rshmul` 32×16→48-bit 积，`sat8(f_rshmul(acc[j], MUL, 7+SH))`，SH 绝对值 +8 → `15+shq`）；② `quantize.row_tables` 在 `TESS_Q15=1` 时 MUL 取 15-bit（[1,65535]）、SH=shq+8（Q7 旧路径 `TESS_Q15=0` 保留）；`export_mem`/`make_hexmem` 按表宽写（mul 4 hex/16-bit 或 2 hex/8-bit）；③ 长标定：`quantize.CALIB_LONG=1` 用自然文本 128-token 窗（`tools/tessera/bpe/calib_long_128.npy`），`quantize/export_mem/gen_vectors/run_all` 的标定 prompt 文案随 `CALIB_TEXT`；④ `run_all.py` 默认开 `TESS_Q15=1`、`TESS_CALIB_LONG=1`；`trained.npz`/`trained_distill.npz` = `trained_bpe_i8_q15clong.npz`（sha256 `15F83DDF…`）；⑤ RTL 无新宏（16-bit 表对 8-bit 表向后兼容）。训练 30k（clong 对照 best 3.8083/21.89% 显著更差；q15clong best 3.7493/24.00%）；**评测 CI**：old **2.58984** [2.5717,2.6075] / acc **20.546%** [20.09,21.01]、new **2.46594** [2.4604,2.4716] / acc **23.526%** [23.38,23.68]（v33 2.64957/2.52177 → **−0.0597 / −0.0558 bpb，+2.47 / +2.12 pt**，CI 不重叠）；固定温度审计（τ 全网格 v34 更好，Δ −0.044~−0.064）→ 增益非 σ 协议效应；sim **10/10 ALL PASS**（`results/exp/v34_sim.log`：tb_axil 117/117、tb_model 8 步 568,103 拍、tb_sample PASS、golden 换 v34）；构建 post-synth WNS **+3.307**、impl **+0.831 / +0.053**（0 违例）、LUT **26,047**（48.96%）、FF 10,164（9.55%）、BRAM 116.5（83.21%）、DSP 74（33.64%）；bit `results/bit_v34/tessera_ps_v34.bit`（SHA256 `73D31193…3035`，4,045,674 B）；`docs/90` §34 |
| **v34 上板（12/26 19:10–19:14）** | ✅ **5/5 贪心 48/48（无 RETRY）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；E1/E2（COM11，20 次全确定）：TTFT **1.037–8.095 ms**、TPOT **1.094–1.169 ms/tok**、e2e ItWas **55.596 ms / 863.3 tok/s**、NP32 **63.059 ms / 761.1 tok/s**；板级 `[5] cycles` ItWas(NP=12) **3,032,423**（tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 3,360,793 / zzz 3,178,819）；`hw_measure.csv` 共 **233** 行（v34 +21）；详 `docs/20` §23 / `docs/30` §24 / `docs/90` §34.7 |
| **v33（12/21 21:26–21:58，P3 提频：请求 55 → 实际 54.545456 MHz，生产）** | **只改时钟约束（RTL 逻辑/权重/语义/golden 全不变）**：① `scripts/bd.tcl` 的 `PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→55（PS7 PLL 反算 **54.545456 MHz**，`PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ = 54.545456`）；② `rtl/tess_axil.sv`/`rtl/tess_axil.v` 的 `X_INTERFACE_PARAMETER` `FREQ_HZ` 50000000→**54545456**（否则 BD 校验报 `[BD 41-238] FREQ_HZ does not match`）；③ `_mk_v33_scripts.py` 从新 XSA 解出 `ps7_init_v33.tcl`（旧 ps7_init 会把 FCLK 配回 50 MHz；新表里 0xF8000170 = `0x00102100`）并生成全套 v33 脚本；**拍数同 v32**（prefill(12) 158,568、decode 58,506 拍/词）；构建 24 min，post-synth WNS **+4.220**、impl **+1.256 / +0.067**（TNS/THS 0、0 违例）、LUT **24,739**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）；bit `results/bit_v33/tessera_ps_v33.bit`（SHA256 `AA7B08601471B6A43BA6D17323565ABA5451E9E586EC615C632D0D4A812DDAEF`，4,045,674 B）；sim 10/10 ALL PASS（`results/exp/v33_sim.log`）；`docs/90` §32 |
| **v33 上板（12/21 21:57–21:59）** | ✅ **5/5 贪心 48/48（FirstNL 48/48，无 RETRY、无缺 token）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；E1/E2（COM11，20 次全确定）：TTFT **1.037 / 1.140 / 1.246 / 1.577 / 1.985 / 2.907 / 2.673 / 5.122 / 8.095 ms**（NP 1/2/3/6/8/12/11/21/32）、TPOT **1.094–1.169 ms/tok**、e2e(ItWas,48) **55.596 ms / 863.3 tok/s**、e2e(NP1) 52.474 ms / 914.7 tok/s、e2e(NP32) 63.059 ms / 761.1 tok/s；较 v32 墙钟 **×0.9166**（TTFT 1.131–8.831→1.037–8.095；TPOT 1.193–1.275→1.094–1.169；e2e(ItWas) 60.650→55.596 ms，−8.3%；e2e(NP32) 68.791→63.059 ms，−8.3%）；`hw_measure.csv` +21 行（212 行）；注：固件 `[5] … (ms @50MHz)` 那行是旧 50 MHz 显示（仅显示；TTFT/TPOT/e2e 为 XTime 墙钟） |
| **v32（12/21 20:24–21:20，P1 softmax 流水 + P2 FIFO 反压，生产）** | **RTL 改动（权重/语义/golden 不变）**：① `rtl/softmax_row.sv` 重写（`prenorm` 模式：跳过 M 趟；E 流式 16·rows+2 拍、32 行并行 DIV 32 拍、P 流式 16·rows+2 拍 → 单次 32·rows+37 拍；rows=12 时 1,032→420 拍；sched 传 `prenorm=1'b1`，旧通用路径保留给 tb phase1）；② P2 `sched` 新端口 `tok_ready`（`S_FIN` 在 `!tok_ready` 时停等，不再丢 token）、`tess_axil` 接 `~fifo_full` + 新寄存器 `0x20 TOKCNT / 0x24 TOKDROP / 0x28 FIFOCNT`；`tess_top`/tb 接 `1'b1`；prefill(12) 178,152→**158,568 拍**（−11.0%）、decode 59,082→**58,506 拍/词**（−0.97%）；tb_axil 114→**117/117**（CYCLES=143,299）、tb_model 8 步 591,724→**568,103**；构建 post-synth WNS +5.862、impl **+2.643 / +0.064**、LUT **24,737**、FF **10,019**、BRAM **116.5**、DSP **74**；bit `results/bit_v32/tessera_ps_v32.bit`（SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`，4045674 B）；`docs/90` §31 |
| **v32 上板（12/21 21:15–21:17）** | ✅ **5/5 贪心 48/48（FirstNL 48/48，无缺 token）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 2,922,635 / ItWas 3,032,423 / zzz 3,331,666（v31 ItWas 3,079,079）；TTFT **1.131–8.831 ms**、TPOT **1.193–1.275 ms/tok**、e2e(ItWas,48) **60.650 ms / 791.4 tok/s**、e2e(NP1) 57.245 ms / 838.5 tok/s、e2e(NP32) 68.791 ms / 697.7 tok/s；`hw_measure.csv` +21 行（191 行） |
| **v31（12/19 10:21–10:37，L4F104 + attn/SwiGLU 流水，生产）** | **RTL 流水改动（只改 `rtl/sched.sv`；权重/语义/golden 不变）**：PT 行重写 50→18 拍/行、score 5→2 拍/key、AV 5→2 拍/key、SwiGLU 21→13 拍/字；状态号复用（K0=34/K3=37/K4=27/PT0=39/V0=49/U4=24，无新增/改名）；prefill(12) 210,664→**178,152 拍**（−15.43%）、decode 63,685→**59,082 拍/词**（−7.23%）；bit-exact（sim 10/10 ALL PASS、compare_e2e 8 步 × 512 逐值相等；tb_model 656,460→591,724）；构建 post-synth WNS +6.409、impl **+2.944 / +0.045**、LUT **21163**、FF 7003、BRAM **116.5**、DSP **74**；bit `results/bit_v31/tessera_ps_v31.bit`（SHA256 `CE88C1324E3352BDAA02740CBAB8A29D157680D2AF4FC6D663E82E3E20DA87E8`，4045674 B）；`docs/90` §30 |
| **v31 上板（12/19 17:02–17:08）** | ✅ 5/5 贪心 48/48、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` ItWas(NP=12) **3,079,079**（v30 3,515,975；tessera 2,944,841 / FirstNL 2,958,923 / ROMEO 2,958,923 / zzz 2,997,071）；TTFT **1.143–9.914 ms**、TPOT **1.205–1.287 ms/tok**、e2e(ItWas,48) **61.583 ms / 779.4 tok/s**；`hw_measure.csv` +21 行（170 行）；与 v30 对比：TTFT 1.175–12.924→1.143–9.914 ms；TPOT 1.333–1.539→1.205–1.287 ms；e2e(ItWas,48) 70.321→61.583 ms（682.5→779.4 tok/s） |
| **v30（12/18 22:16–23:48，L4F104 深窄形，生产）** | **形状改动**：L=4、FFN=104（参数量 390,144 B = weights 389,120 + γ 1,024；emb 65,536 + 4×80,896）；`w.mem` 尾补 4,096 B 零（ROM 仍 6×16,384×32 = 393,216 B）；表 3,136 行；`gram` 128×64（8 行 γ）；KV 4 层（KVK 1,024..3,071、KVV 3,072..5,119、amem 8,000 字）；`tess_pkg` L4F104 默认 + `TESS_L2F320` 回归宏；`sched` 层循环（layer 2-bit / KV 按层 / γ 8 行 / gaddr 7-bit / trow 4 层）；`gemm_row` `TROWS=512+NLAYER*(448+2*FFN)`；工具链 `TESS_LAYERS/TESS_FFN` + `configure_shape`（LAYOUT 37 张量、SH 36 键）。训练 30k（best 3.8041/22.41%）；**评测 CI**：old bpb **2.64957** [2.6307,2.6676] / acc **18.078%**、new **2.52177** [2.5162,2.5273] / acc **21.403%**（v27 2.67926/17.101%、2.56951/20.143% → **−0.0297 / −0.0477 bpb，+0.98 / +1.26 pt**，CI 均不重叠）；仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **656,455**；prefill(12) **210,664**、decode ~63,685 拍/词；tb_axil 114/114）；构建 post-synth WNS +6.339、impl **+2.464 / +0.024**、LUT **21,038**、FF 7,006、BRAM **116.5/140**、DSP **74**；bit `results/bit_v30/tessera_ps_v30.bit`（SHA256 `ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`，4,045,674 B）；**上板通过**（5/5 贪心 48/48、T1 两次一致、T1/T2=tb RUN1/RUN3；`results/hw_v30_all.log`、`results/exp/hw_v30_verify.log`）；E1/E2 TTFT **1.175/1.175/1.359/1.549/2.158/2.787/4.213/3.847/7.805/12.924 ms**、TPOT **1.333–1.539 ms**、e2e(ItWas,48) **70.32 ms（682.5 tok/s）** |
| **v30 上板（12/18 23:46–23:48）** | ✅ 5/5 贪心 48/48、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` ItWas(NP=12) **3,515,975**（v29 3,064,531，+14.7%）；`hw_measure.csv` +21 行（149 行） |
| **v28（历史，12/17 12:14–13:02，64-bit 权重口）** | 权重 ROM 改 **6×16,384×32 同址读 + 2 位组 mux 拼 64-bit 字**（96 RAMB36，与 v27 相同；`probe4` 实测）；`waddr[15:0]/wdata[63:0]` 贯通 `tess_axil`/`tess_top`/`sched`/`gemm_row`；`make_hexmem` 出 `w0..w5.mem`；`gemm_row` 1 字/拍载入（E=klen/8 拍/行，公式 `4E+(nq−1)·max(4E,nt·(E+4))+nt·(E+4)`，nt=1 特例 `4E·nq+E+4`）；LM Head 1 拍/切片（18 拍/行）；emb 16 字/token。仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **643,427**，v27 1,002,549 → **−35.8%**）；构建 post-synth WNS **+6.117**、impl **+3.039 / +0.048**（TNS/THS 0、0 违例）；LUT **16630**、FF 6210、BRAM **116.5/140**、DSP **66**。 |
| **v29（历史，12/18 19:27–20:12，8 行并行 GEMM）** | `gemm_row.sv` quad 4 行 → oct **8 行/次**（`wb0..wb7`、`acc[0:7]`、`prd[0:7][0:7]`、`mul_b/shn_b[0:15]`、`rb_idx={n[3],t[5:0]-2}`、S_WR 整字 8 字节、双缓冲 16 行）；tb 拍数公式 `nq=ceil(nr/8)`（`nt==1: 8E·nq+(E+4)`；一般 `8E+(nq−1)·max(8E,nt·(E+4))+nt·(E+4)`）；仿真 **10/10 ALL PASS**（tb_gemm_row 144/144 772、tb_gemm_simple 16/16 28、tb_model 8 步总拍 **523,789**，v28 643,427 → −18.6%）；build impl **WNS +2.852 / WHS +0.080**（0 违例）、LUT **20,931**、FF 6,983、BRAM **116.5/140**、DSP **74**；bit `results/bit_v29/tessera_ps_v29.bit`（SHA256 `C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`，4,045,674 B） |
| **v29 上板（历史，12/18 20:08–20:10）** | ✅ 5/5 贪心 48/48、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` ItWas(NP=12) **3,064,531**（v28 3,137,427，−72,896 = 仿真 Δprefill）；`results/hw_v29_all.log`、`results/exp/hw_v29_verify.log`。E1/E2（COM11，20 次全确定）：TTFT **1.12/1.12/1.239/1.361/1.748/2.181/3.228/2.961/5.776/9.254 ms**（NP 1/2/3/4/6/8/12/11/21/32；v28 为 …2.392/3.143/4.686/4.295/8.351/13.194 → NP≥6 −27~−31%，NP≤4 不变）；TPOT **1.198–1.301 ms 不变**；e2e(ItWas,48 tok) 62.75→**61.29 ms**（783 tok/s）、e2e(NP32) 74.38→**70.44 ms**（681 tok/s）；`results/hw_measure_v29.{csv,log}` 并入 `hw_measure.csv`（+21 行） |
| **板上逐 token 对拍（v28 起）** | ✅ **已上板通过（12/17 22:08–22:10）**：5/5 贪心 48 token 全对 (`ItWas`/`zzzzzzzz`/`First:\n\n`/`ROMEO:`/`tessera!` 均 **48/48**)、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3；`results/hw_v28_all.log`、`results/exp/_v28_board*.json`。bit `results/bit_v28/tessera_ps_v28.bit`（SHA256 `EF75A5F36D36B794E5CB7BE3B04CBC5556D3DDC237C05F81211BC617C536A3FA`，4,045,674 B）。流程：`_program_v28.tcl` → `_v28_board_all.tcl` → `_v28_verify_board.py`（重烧）→ `run_e1e2_v28.ps1 -Port COM11` |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = golden **48/48**（v28 与 v27 权重/语义相同、golden 未变；仿真 tb_model/tb_sample 已验） |
| `zzzzzzzz` / `First:\n\n` / `ROMEO:` / `tessera!` | 贪心 48 token = golden 48/48（仿真 + 上板均 48/48） |
| **采样** | T=1 两次逐位一致；T1/T2 前 8 = `[65,15,0,39,93,83,222,121]` / `[109,62,174,104,207,73,167,105]`（与 v27 相同；仿真 tb_sample + 上板均验） |
| **上板 E1/E2（COM11 安静固件 `TESS_TOK_LOG=0`，12/17 22:08–22:10，20 次全部确定）** | TTFT **1.12 / 1.24 / 1.36 / 2.39 / 3.14 / 4.69 / 4.29 / 8.35 / 13.19 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198–1.301 ms**（NP1 1.198 → NP32 1.301）；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；`results/hw_measure_v28.{csv,log}`，并入 `results/hw_measure.csv`（+21 行，含 E0 基线行） |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb，v34 重跑 `results/exp/v34_sim.log`：tb_axil **117/117**（CYCLES=143,299）、tb_gemm_row 840/840 **cycles=1715**、tb_gemm_simple 16/16 **cycles=28**、tb_kv **4096/4096**、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=568,103**（v34 同 v33）、tb_norm 84/84 cycles=387、tb_sample PASS（golden v34：`GOLD_G` 69,179,107,79,120,118,1,121；T1 first8 [75,98,248,121,73,109,71,94]、T2 [144,76,215,94,169,72,176,85]）、tb_softmax PASS、tb_uart 5/5；golden `golden_v34_board.json`（`_mk_v34_scripts.py --golden-only` 重算）；L2F320 回归 `-d TESS_L2F320` 另跑；L3F176 实验分支 `TESS_L3F176` 保留） |
| 时序/资源（v34，54.545 MHz） | 实现后 **WNS +0.831 ns / WHS +0.053 ns**（TNS/THS 0，0 违例；post-synth +3.307；v33 为 +1.256/+0.067）；Slice LUT **26047**（48.96%，v33 24739 → +1,308）、FF **10164**（9.55%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）（q15 16-bit 重量化乘法 + 表加宽所致） |
| **v35 改了什么** | 无 RTL/语义/形状改动：① 权重换 EMA 0.997 影子（`trained_bpe_i8_v35ema_997.npz` → `trained.npz`/`trained_distill.npz`）；② `mem/`（w.mem/emb/gamma 数值、mul 16-bit 表值）、`rtl/params.svh`、`results/vectors/` 重导；③ tb golden 换 v35（`_fill_v35_tb_golden.py`：`GOLD_G0..7=69,179,107,121,73,100,232,149`、`GOLD_FIRST0/1=39,117`、`GOLD_ROMEO0/1=2,39`）；④ `scripts/bd_v35.tcl`/`bd_v35_impl.tcl`（隔离工程 `tessera_ps_v35`）、`_mk_v35_scripts.py` 生成 `ps7_init_v35.tcl` 与全套上板脚本 |
| **v34 改了什么** | ① `rtl/gemm_row.sv`：表口 7→16 bit（`mulrom/mul_b`），重量化 `f_sat8(f_rshmul(acc[j], mul_b[..], 7+shn_b[..]))`；`rtl/tess_pkg.svh` 加 `f_rshmul`（32×16→48 bit 截断）；② `rtl/params.svh` + `mem/` 重导出（表 3,136 行 mul 16-bit；SH 绝对值 +8）；③ `tools/tessera/quantize.py`（`TESS_Q15` 15-bit `row_tables`、`TESS_CALIB_LONG`/`CALIB_LONG`/`CALIB_TEXT`）、`export_mem.py`、`make_hexmem.py`、`gen_vectors.py`、`run_all.py`（默认 `TESS_Q15=1`、`TESS_CALIB_LONG=1`；直接跑即复现 v34）；④ `tools/tessera/train.py`/`train_distill.py` 加 EMA/SWA/WD/dropout 候选（B 组 12/22 夜实验，默认路径不变）；⑤ tb golden 换 v34（`_fill_v34_tb_golden.py`、`_fill_v34_tb_axil.py`）；`_mk_v34_scripts.py` 生成全套 v34 脚本 |
| **v33 改了什么** | ① `scripts/bd.tcl`：`PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→**55**（实际 **54.545456 MHz**）；② `rtl/tess_axil.sv`/`rtl/tess_axil.v`：`FREQ_HZ` 50000000→**54545456**（两个文件的 `X_INTERFACE_PARAMETER`）；③ `_mk_v33_scripts.py`（新脚本）：从新 XSA 解 `ps7_init_v33.tcl`、生成 `_program_v33.tcl`/`_v33_board_all.tcl`/`_v33_verify_board.py`/`run_e1e2_v33.ps1`/`run_v33_board.ps1`/`_merge_hw_measure_v33.py`（时钟系数 54545.45）；④ **无 RTL 逻辑改动、无权重/语义/golden 变化**（sim 全量、上板 5/5 48/48 验证） |
| **v32 改了什么** | ① P1 `rtl/softmax_row.sv` 重写：跨行流式（E 遍读 rows·stride 字、写回 e；DIV 32 条 lane 并行 31 步长除、32 拍；P 遍读 e 写 p）+ `prenorm` 输入（PT 已把有效 lane 平移到最大 100 → 跳过 M 遍、mx 恒 100，数学等价）；`sched` 的 softmax 实例 `.prenorm(1'b1)`；旧逐行三遍路径在 `prenorm=0` 下保留（tb_softmax phase1 逐位对照）；② P2 `sched` 新端口 `tok_ready`：`S_FIN` 仅 `tok_ready` 时发 token 并前进，否则保持（`token_valid` 不发）；`tess_axil` 接 `~fifo_full`；新计数器 `tok_cnt`/`tok_drop_cnt` + 读口 `0x20 TOKCNT / 0x24 TOKDROP / 0x28 FIFOCNT`；`tess_top`、tb_model/tb_sample/tb_cycles 接 `1'b1`；tb_axil 新增 3 项计数检查；③ 权重/语义/golden 不变（`mem/`、`rtl/params.svh` 不动） |
| **v31 改了什么** | ① `rtl/sched.sv`：PT 行重写（`S_A_PT` 置 fill/first-addr → `S_A_PT0` 17 拍循环，50→18 拍/行）、score 流水（`k_rd` 字计数 + `K3`/`K4` 偶/奇词到达 + `K0` 末 key 写回，5→2 拍/key）、AV 流水（`tag_d1/d2` 对齐 ardata、`V0` 每拍地址 + 每 8 key 插 P 读、`avp_a/avp_b` 累加，5→2 拍/key）、SwiGLU 流水（`U4` 8 拍循环 1 字节/拍，21→13 拍/字）；状态号复用（K0/K3/K4/PT0/V0/U4）；② 无权重/语义/golden 变化（`mem/`、`rtl/params.svh` 不动）；③ 实验 L3F176：`ref_int.ALLOWED_SHAPES` 加 `(3,176)`、`tess_pkg` 加 `TESS_L3F176` 分支（非默认）；`_fill_v31_tb_golden.py`、`_mk_v31_scripts.py` 生成 v31 脚本 |
| **v30 改了什么** | ① 形状：L=4、FFN=104（表 3,136 行、gram 128 行、KV 4 层、amem 8,000 字）；② `ref_int.py`：`TESS_LAYERS/TESS_FFN` + `configure_shape`（LAYOUT 37 张量、SH 36 键；只允许 (2,320)/(4,104)）；③ `quantize/export_mem/make_hexmem/run_all/train/train_distill/exp_bpe_i8` 按形状动态化；`w.mem` 389,120 + 4,096 零填充；④ `sched.sv`：layer 2-bit、KV/γ/trow/amem 按层派生、`Q_R2` 循环、末层 γ；`tess_pkg` L4F104 默认 + `TESS_L2F320` 回归宏；`gemm_row` TROWS 公式；`tess_top` gram[0:127]/AW；⑤ tb golden 换 L4F104（`_fill_v30_tb_golden.py`）；`_mk_v30_scripts.py` 生成全套 v30 脚本 |
| **v28 改了什么** | ① ROM 6×16,384×32 数组 + 同址读 + 2 位组 mux → 64-bit 权重口（`mem/hex/w0..w5.mem`）；② `gemm_row` 64-bit：1 字/拍载入（E 拍/行）、`wbase/waddr` 16-bit、新载入公式；③ LM Head 1 拍/切片（16×S_M4 + S_M4B + S_M3；首行 S_M2 共 19 拍/行）；④ emb 16 字/token（`S_E1/S_E2/S_E3`，2 拍/字）；⑤ `sched` 基址 = `A_*/8`、`wb_*`/`c_waddr`/`gemm_waddr` 16-bit、`wb_gate_ch = wb + gch*2048`；⑥ `make_hexmem.py`/`run_all.py` 自检/`export_mem.py`/`ref_int.py`（N_ARRAYS=6, ARRAY_DEPTH=16,384）、`scripts/bd.tcl`、6 个 tb 的权重模型；`probe4` 证实 6×16,384×32 = 96 RAMB36（同 v27）。 |
| **v27 历史（12/17 00:45，精确 RMSNorm + 重训 BPE-int8，bpb −0.137/−0.167）** | 已被 v28 取代（权重/语义不变）；bit `results/bit_v27/tessera_ps_v27.bit`（SHA256 `BBB5FF7C…27EFC9`）；`docs/90` §21–§22 |
| **精度第三轮：QAT 与 int4 容量探针（12/17 22:20–23:20）** | STE 三处重写（`train.py`）→ QAT 10k 负（old 2.68625/new 2.58422；v27 2.67926/2.56951）；int4-per-row+QAT 6k 负（2.73691/2.63497）→ L3F320-int4 净收益 ≤0 判负；容量账：L3F176-int8 唯一可行（≤−0.02 bpb，未实施）；生产维持 **v27 权重 + v28 结构**；`docs/90` §25–§26 |
| **定点税归因：标定/结构消融与种子复现（12/18 08:00–14:05）** | 后验重标定崩（4.84/7.30%）；饱和归因（norm 输出 37%、down_L0 79%、attn d31 87–91%）；15k 消融：norm_exact 已用（−0.107/−0.130）、calib_long 单种子 −0.047/−0.078 但**种子复现不稳健**（3 种子均值 −0.022/−0.037，t 不显著；种子噪声 ±0.02–0.05 bpb）、calib_nat/闭合/v29-30k/sat_ste/attn 均负或落在噪声内、深窄形单种子（L4F104 −0.014/−0.030 等）；**12/18 晚追加实验：n=6 种子复现判 calib_long 关闭（均值 −0.0066/−0.0147，t −0.33/−0.60，预注册未过）；形状多种子确证 L4F104 −0.024/−0.036（t −4.77/−11.41）、L3F176 −0.018/−0.027（t −4.72/−15.69）→ 深窄形稳健正收益（fp32 代理），L4F104 为 P1 候选**；定点税方向无稳健正收益，维持 v27 权重 + **v29** bit（§28）；**12/18 22:16 后 P1 落地：v30 = L4F104 深窄形（§29），生产切 v30**；`docs/90` §27 |
| **v26/v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §12–§18；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |
| **已知限制（仍在）** | ① 吞吐（v32 起；v33–v35 相同）：decode **58,506 拍/token** = 权重流下限（64-bit 口 49,216 拍）的 **84%**（GEMM 41.0k + LM 8.8k + attn 5.4k + norm 1.2k + 其余 ~2.0k）；prefill(12) **158,568 拍**（per-token 13,214；GEMM 50.4% + attn 22.0% + norm 7.9% + LM 5.5% + SwiGLU 5.1% + 其余）；再提速需更宽权重口/提频/多 bank 或 prefill 行并行；② 规模 390,144 参数（v30–v32；int8 ROM 容量 393,216 B = 6×16,384×32 已满，`w.mem` 留 4,096 B 零）；③ 精度：BPE-int8 只到"局部通顺的碎片"（v30–v32 2.52；v33 2.65/2.52；v34 2.59/2.47 bpb）；容量/温度/结构已排查（`docs/90` §20–§21）；**L3F176 未部署**（12/19 实验 old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40% → 不优于 v30，关闭）；生产 = **v35**（EMA 0.997 影子权重 + q15 + 长标定 + v31 流水 + P1/P2 + P3） |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb；默认 L4F104 + v35 权重 + v34 RTL）
2. 出 bit：`vivado -mode batch -source scripts\bd_v35.tcl -log results\bd_v35_synth.log -tclargs synth`（11m41s，post-synth WNS +3.307） → `vivado -mode batch -source scripts\bd_v35_impl.tcl -log results\bd_v35_impl.log`（13m29s，impl +1.002/+0.060，出 bit + xsa）→ `prj/tessera_ps_v35/tessera_ps_v35.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps_v35/tessera_ps_v35.xsa`（另拷 `results/bit_v35/`）
3. 上板（BOOT MODE=JTAG）：`pwsh -File results\exp\run_v35_board.ps1`（或逐步：`xsdb.bat results\_program_v35.tcl` → `xsdb.bat results\_v35_board_all.tcl` → `python results\_v35_verify_board.py` → 重跑 `_program_v35.tcl` → `pwsh -File results\exp\run_e1e2_v35.ps1 -Port COM11` → `python results\exp\_merge_hw_measure_v35.py`）；`_program_v35.tcl` 会 source `results\exp\ps7_init_v35.tcl`
4. 调试与账：`docs/90_experiment_report.md`（v35 见 §36、v35ema/夜实验见 §35、v34 见 §34、v33 见 §32、v32 见 §31、v31 见 §30、v30 见 §29、v29 见 §28、v28 见 §23、v27 见 §21–§22）、`docs/20_verify.md` §24、`docs/30_build.md` §25、`docs/66` §22、`docs/70` §26
5. 回退：v35→v34：RTL 相同，只权重/表/golden 换了 → `git checkout 57d03ba -- mem rtl/params.svh tb/tb_sample.sv tb/tb_axil.sv tools/tessera/trained.npz tools/tessera/trained_distill.npz results/vectors` + `python -X utf8 tools\tessera\make_hexmem.py`（或直接烧 `results/bit_v34/tessera_ps_v34.bit` 配 v34 的 mem/golden）；v34→v33 权重/表/RTL 都变了：`git checkout 6b4059b -- rtl mem tb tools results/vectors scripts` + `make_hexmem.py`（或烧 `results/bit_v33/tessera_ps_v33.bit`）；v33→v32 只换 bit（同时 `_program_v32.tcl` 用旧 ps7_init 50 MHz）；v32→v31、v31→v30 只换 bit（同权重/golden，`results/bit_v3x/`）。

## 1. 模型

| 项 | 值 |
|---|---|
| 词表 / 上下文 | **512 BPE**（base 90 + 422 merges，id0=EOS）/ 128 |
| d_model / 层数 | 128 / **4**（v30 起；v27–v29 为 2，历史） |
| 注意力 | 8 头 × 16 维；KV 头 2（GQA，h→h//4）；RoPE（Q15 查表） |
| FFN | **104**，SwiGLU（v30 起；v27–v29 为 320） |
| 归一化 | 精确整数 RMSNorm（v27 起：`T=⌊2^17·√128/√ss⌋` 256 项 LUT，`y=sat8((x·γ·T+2^16)>>17)`；v2–v26 为 Pow2 近似，历史） |
| 精度 | 权重 **int8**（per-channel 重量化：Q7 mul + shift、qmax=127；emb 也 int8）、激活 int8（块浮点 BFP）、累加 int32 |
| 参数 | **390,144 B**（emb 65,536 int8 + 4×80,896 int8 + 1,024 γ；v27–v29 为 393,728 B） |
| 采样 | 默认 argmax（`CTRL[2]=0`，确定性便于位精确对拍）；`CTRL[2]=1` 时 LFSR 平方取比按温度采样（`CTRL[3]` 选 T=2，否则 T=1）；温度 shift 标定 11/12（v18 起沿用），见 `docs/65` §6、`docs/90` §13 |

## 2. 硬件结构

```
        ┌──────────── sched（微码状态机，prefill/decode 共用同一条通路）────────────┐
        │  X(128×16字) Q(128×16) KVK/KVV(各4×512=2048字) P(128×16) H/G(各128×40)   │
        │  ┌──────────┐ ┌──────────┐ ┌────────────┐ ┌──────┐ ┌──────────┐          │
        │  │ gemm_row │ │ norm_rms │ │ softmax_row│ │ rope │ │ silu/残差│          │
        │  │ 8 路 int8│ │ 平方和+  │ │ max/exp LUT│ │ Q15  │ │ 小 FSM   │          │
        │  │ 行缓冲   │ │ bitlen   │ │ 2^30/S 除法│ │ 查表 │ │          │          │
        │  └──────────┘ └──────────┘ └────────────┘ └──────┘ └──────────┘          │
        │  权重 ROM 393,216 B（int8，6×16,384×32 + gram 128×64）· detok 512×64 · 激活/缓存 64,000 B · LUT 4 KB │
        └───────────────────────────────┬──────────────────────────────────────────┘
                                        │ token
                          ┌─────────────┴─────────────┐
                          │  tok_detok → lcd_text      │  tok_detok → uart_tx
                          │  800×480 @25MHz           │
                          └───────────────────────────┘
```

- **prefill 与 decode 是同一条通路**，只有“一次喂几个 token”不同（T = P 或 1）。
  这样 prefill 的摊销（同一份权重喂给多个 token）是真实测出来的，不是估的。
- 权重在 BRAM 里由 `.mem` 固化——这是 ASIC 里“权重刻进 ROM”在 FPGA 上的对应物。
- token 协议是 **9-bit**（BPE 512 词表）：PROMPT 写 `0x200` 清指针、再写 9-bit token；TOKEN 读 `{空,tok[8:0]}`。
  `rtl/tok_detok.sv` 在 PL 侧把 token 去成字节文本（LCD 第 2 行 + UART 逐字节），token 契约见 `docs/66_int8.md` §13、`docs/70_architecture.md` §18。

## 3. 已验证的东西（xsim 实测，日志在 `results/`）

| 模块 | 测试 | 结果 |
|---|---|---|
| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 840/840`（cycles=1715） |
| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=28） |
| `tb_norm` | 归一化（v27 精确 RMSNorm，3 token × 128 维 + 13 个 T 边界） | `[PASS] 84/84`（cycles=387） |
| `tb_softmax` | softmax 行 | `[PASS] 16/16`（cycles=200） |
| `tb_kv` | KV cache 写入/读取（K/V 各 8 头 × 16 维；4 层） | `[PASS] 4096/4096` |
| `tb_lcd_text` | 一帧时序 + 字模像素 | `[PASS] 16/16`（行 1056 拍、帧 554400 拍、DE 384000 像素） |
| `tb_uart` | 自发自收 6 字节 | `[PASS] 5/5`（434 拍/位 = 115207 bps） |
| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 656,455） |
| `tb_sample` | 贪心（BPE golden）+ T=1/T=2 采样（7/7） | `[PASS]` |
| `tb_axil` | AXI-Lite 寄存器/FIFO/LCD/采样路径/9-bit 协议/去 token 化/DBG T 槽 | `[PASS] 114/114` |

Python 位精确参考模型（`tools/tessera/ref_int.py`）自检（v30：`results/exp/deploy_v30_run_all.log`，exit 0，11/11 PASS）：

- 参数量 **390,144** ✓（L4F104；v27–v29 为 393,728）
- BFP 量化往返误差 **1.076%** ✓
- 确定性：两次运行 logits md5 一致（`0614cacf6d52`）✓
- 与 fp32 模型余弦 **0.9977 / 0.9981（同网格）**、末步 argmax 一致 **11/12** ✓（L4F104 权重 `trained_bpe_i8_l4f104.npz`）
- prefill(12) 与 prefill(4)+decode×8 **完全一致** ✓（KV/位置编码正确）
- 训练流程与数据见 [docs/60_train.md](docs/60_train.md)、[docs/65_distill.md](docs/65_distill.md)

## 4. 目录

```
CONTRACT.md          实现契约（模型 + 整数语义，Python 与 RTL 的唯一真值）
rtl/                 tess_pkg.svh（公共整数函数）· gemm_row · norm_rms · softmax_row
                     · rope · kv_cache · sched · tok_detok · lcd_text · uart_tx/rx · tess_top
                     · params.svh（Python 生成的 SH 与权重偏移）
tb/                  自检 testbench（每个都能单独跑）
tools/tessera/       ref_int.py（位精确参考）· quantize.py · export_mem.py
                     · gen_vectors.py · make_font.py · run_all.py · make_hexmem.py
                     · train.py / train_distill.py / eval_v2.py / ffn_probe.py · bpe/（BPE 词表/训练/评测；生产权重 `trained_bpe_i8_q15clong.npz`）
                     · trained.npz（生产 int8-BPE 权重 = v34 q15clong ckpt，sha256 `15F83DDF…`；v30–v33 权重 `bpe/trained_bpe_i8_l4f104.npz`；L2F320 回归权重见 §5 步骤 1）· trained_i8.npz（v20 回退）· trained_v16.npz（v16 回退）
                     · data/tinyshakespeare.txt（1.06 MiB 英文语料）
mem/                 w.mem（393,216 字节 = 389,120 数据 + 4,096 零；6×16,384×32）· 张量（37）· exp/silu/rope LUT · mul 表 16-bit（Q15）/ sh 表（3,136 行）· gram（128 行）· detok · font · prompt
mem/hex/             64-bit/32-bit 字打包（make_hexmem.py 生成，bd.tcl 校验）
scripts/             仿真与综合脚本
results/             仿真日志、golden、评测榜（eval_v2/）、实验账（exp/）、固件报告（fw/）
sw/                  固件源码 tess_main.c + BPE 表 tess_tok.h（tess_tok_selftest.*；无头构建见 docs/30 §12）
docs/                设计说明与验收报告（20_verify / 30_build / 50_technique / 65_distill / 66_int8 / 70_architecture / 90_experiment_report）
```

## 5. 跑起来

```powershell
# 1) 重新生成权重/表/golden/hex（可选，产物已在仓库里；**默认形状 = L4F104（v30–v34）**，权重 = tools\tessera\trained.npz）
python tools\tessera\run_all.py
#    L2F320 回归（可选）：cmd /c "git show 4c9b4b5:tools/tessera/trained.npz > tools\tessera\trained_v27.npz" 取回 v27 权重，
#    再 $env:TESS_LAYERS=2; $env:TESS_FFN=320; $env:TESS_Q15=0; $env:TESS_CALIB_LONG=0; $env:TESS_WEIGHTS="tools\tessera\trained_v27.npz"

# 2) 单元仿真（10 个 tb，ALL PASS）
pwsh -File scripts\sim.ps1

# 3) 综合出 bit（~24–49 分钟；日志 results\bd_vivado_v34.log；隔离工程 scripts\bd_v34.tcl）
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\bd_v34.tcl -tclargs bitstream

# 4) 上板（BOOT MODE=JTAG）：烧 v34 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验
D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results\_program_v34.tcl
D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results\_v34_board_all.tcl
```

## 6. 已知限制（诚实清单）

1. **流水化到瓶颈即止**：v22 后 gemm_row 每 8 MAC 1 拍；v23 双缓冲；v25 LM Head 2 拍/切片；v26 softmax 流水；**v28 64-bit 权重口 + v29 8 行并行**：v29 decode **58,449 拍/token**（权重流下限 49,216 的 84%）；**v30（L4F104）**：prefill(12) 210,664 拍、decode ~63,685 拍/词；**v31（+attn/SwiGLU 流水）**：prefill(12) **178,152**（−15.4%）、decode **59,082**（−7.2%）；**v32（+softmax_row P1 流水 + FIFO 反压 P2）**：prefill(12) **158,568**（−11.0%）、decode **58,506**（−1.0%）；**v33（P3 提频 50→54.545 MHz，逻辑不变）**：拍数同 v32、墙钟 ×0.9166（prefill(12) 2.907 ms、decode 1.094–1.169 ms/tok）；再快需更宽口或 >57 MHz（WNS +1.256 @54.545）。换来的是每个模块都能被逐字节验证。
2. **精确整数 RMSNorm（v27）**：`1/rms` 用 256 项 LUT + 移位做到相对误差 ≤0.24%，与 Python 参考逐位一致（旧 Pow2 近似只作历史；改它可拿回 −0.11 bpb，见 `docs/90` §21）。
3. **softmax 的 exp 只覆盖 d ≤ 32**（d = max − s），d 更大直接记 0；分数经过 `>>2` 后 90% 被 sat8 压缩。
   这是随机权重模型的产物，真实训练过的权重不会这样。
4. **PS 只做控制面**：推理全在 PL；ARM 跑 bare-metal 固件（AXI-Lite 寄存器 + BPE 编解码 + UART 文本 + LCD 文本），不做 DMA/中断。
5. **BRAM 占用**：权重 ROM 393,216 B 容量（L4F104 数据 389,120 B；6×16,384×32 = 96 块 RAMB36 + gram 1 块）
   + 激活 amem 64,000 B（8,000×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **116.5/140 块 BRAM（83.2%）**，余 23.5 块；
   加 ILA 需减 TMAX（`docs/20_verify.md` §4）。
6. **形状（v30 起 = L4F104）**：生产 = 4 层 / FFN=104（390,144 参数；int8 ROM 容量 393,216 B 已满，`w.mem` 留 4,096 B 零填充）；`tess_pkg` 支持 `(2,320)` / `(3,176)`（实验） / `(4,104)` 三种形状（L2F320 用 `-d TESS_L2F320` 回归、L3F176 用 `-d TESS_L3F176` 实验）。历史：FFN 加宽（F384）无效；L3 装不下（int8 136 块 > 容量）；int4 代价 > 收益；**12/18 多种子复现（§27.4c2）**：L4F104 −0.024/−0.036、L3F176 −0.018/−0.027（3/3 同向，fp32 代理）→ L4F104 落地为 **v30**（int8 实测 −0.030/−0.048）；**L3F176 int8 实测（12/19）old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40% → 负，关闭**。

7. **生成文本弱**：44 万参数 + 512 BPE 词表，贪心/采样文本时常循环或不成句（bpb 已明显变好，但语言质量仍远低于人写；
   这是规模上限而非 bug；v27 已按结构消融把数值结构主因修掉（精确 RMSNorm，bpb −0.14~−0.17），下一步见 `docs/90` §21–§22）。
8. **吞吐仍可再上台阶**：v34（同 v33）仿真 decode **58,506 拍/词**、prefill(12) **158,568 拍**；v31 为 59,082 / 178,152；v30 为 63,685 / 210,664；v29 为 58,449 / 161,396。相对 v21（283k / 1.47M 拍、decode 197 tok/s）v32 累计 decode **~4.8×**、prefill **~9.3×**；v33 再 ×1/0.9166（墙钟 decode ~1,000 tok/s 级 @NP1）。已做：E6 双缓冲、LM Head 流水、softmax 流水、E5 行并行、C 64-bit 权重口、8 行并行、深窄形 L4F104（v30）、attn/SwiGLU 流水（v31）、softmax_row 跨行流式（P1，v32）、FIFO 反压+token 计数（P2，v32）；已做 P3 提频（v33：50→54.545 MHz，墙钟 −8.3%）；剩余候选 prefill 行并行、E7 合并；见 `docs/50_technique.md` §9。
