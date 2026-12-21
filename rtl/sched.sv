`timescale 1ns/1ps
// ============================================================================
//  sched.sv —— Tessera-440K 整模型调度器（单时钟 50 MHz）
//
//  一个 token（或一段 prefill token）的前向 = 下面这条固定流水，prefill 与
//  decode 共用同一段代码，只有 nt（1..128）与 pos0 不同：
//
//    ① norm_rms(X, γ=L{l}.g1)                    → X
//    ② gemm X·Wq  → Q       (N=128,K=128,SH_WQ)
//    ③ gemm X·Wk  → KVK     (N=32 ,K=128,SH_WK, ystride=4)
//    ④ gemm X·Wv  → KVV     (N=32 ,K=128,SH_WV, ystride=4)
//    ⑤ rope(Q, KVK, pos=pos0)                     就地旋转
//    ⑥ 逐头 h=0..7：
//         a) 分数 s[i][j]=(Q[i][h]·KVK[j][h/4])>>8  → P。行内 j>pos 的 lane 填
//            m-23，使 d=m-s≥23 → EXP_LUT[d]=0，与 Python 只对 j≤pos 求和等价。
//         b) softmax_row(rows=nt, stride=16)         → P
//         c) AV：acc[i][d]=Σ_j p[i][j]·KVV[j][h/4][d] → 写回 Q 的 h 段（SH_AV）
//    ⑦ gemm Q·Wo → 暂存；残差 X += rs(·,SH_ADD)
//    ⑧ norm_rms(X, γ=L{l}.g2) → X
//    ⑨ gemm X·gate → H，X·up → G
//    ⑩ 逐字节 H = sat8(rs(SILU_LUT[H+128]·G, 7))
//    ⑪ gemm H·down → 暂存；残差 X += rs(·,SH_ADD)
//    ⑫ 全部 NLAYER 层后：末位 token 再做一次 norm(γ=L{NLAYER-1}.g2，CONTRACT §1 的"末层 Norm")，
//       然后 LM Head：logits[n]=X_last·emb[n] → argmax（并列取最小下标）
//
//  层循环（P1）：layer 为 2-bit 计数 0..NLAYER-1；Q_R2 时若 layer != NLAYER-1 则
//  layer+1 并回到 Q_CP1（下一层的 norm1 输入 = 残差 X），否则进入末层 Norm/LM Head。
//  每层权重基址/γ 行/移位量/per-channel 表行/KV 区基址都按 layer 选通：
//    L4F104（NLAYER=4, FFN=104）：层基址 8192 + 10112*l；层内 wq/wk/wv/wo/gate/up/down =
//      +0/+2048/+2560/+3072/+5120/+6784/+8448（64-bit 字）；γ g1=layer*32，g2=layer*32+16；
//      KV 层步长 TMAX*4=512 字。
//
//  内存映射（amem，64 位字；L4F104 共 8,000 字，L2F320 为 7,680 字；X/Q/H/G 按 NP_MAX=32 分配，KV/P 按 TMAX=128）：
//    X    0..511        (32 token × 16 字)      Q   512..1023        (32 token × 16 字)
//    KVK  1024 起 NLAYER*TMAX*4 字              KVV 紧随其后          (每层 TMAX*4=512 字 = 128 位置 × 4 字)
//    P    其后 TMAX*16 = 2048 字               H   其后 NPM*(FFN/8) 字   G   最后 NPM*(FFN/8) 字
//    L4F104：KVK 1024..3071, KVV 3072..5119, P 5120..7167, H 7168..7583, G 7584..7999
//    L2F320：KVK 1024..2047, KVV 2048..3071, P 3072..5119, H 5120..6399, G 6400..7679
//  每 token 的 X/Q 占 16 字（128 字节），H/G 占 FFN/8 字（FFN=104 → 13 字 = 104 字节），KV 每层每位置 4 字。
//  只有 KV 与 P 按"绝对位置"寻址；X/Q/H/G 是当前 token 块的暂存区，按块内
//  下标寻址（prefill 时块内下标 = pos0..pos0+nt-1 且 pos0=0，decode 时
//  块里只有 1 个 token）。
//
//  地址口宽度：gemm_row/norm_rms/softmax_row/rope 的 amem 地址口是 14 位
//  （≤16383 字）。本布局最大地址 7999（L4F104）/ 7679（L2F320），仍在范围内。
//  g_trow 为 12 位（T_TOTAL：L4F104 3136，L2F320 2688）；gram 读地址 gaddr 为 7 位（GRAM_W=128）。
//
//  RoPE LUT 适配：既有 rope.sv 的 caddr = pos*16 + j，而 mem/rope_cos.mem 是
//  1024 个 int16 = 256 字（word[pos*2+w] 装 4 个 int16）。这里做一次地址映射
//  rom_addr = pos*2 + j[0]（pos = caddr[11:4]），不改已通过自检的 rope.sv。
// ============================================================================
`include "tess_pkg.svh"
`include "params.svh"

module sched (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,          // 单拍启动
  input  logic [6:0]  n_prompt,       // prefill token 数（1..76）
  input  logic [7:0]  n_gen,          // 总共生成 token 数（含 prefill 末位的 argmax）
  input  logic        sample_en,      // CTRL[2]：1=采样（0=贪心，与原行为逐位一致）
  input  logic        sample_t2,      // CTRL[3]：1=温度 2（仅 sample_en=1 有效）
  input  logic        tok_ready,      // v32：token_out 可被上游接收；0 时在 S_FIN 等（FIFO 反压）

  output logic        busy,
  output logic        done,
  output logic [8:0]  token_out,      // argmax 结果（0..511）
  output logic        token_valid,    // 单拍

  // ---- wmem（int8 权重 ROM；v28 64-bit 权重口：64-bit 字地址 0..49,151，每字 8 个 int8）----
  output logic [15:0] waddr,
  input  logic [63:0] wdata,
  // ---- γ ROM（GRAM_W×64-bit 分布式 ROM；地址 = 行 r*16 + q；每层 2 行：r=2l → L{l}_G1，r=2l+1 → L{l}_G2）----
  output logic [6:0]  gaddr,
  input  logic [63:0] gdata,
  // ---- amem（激活，64 位字，4,992 字）----
  output logic [14:0] araddr,
  input  logic [63:0] ardata,
  output logic [14:0] wraddr,
  output logic [63:0] wrdata,
  output logic [7:0]  wrsel,
  output logic        wr_en,
  // ---- RoPE LUT（256 字 × 4 个 int16）----
  output logic [7:0]  caddr,
  input  logic [63:0] cdata,
  output logic [7:0]  saddr,
  input  logic [63:0] sdata,
  // ---- SILU LUT（32 字 × 8 个 int8）----
  output logic [4:0]  silu_addr,
  input  logic [63:0] silu_data,
  // ---- prompt ROM（9 位 token）----
  output logic [6:0]  paddr,
  input  logic [8:0]  pdata,
  // ---- logits 对拍口（512 × int32，仿真采数用；顶层可不接）----
  output logic        lg_we,
  output logic [8:0]  lg_addr,
  output logic signed [31:0] lg_data,
  // ---- 性能计数 ----
  output logic [31:0] perf_cycle,
  output logic [31:0] perf_wbytes,
  output logic [31:0] perf_macs
);
  // ============================================================ 常量
  // amem 分区（字，64 位）。X/Q/H/G 按 NP_MAX 个 token 分配（prefill 上限），
  // KV/P 按 TMAX；X/Q/H/G 与 KV/P 分区互不覆盖，NP_MAX=32。
  // 推导（L4F104 → 8,000 字；L2F320 → 7,680 字）：
  //   XB=0, QB=512, KKB=1024, KVB=1024+NLAYER*TMAX*4, PB=KVB+NLAYER*TMAX*4,
  //   HB=PB+TMAX*16, GB=HB+NPM*(FFN/8), AMAX=GB+NPM*(FFN/8)
  localparam int NPM = 32;                  // 一次 prefill 的 token 上限
  // FFN 维度相关的通用分块（FFN 由 tess_pkg 给出；L4F104=104，L2F320=320）
  localparam int FW    = FFN / 8;           // 每 token 的 H/G 区字数（320→40，104→13）
  localparam int NCH   = (FFN + 127) / 128; // FFN 分块数（gemm_row 行计数 n 只有 7 位，单次 ≤128 行）
  localparam int NCHM1 = NCH - 1;           // 末块编号（L4F104: 0）
  localparam int RLAST = FFN - 128 * NCHM1; // 末块行数（320→64，104→104）
  localparam logic [14:0] XB   = 15'd0;                              // X
  localparam logic [14:0] QB   = 15'd0 + NPM * 16;                   // Q
  localparam logic [14:0] KKB  = QB  + NPM * 16;                     // KVK
  localparam logic [14:0] KVB  = KKB + NLAYER * TMAX * 4;            // KVV（每层 TMAX*4 字）
  localparam logic [14:0] PB   = KVB + NLAYER * TMAX * 4;            // P
  localparam logic [14:0] HB   = PB  + TMAX * 16;                    // H
  localparam logic [14:0] GB   = HB  + NPM * FW;                     // G（每 token FFN/8 字）
  localparam logic [14:0] AMAX = GB  + NPM * FW;                     // 区内总字数
  localparam logic [14:0] KVL15 = TMAX * 4;                          // KV 每层字数（512）
  localparam logic [1:0]  LAST_LAYER = NLAYER - 1;                   // 末层编号（L4: 3；L2: 1）

  // 权重基址一律用 A_*/8（params.svh 的 A_* 单位是 int8 字节；v28 64-bit 权重口每字 8 个 int8）。
  // 行基址/列偏移全部按"64-bit 字"计：行 = klen/8 字（128 权重→16 字，104 权重→13 字）。
  // 层 l 的基址 = A_L0_WQ/8 + l*(A_L1_WQ-A_L0_WQ)/8；层内偏移 = (A_L0_<T>-A_L0_WQ)/8。
  // 不硬编码 4 层参数名：对任意 NLAYER（params.svh 有 L0/L1，层内布局顺序固定）都成立。
  // L4F104：L0W=8192，LSW=10112，O_WK=2048，O_WV=2560，O_WO=3072，O_GT=5120，O_UP=6784，O_DN=8448。
  localparam logic [15:0] AEW  = A_EMB / 8;
  localparam logic [15:0] L0W  = A_L0_WQ / 8;                     // 层 0 基址（=L0W）
  localparam logic [15:0] LSW  = (A_L1_WQ - A_L0_WQ) / 8;          // 层步长（每层参数字节/8）
  localparam logic [15:0] O_WQ = 16'd0;
  localparam logic [15:0] O_WK = (A_L0_WK   - A_L0_WQ) / 8;
  localparam logic [15:0] O_WV = (A_L0_WV   - A_L0_WQ) / 8;
  localparam logic [15:0] O_WO = (A_L0_WO   - A_L0_WQ) / 8;
  localparam logic [15:0] O_GT = (A_L0_GATE - A_L0_WQ) / 8;
  localparam logic [15:0] O_UP = (A_L0_UP   - A_L0_WQ) / 8;
  localparam logic [15:0] O_DN = (A_L0_DOWN - A_L0_WQ) / 8;
  // γ 走独立 gram ROM：每层 2 行，行 r=2*l → L{l}_G1，r=2*l+1 → L{l}_G2，每行 16 个 64-bit 字；
  // 行基址（gram 字地址）= r*16 = layer*32 / layer*32+16（L4F104：0/16/32/48/64/80/96/112）。
  // （norm_rms 的 gam_base + j 直接是 gram 地址。）
  localparam logic [6:0] BG_LAST2 = (2 * (NLAYER - 1) + 1) * 16;   // 末层 g2 行基址（L4:112；L2:48）
  // per-channel 表行基址 g_trow：T_L{l}_<T>，同样由 T_L0_*/T_L1_WQ 推出层步长与层内偏移。
  // L4F104：TSTEP=656，wq +0, wk +128, wv +160, wo +192, gate +320, up +424, down +528。
  localparam logic [11:0] T0W   = T_L0_WQ;
  localparam logic [11:0] TSTEP = T_L1_WQ - T_L0_WQ;
  localparam logic [11:0] O_TWK = T_L0_WK   - T_L0_WQ;
  localparam logic [11:0] O_TWV = T_L0_WV   - T_L0_WQ;
  localparam logic [11:0] O_TWO = T_L0_WO   - T_L0_WQ;
  localparam logic [11:0] O_TGT = T_L0_GATE - T_L0_WQ;
  localparam logic [11:0] O_TUP = T_L0_UP   - T_L0_WQ;
  localparam logic [11:0] O_TDN = T_L0_DOWN - T_L0_WQ;

  // ---- scratch 分配（norm 不能就地覆盖 X：残差要用"norm 前"的残差流）----
  //   norm1 输出 → G 区（相对 token 0 起，nt*16 字，≤2048）
  //   norm2 / 末层 norm 输出 → Q 区（相对 token 0 起）
  //   Wo / down 的 gemm 输出 → H / Q 的暂存（相对 token 0 起）
  localparam logic [13:0] NGO = 14'd0;      // norm1 暂存基址（G 区）
  localparam logic [13:0] NQO = 14'd0;      // norm2/末层 norm 暂存基址（Q 区）

  localparam logic [4:0] Q_EMB=5'd0, Q_N1=5'd1, Q_WQ=5'd2, Q_WK=5'd3, Q_WV=5'd4,
                         Q_ROPE=5'd5, Q_ATT=5'd6, Q_WO=5'd7, Q_R1=5'd8,
                         Q_N2=5'd9, Q_GATE=5'd10, Q_UP=5'd11, Q_SILU=5'd12,
                         Q_DOWN=5'd13, Q_R2=5'd14, Q_LN=5'd15, Q_LM=5'd16,
                         Q_CP1=5'd17, Q_CP2=5'd18, Q_CPL=5'd19;

  localparam logic [6:0]
    S_IDLE=0, S_DISP=1, S_L_GEMM=2, S_L_NORM=3, S_L_ROPE=4, S_L_GO=5,
    S_WAIT=6, S_NEXT=7, S_FIN=8, S_DONE=9,
    S_E0=10, S_E1=11, S_E2=12, S_E3=13, S_E4=14, S_E5=15,
    S_R0=16, S_R1=17, S_R2=18, S_R3=19,
    S_U0=20, S_U1=21, S_U2=22, S_U3=23, S_U4=24, S_U5=25, S_U6=26,
    S_A_H=28, S_A_ROW=29,
    S_A_Q0=30, S_A_Q1=31, S_A_Q2=32, S_A_Q3=33,
    S_A_K0=34, S_A_K1=35, S_A_K2=36, S_A_K3=37,
    S_A_K4=27,                       // 分数点积流水第 2 级（树 + 重量化 + 比较）
    S_A_PT=38, S_A_PT0=39, S_A_PT1=40, S_A_PT2=41,
    S_A_SM0=42, S_A_SM1=43, S_A_SM2=44,
    S_A_VROW=45, S_A_VP=46, S_A_VP1=47, S_A_VP2=48,
    S_A_V0=49, S_A_V1=50, S_A_V2=51, S_A_V3=52, S_A_V4=53,
    S_A_VW0=54, S_A_VW1=55, S_A_NEXT=56,
    S_M0=57, S_M1=58, S_M1B=59, S_M2=60, S_M3=61, S_M4=62,
    S_M4B=66,                        // LM Head 点积流水第 2 级（树 + 累加 / argmax）
    S_M4C=73,                        // LM Head 点积流水第 1b 级（int8 权重的 hi 32-bit 字）
    S_C0=63, S_C1=64, S_C2=65,
    S_Z0=67, S_Z1=68, S_Z2=69,       // 采样：Z = Σ expv(mb - logit)
    S_S0=70, S_S1=71, S_S2=72;       // 采样：LFSR 阈值累计比较选 token

  // ============================================================ 寄存器（先全部声明）
  logic [6:0]  st;
  logic [4:0]  seq;
  logic [7:0]  pos0;
  logic [6:0]  nt;
  logic [1:0]  layer;                 // 当前层 0..NLAYER-1
  logic [7:0]  gen_cnt;
  logic [8:0]  tok_cur, best_n;
  logic [3:0]  sel;

  // 嵌入
  logic [6:0]  ei, ew;
  logic [8:0]  etok;
  logic [63:0] ewr;
  // 残差
  logic [6:0]  rm, rw;
  logic [63:0] xw, res_w;
  logic [14:0] res_yb;
  logic [4:0]  res_sh;
  // SwiGLU
  logic [6:0]  um, uw;
  logic [3:0]  si;
  logic [63:0] hw, gw, resw;
  logic [7:0]  idx_r;
  // 注意力
  logic [2:0]  a_head;
  logic [6:0]  a_r, a_j;
  logic [7:0]  qi;
  logic signed [7:0] mx, fill;
  logic [63:0] q0, q1, k0, pword, v0, v1;
  logic [4:0]  pw;
  logic [8:0]  k_rd;                  // v30-pipe：分数点积累加流水下一待发 K 字（2*key + w）
  logic [8:0]  v_lin;                 // v30-pipe：AV 流水下一待发 V 字（2*key + w）
  logic [8:0]  p_next;                // v30-pipe：AV 流水下一待发 P 组号
  logic [8:0]  v_c;                   // v30-pipe：AV 流水已消费的 V 字计数
  logic [10:0] tag_d1, tag_d2;        // v30-pipe：读数据标签 {valid, is_p, lin[8:0]}
  logic signed [7:0] avp_a, avp_b;    // v30-pipe：当前 key / 上一 key 的 p 字节（乘加操作数寄存）
  logic signed [31:0] acc [0:15];
  logic [63:0] avw0, avw1, pat_w;
  // LM Head
  logic [63:0] xl [0:15];
  logic [6:0]  mk;
  logic [9:0]  mn;
  logic signed [31:0] macc, mb;
  // 采样（CTRL[2]）：LM 阶段 logits 存 PB[0..511]；Z=Σ expv(d) 后按 LFSR 阈值累计选 token
  // lfsr：xorshift32；每次 start 重置为种子并用 prompt token 异或，故同 prompt 同序列。
  logic [31:0] z_sum, r_thr, lfsr;
  logic [31:0] cum;
  logic [8:0]  sidx;
  wire [31:0] lfsr_x1   = lfsr ^ (lfsr << 13);
  wire [31:0] lfsr_x2   = lfsr_x1 ^ (lfsr_x1 >> 17);
  wire [31:0] lfsr_next = lfsr_x2 ^ (lfsr_x2 << 5);
  // 自定义块总线出口
  logic [14:0] c_araddr, c_wraddr;
  logic [63:0] c_wrdata;
  logic [7:0]  c_wrsel;
  logic        c_wr_en;
  logic [15:0] c_waddr;
  // 引擎作业参数
  logic [6:0]  g_nt;
  logic [8:0]  g_nrows;
  logic [9:0]  g_klen;
  logic [15:0] g_wbase;
  logic [11:0] g_trow;                // per-channel 表行基址
  logic [13:0] g_abase, g_ybase;
  logic [5:0]  g_ystride;
  logic [4:0]  g_sh;
  logic [6:0]  n_nt;
  logic [13:0] n_base;
  logic [5:0]  n_stride;
  logic [15:0] n_gam;
  logic [7:0]  m_rows;
  logic [5:0]  m_stride;
  logic [13:0] m_base;
  logic [6:0]  r_nt;
  logic [7:0]  r_pos0;
  logic [13:0] r_qbase, r_kbase;
  // FFN 行分块（gemm_row 的行计数 n 只有 7 位，单次最多 128 行；FFN=320 时 128+128+64）
  logic [1:0]  gch;
  // 残差流 → 暂存的整块拷贝（norm 模块是"就地"的，必须先拷到 scratch 再 norm）
  logic [14:0] cp_src, cp_dst;
  logic [6:0]  cp_nt, cm, cw;

  // ============================================================ 工具函数
  function automatic int f_dot8(input logic [63:0] a, input logic [63:0] b);
    int s;
    s = 0;
    for (int k = 0; k < 8; k++)
      s = s + int'($signed(a[k*8 +: 8])) * int'($signed(b[k*8 +: 8]));
    return s;
  endfunction

  function automatic int f_dot16(input logic [63:0] a0, input logic [63:0] a1,
                                 input logic [63:0] b0, input logic [63:0] b1);
    return f_dot8(a0, b0) + f_dot8(a1, b1);
  endfunction

  // 残差：o = sat8(x + rs(y, sh))
  function automatic logic [63:0] f_addres(input logic [63:0] x,
                                           input logic [63:0] y, input int sh);
    logic [63:0] o;
    for (int b = 0; b < 8; b++)
      o[b*8 +: 8] = f_sat8(int'($signed(x[b*8 +: 8])) +
                           f_rsh(int'($signed(y[b*8 +: 8])), sh));
    return o;
  endfunction

  // ============================================================ 区域偏移
  // X/Q/H/G 是"当前 token 块"的暂存区，一律按块内下标 0..NP_MAX-1 寻址：
  // prefill 的块内下标就是 0..nt-1（pos0=0），decode 的块里只有 1 个 token。
  // 绝不能按 pos0 偏移——旧版用 pos0*16 把 X/Q/H/G 顶到高地址，pos0≥8 时会
  // 撞进 KVK/KVV 区（Q at 256 = KVK 基址）和 H/G 互撞，decode 因此出错。
  // 只有 KV 与 P 按绝对位置寻址（它们是"每 position 一份"的）。
  wire [14:0] po   = {7'd0, pos0} << 4;              // pos0*16：P 的行偏移
  wire [14:0] ko   = {7'd0, pos0} << 2;              // pos0*4 ：KV 的绝对位置偏移
  wire [14:0] xb15 = XB;
  wire [14:0] qb15 = QB;
  // KV 缓存按层分块：每层 TMAX*4 字（TMAX=128 → 512 字），层 l 基址 = 区基址 + l*512
  wire [14:0] kkb_l = KKB + ({13'd0, layer} * KVL15);
  wire [14:0] kvb_l = KVB + ({13'd0, layer} * KVL15);
  wire [14:0] kb15 = kkb_l + ko;
  wire [14:0] vb15 = kvb_l + ko;
  wire [14:0] pb15 = PB + po;
  wire [14:0] hb15 = HB;
  wire [14:0] gb15 = GB;
  wire [14:0] xlast = XB + (({8'd0, nt} - 15'd1) * 15'd16);

  // 注意力里按"绝对位置"寻址的行/表（P/KV），Q 行按块内下标
  wire [14:0] prow_q = QB + ({8'd0, a_r} * 15'd16);
  wire [14:0] prow_p = PB + (qi * 15'd16);
  wire [14:0] krow_k = kkb_l + (a_j * 15'd4) + (a_head[2] ? 15'd2 : 15'd0);
  wire [14:0] krow_v = kvb_l + (a_j * 15'd4) + (a_head[2] ? 15'd2 : 15'd0);
  // v30-pipe：PT 行重写的"写回字号" = 发地址计数 pw - 2（读延迟 2 拍）
  wire [3:0]  pt_wi  = pw[3:0] - 4'd2;
  // v30-pipe：分数点积流水（每 key 2 字：w0→prd_a、w1→prd_b，下一拍求和写分数）
  wire [8:0]  k_last = {qi, 1'b1};                       // 最后一个 K 字号 = 2*qi+1
  wire [14:0] kaddr  = kkb_l + {3'b0, k_rd[8:1], 2'b00}
                             + (a_head[2] ? 15'd2 : 15'd0) + {14'd0, k_rd[0]};
  // 当前正在求和的 key：K3 求和的是 a_j-1（a_j 是刚收到 w0 的 key），K0 求和 a_j（末 key）
  wire [6:0]  sk     = (st == S_A_K0) ? a_j : (a_j - 7'd1);
  // v30-pipe：AV 流水（P 组每 8 key 一个字 + V 每 key 2 字，单读口每拍 1 字；读延迟 2 拍用 tag 对齐）
  wire [8:0]  qi_nx    = {1'b0, pos0} + {2'b0, a_r};
  wire [14:0] prow_p_nx = PB + {2'b0, qi_nx, 4'b0};
  wire [8:0]  v_last_n = {qi, 1'b1} + 9'd1;             // 2*(qi+1) = 2N
  wire        v_need_p = (v_lin[3:0] == 4'd0) && (p_next == v_lin[8:4]) && (v_lin < v_last_n);
  wire        v_iss_v  = !v_need_p && (v_lin < v_last_n);
  wire [14:0] vaddr    = kvb_l + {3'b0, v_lin[8:1], 2'b00}
                               + (a_head[2] ? 15'd2 : 15'd0) + {14'd0, v_lin[0]};
  wire [10:0] tag0     = v_need_p ? 11'b1_1_000000000 : (v_iss_v ? {1'b1, 1'b0, v_lin} : 11'd0);

  // 权重基址（单位：64-bit 字）：layer_wb = L0W + layer*LSW（2-bit layer × 常量 → 4 选 1 小 mux），
  // 层内各矩阵 = layer_wb + O_*。全部由 params.svh 的 A_* 常量推出，无硬编码层数。
  wire [15:0] layer_wb = L0W + ({14'd0, layer} * LSW);
  wire [15:0] wb_wq   = layer_wb + O_WQ;
  wire [15:0] wb_wk   = layer_wb + O_WK;
  wire [15:0] wb_wv   = layer_wb + O_WV;
  wire [15:0] wb_wo   = layer_wb + O_WO;
  wire [15:0] wb_gate = layer_wb + O_GT;
  wire [15:0] wb_up   = layer_wb + O_UP;
  wire [15:0] wb_dn   = layer_wb + O_DN;
  // γ 基址（gram 字地址，7 位）：g1 = layer*32，g2 = layer*32+16。
  // 注意：Q_N2 曾经误用 wb_g1（见 docs/20_verify.md 的 bug 记录），
  // v3 权重四个 γ 全是 127 所以不可见，换权重后马上暴露 1 LSB 差。
  wire [6:0]  wb_g1   = {layer, 5'd0};
  wire [6:0]  wb_g2   = {layer, 5'd0} + 7'd16;
  // per-channel 表行基址（12 位）：t_lbase = T_L0_WQ + layer*TSTEP，层内各张量 + O_T*。
  wire [11:0] t_lbase = T0W + ({10'd0, layer} * TSTEP);
  wire [11:0] trow_wq = t_lbase;
  wire [11:0] trow_wk = t_lbase + O_TWK;
  wire [11:0] trow_wv = t_lbase + O_TWV;
  wire [11:0] trow_wo = t_lbase + O_TWO;
  // gate/up 在 FFN>128 时按块（128 行）追加 gch*128；FFN=104（NCH=1）时 gch 恒 0。
  wire [11:0] trow_gate = t_lbase + O_TGT + (gch * 12'd128);
  wire [11:0] trow_up   = t_lbase + O_TUP + (gch * 12'd128);
  wire [11:0] trow_dn   = t_lbase + O_TDN;
  // FFN 分块（每块最多 128 行；K=128 → 每行 128/4 = 32 个字，128 行 = 4096 个字）
  // 末块行数 RLAST 取自 tess_pkg.FFN：320→64（128+128+64）；104→104（单块，NCH=1）
  wire [8:0]  g_nrows_ch = (gch == NCHM1[1:0]) ? RLAST[8:0] : 9'd128;
  // v28：chunk 步长按 64-bit 字 = 128 行 × 16 字/行 = 2048
  wire [15:0] wb_gate_ch = wb_gate + {3'b0, gch, 11'd0};
  wire [15:0] wb_up_ch   = wb_up   + {3'b0, gch, 11'd0};
  wire [14:0] hb_ch      = hb15 + (gch * 15'd16);
  wire [14:0] gb_ch      = gb15 + (gch * 15'd16);
  // 每层移位量（params.svh 的 SH_*_L{l}）。按层选通：L0 为默认值，L1 必选；
  // L2/L3 只在其参数键存在时（tess_pkg 的 `TESS_HAS_L2 / `TESS_HAS_L3）才引用。
  // 每条都是常量 4 选 1（layer 2-bit）→ 1~2 级 LUT，组合路径不深。
  logic [4:0] sh_wq, sh_wk, sh_wv, sh_wo, sh_gate, sh_up, sh_dn, sh_av, sh_add;
  always_comb begin
    sh_wq   = SH_WQ_L0;   sh_wk   = SH_WK_L0;   sh_wv  = SH_WV_L0;
    sh_wo   = SH_WO_L0;   sh_gate = SH_GATE_L0; sh_up  = SH_UP_L0;
    sh_dn   = SH_DOWN_L0; sh_av   = SH_AV_L0;   sh_add = SH_ADD_L0;
    case (layer)
      2'd1: begin
        sh_wq = SH_WQ_L1;   sh_wk = SH_WK_L1;   sh_wv = SH_WV_L1;
        sh_wo = SH_WO_L1;   sh_gate = SH_GATE_L1; sh_up = SH_UP_L1;
        sh_dn = SH_DOWN_L1; sh_av = SH_AV_L1;   sh_add = SH_ADD_L1;
      end
`ifdef TESS_HAS_L2
      2'd2: begin
        sh_wq = SH_WQ_L2;   sh_wk = SH_WK_L2;   sh_wv = SH_WV_L2;
        sh_wo = SH_WO_L2;   sh_gate = SH_GATE_L2; sh_up = SH_UP_L2;
        sh_dn = SH_DOWN_L2; sh_av = SH_AV_L2;   sh_add = SH_ADD_L2;
      end
`endif
`ifdef TESS_HAS_L3
      2'd3: begin
        sh_wq = SH_WQ_L3;   sh_wk = SH_WK_L3;   sh_wv = SH_WV_L3;
        sh_wo = SH_WO_L3;   sh_gate = SH_GATE_L3; sh_up = SH_UP_L3;
        sh_dn = SH_DOWN_L3; sh_av = SH_AV_L3;   sh_add = SH_ADD_L3;
      end
`endif
      default: ;
    endcase
  end

  // 组合运算
  // ---- 注意力分数点积：两级流水（流水化前 16 次 MAC + 重量化 + 比较全在一拍，
  //      sched 里 43 级逻辑 / 28.8 ns，是 50 MHz 的真正关键路径）
  //   级 1（S_A_K3）：16 个 int8×int8 乘积寄存
  //   级 2（S_A_K4）：平衡加法树 + 舍入右移 + sat8 + 与 mx 比较
  //   整数语义与 f_dot16(q0,q1,k0,ardata) 完全一致（整数加法精确、可重排）。
  logic signed [15:0] prd_a [0:7];      // q0 · k0
  logic signed [15:0] prd_b [0:7];      // q1 · k1(ardata)
  logic signed [18:0] sc_t0 [0:3];
  logic signed [19:0] sc_t1 [0:1];
  logic signed [31:0] sc_sum;
  logic signed [7:0]  sc_val;

  always_comb begin
    for (int i = 0; i < 4; i++) sc_t0[i] = prd_a[2*i] + prd_a[2*i+1]
                                         + prd_b[2*i] + prd_b[2*i+1];
    sc_t1[0] = sc_t0[0] + sc_t0[1];
    sc_t1[1] = sc_t0[2] + sc_t0[3];
    sc_sum   = sc_t1[0] + sc_t1[1];
    sc_val   = f_sat8(f_rsh(sc_sum, 9));   // 9 = SCORE_SH（v3）：int8 q/k 均值 ~65，16 维点积经 >>9 后基本不进 sat8 饱和区（标定权重探针 0.2%/0.07%）；v2 的 8 训练后回升到 21%/35%
  end

  wire signed [7:0]  av_p   = pword[a_j[2:0]*8 +: 8];
  // LM Head：emb 是 int8（每字 8 个），每拍 8 次 MAC
  // ---- 同样拆成两级流水（原 "8 乘 + 串行加 + macc + argmax 比较" 一拍 18.5 ns）：
  //   级 1（S_M4）：8 个乘积寄存；级 2（S_M4B）：平衡树 + 累加 / 存 / argmax
  //   周期数与原来持平：地址在 M4 发出，两拍后正好是下一次 M4。
  logic signed [15:0] mp [0:7];
  // v28 LM Head：1 拍/切片（8 个乘积同拍寄存），下一拍 msum 求和并累加（8×16129 < 2^17 → 20-bit 足够）
  logic signed [19:0] msum;
  always_comb begin
    msum = $signed(mp[0]) + $signed(mp[1]) + $signed(mp[2]) + $signed(mp[3])
         + $signed(mp[4]) + $signed(mp[5]) + $signed(mp[6]) + $signed(mp[7]);
  end

  // v30-pipe：si 可为 8（末尾哨兵），低 3 位取 hw 字节（si=8 时预取 hw[0]，不锁存）
  wire [7:0]         silu_idx = int'($signed(hw[si[2:0]*8 +: 8])) + 8'sd128;
  wire [2:0]         silu_sb  = si[2:0] - 3'd1;   // v30-pipe：U4 循环里正在算的输出字节 = si-1

  // ============================================================ 引擎实例
  logic        g_busy, g_done;
  logic [15:0] gemm_waddr;
  logic [13:0] gemm_araddr, gemm_wraddr;
  logic [63:0] gemm_wrdata;
  logic [7:0]  gemm_wrsel;
  logic        gemm_wr_en;

  logic        n_busy, n_done;
  logic [13:0] norm_araddr, norm_wraddr;
  logic [63:0] norm_wrdata;
  logic [7:0]  norm_wrsel;
  logic        norm_wr_en;
  logic [15:0] norm_gaddr;

  logic        m_busy, m_done;
  logic [13:0] sm_araddr, sm_wraddr;
  logic [63:0] sm_wrdata;
  logic [7:0]  sm_wrsel;
  logic        sm_wr_en;

  logic        r_busy, r_done;
  logic [13:0] rope_araddr, rope_wraddr;
  logic [63:0] rope_wrdata;
  logic [7:0]  rope_wrsel;
  logic        rope_wr_en;
  logic [11:0] rope_caddr, rope_saddr;

  // 启动脉冲：参数在 S_L_* / S_A_SM0 登记，下一拍才拉 start
  wire g_start = (st == S_L_GO) && (sel == 4'd1);
  wire n_start = (st == S_L_GO) && (sel == 4'd2);
  wire r_start = (st == S_L_GO) && (sel == 4'd4);
  wire m_start = ((st == S_L_GO) && (sel == 4'd3)) || (st == S_A_SM1);

  gemm_row u_gemm (
    .clk(clk), .rst_n(rst_n), .start(g_start),
    .nt(g_nt), .nrows(g_nrows), .klen(g_klen), .wbase(g_wbase), .trow(g_trow),
    .abase(g_abase), .ybase(g_ybase), .ystride(g_ystride), .sh(g_sh),
    .busy(g_busy), .done(g_done),
    .waddr(gemm_waddr), .wdata(wdata),
    .araddr(gemm_araddr), .ardata(ardata),
    .wraddr(gemm_wraddr), .wrdata(gemm_wrdata), .wrsel(gemm_wrsel), .wr_en(gemm_wr_en)
  );

  norm_rms u_norm (
    .clk(clk), .rst_n(rst_n), .start(n_start),
    .nt(n_nt), .base(n_base), .stride_w(n_stride), .gam_base(n_gam),
    .busy(n_busy), .done(n_done),
    .araddr(norm_araddr), .ardata(ardata),
    .wraddr(norm_wraddr), .wrdata(norm_wrdata), .wrsel(norm_wrsel), .wr_en(norm_wr_en),
    .gaddr(norm_gaddr), .gdata(gdata)
  );

  softmax_row u_sm (
    .clk(clk), .rst_n(rst_n), .start(m_start), .prenorm(1'b1),
    .rows(m_rows), .stride_w(m_stride), .base(m_base),
    .busy(m_busy), .done(m_done),
    .araddr(sm_araddr), .ardata(ardata),
    .wraddr(sm_wraddr), .wrdata(sm_wrdata), .wrsel(sm_wrsel), .wr_en(sm_wr_en)
  );

  rope u_rope (
    .clk(clk), .rst_n(rst_n), .start(r_start),
    .nt(r_nt), .pos0(r_pos0), .qbase(r_qbase), .kbase(r_kbase),
    .busy(r_busy), .done(r_done),
    .araddr(rope_araddr), .ardata(ardata),
    .wraddr(rope_wraddr), .wrdata(rope_wrdata), .wrsel(rope_wrsel), .wr_en(rope_wr_en),
    .caddr(rope_caddr), .cdata(cdata),
    .saddr(rope_saddr), .sdata(sdata)
  );

  // RoPE LUT 地址适配：pos*16+j → pos*2 + j[0]
  assign caddr = {rope_caddr[10:4], rope_caddr[0]};
  assign saddr = {rope_saddr[10:4], rope_saddr[0]};

  // ============================================================ 组合结果
  assign silu_addr = silu_idx[7:3];
  assign res_w     = f_addres(xw, ardata, int'(res_sh));

  always_comb begin
    for (int b = 0; b < 8; b++) begin
      avw0[b*8 +: 8] = f_sat8(f_rsh(acc[b],   int'(sh_av)));
      avw1[b*8 +: 8] = f_sat8(f_rsh(acc[b+8], int'(sh_av)));
    end
  end

  always_comb begin
    // 分数行重写：有效 lane 平移成 s-mx+100（max 恒为 100，softmax 的 d=m-s 不变），
    // 未用 lane 填 100-23=77 → d=23 → EXP_LUT[23]=0，与 Python 只对 j≤pos 求和等价。
    // 平移量只影响 d 的绝对值，故对 d≤22 的 lane 逐位一致；d>54 的 lane 会被 sat8
    // 饱和，但那时 d'≥227 → clamp 31 → e=0，与 Python 的 e=0 相同。
    for (int b = 0; b < 8; b++)
      pat_w[b*8 +: 8] = ((pt_wi * 8 + b) > qi)
                        ? fill
                        : f_sat8(int'($signed(ardata[b*8 +: 8])) - int'(mx) + 100);
  end

  // ============================================================ 总线复用
  always_comb begin
    araddr = 15'd0; wraddr = 15'd0; wrdata = 64'd0; wrsel = 8'd0; wr_en = 1'b0;
    case (sel)
      4'd1: begin
        araddr = {1'b0, gemm_araddr};
        wraddr = {1'b0, gemm_wraddr};
        wrdata = gemm_wrdata;
        wrsel  = gemm_wrsel;
        wr_en  = gemm_wr_en;
      end
      4'd2: begin
        araddr = {1'b0, norm_araddr};
        wraddr = {1'b0, norm_wraddr};
        wrdata = norm_wrdata;
        wrsel  = norm_wrsel;
        wr_en  = norm_wr_en;
      end
      4'd3: begin
        araddr = {1'b0, sm_araddr};
        wraddr = {1'b0, sm_wraddr};
        wrdata = sm_wrdata;
        wrsel  = sm_wrsel;
        wr_en  = sm_wr_en;
      end
      4'd4: begin
        araddr = {1'b0, rope_araddr};
        wraddr = {1'b0, rope_wraddr};
        wrdata = rope_wrdata;
        wrsel  = rope_wrsel;
        wr_en  = rope_wr_en;
      end
      4'd5: begin
        araddr = c_araddr;
        wraddr = c_wraddr;
        wrdata = c_wrdata;
        wrsel  = c_wrsel;
        wr_en  = c_wr_en;
      end
      default: ;
    endcase
  end

  // 权重读地址：gemm 引擎（sel=1）或 sched 直读（sel=5：emb/LM Head）；γ 走独立 gram 口。
  always_comb begin
    case (sel)
      4'd1:    waddr = gemm_waddr;
      4'd5:    waddr = c_waddr;
      default: waddr = 16'd0;
    endcase
  end
  // γ 读地址：norm_rms 登记的 gam_base + j（行 r*16+q）；gram 1 拍同步读。
  // GRAM_W=128 字 → 7 位地址（L4F104 最高 112+15=127；L2F320 最高 48+15=63）。
  assign gaddr = norm_gaddr[6:0];

  // ============================================================ 主状态机
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      st <= S_IDLE; busy <= 1'b0; done <= 1'b0;
      token_valid <= 1'b0; token_out <= 9'd0;
      perf_cycle <= 32'd0; perf_wbytes <= 32'd0; perf_macs <= 32'd0;
      pos0 <= 8'd0; nt <= 7'd0; layer <= 2'd0; gen_cnt <= 8'd0;
      tok_cur <= 9'd0; best_n <= 9'd0; seq <= Q_EMB; sel <= 4'd0;
      c_araddr <= '0; c_wraddr <= '0; c_wrdata <= '0; c_wrsel <= '0;
      c_wr_en <= 1'b0; c_waddr <= '0;
      ei <= '0; ew <= '0; etok <= '0; ewr <= '0;
      rm <= '0; rw <= '0; xw <= '0; res_yb <= '0; res_sh <= '0;
      um <= '0; uw <= '0; si <= '0; hw <= '0; gw <= '0; resw <= '0; idx_r <= '0;
      a_head <= '0; a_r <= '0; a_j <= '0; qi <= '0; mx <= -8'sd128; fill <= -8'sd127;
      q0 <= '0; q1 <= '0; k0 <= '0; pword <= '0; v0 <= '0; v1 <= '0; pw <= '0;
      k_rd <= '0; v_lin <= '0; p_next <= '0; v_c <= '0; tag_d1 <= '0; tag_d2 <= '0;
      avp_a <= '0; avp_b <= '0;
      mk <= '0; mn <= '0; macc <= '0; mb <= -32'sd1;
      z_sum <= '0; r_thr <= '0; cum <= '0; sidx <= '0; lfsr <= 32'hA5C3_5A3C;
      lg_we <= 1'b0; lg_addr <= '0; lg_data <= '0;
      for (int b = 0; b < 16; b++) begin acc[b] <= '0; xl[b] <= '0; end
      g_nt <= '0; g_nrows <= '0; g_klen <= '0; g_wbase <= '0; g_trow <= '0;
      g_abase <= '0; g_ybase <= '0; g_ystride <= '0; g_sh <= '0;
      n_nt <= '0; n_base <= '0; n_stride <= '0; n_gam <= '0;
      m_rows <= '0; m_stride <= '0; m_base <= '0;
      r_nt <= '0; r_pos0 <= '0; r_qbase <= '0; r_kbase <= '0; gch <= 2'd0;
      cp_src <= '0; cp_dst <= '0; cp_nt <= '0; cm <= '0; cw <= '0;
    end else begin
      c_wr_en <= 1'b0;
      lg_we   <= 1'b0;
      token_valid <= 1'b0;
      done <= 1'b0;
      if (busy) perf_cycle <= perf_cycle + 32'd1;

      case (st)
        // ---------------------------------------------------- 启动
        S_IDLE: begin
          if (start) begin
            busy <= 1'b1;
            perf_cycle <= 32'd0; perf_wbytes <= 32'd0; perf_macs <= 32'd0;
            pos0 <= 8'd0; nt <= n_prompt; layer <= 2'd0; gen_cnt <= 8'd0;
            tok_cur <= 9'd0; best_n <= 9'd0; seq <= Q_EMB; sel <= 4'd0;
            lfsr <= 32'hA5C3_5A3C;
            st <= S_DISP;
          end
        end

        // ---------------------------------------------------- 步骤分发
        S_DISP: begin
          case (seq)
            Q_EMB:  begin sel <= 4'd5; ei <= '0; ew <= '0; st <= S_E0; end
            Q_CP1:  begin sel <= 4'd5; cp_src <= xb15; cp_dst <= GB;
                          cp_nt <= nt; cm <= '0; cw <= '0; st <= S_C0; end
            Q_CP2:  begin sel <= 4'd5; cp_src <= xb15; cp_dst <= QB;
                          cp_nt <= nt; cm <= '0; cw <= '0; st <= S_C0; end
            Q_CPL:  begin sel <= 4'd5; cp_src <= xlast; cp_dst <= QB;
                          cp_nt <= 7'd1; cm <= '0; cw <= '0; st <= S_C0; end
            Q_N1, Q_N2, Q_LN: begin sel <= 4'd2; st <= S_L_NORM; end
            Q_WQ, Q_WK, Q_WV, Q_WO, Q_DOWN:
                    begin sel <= 4'd1; st <= S_L_GEMM; end
            Q_GATE, Q_UP: begin sel <= 4'd1; gch <= 2'd0; st <= S_L_GEMM; end
            Q_ROPE: begin sel <= 4'd4; st <= S_L_ROPE; end
            Q_ATT:  begin sel <= 4'd5; a_head <= '0; st <= S_A_H; end
            Q_R1:   begin sel <= 4'd5; res_yb <= HB; res_sh <= sh_add;
                          rm <= '0; rw <= '0; st <= S_R0; end
            Q_R2:   begin sel <= 4'd5; res_yb <= QB; res_sh <= sh_add;
                          rm <= '0; rw <= '0; st <= S_R0; end
            Q_SILU: begin sel <= 4'd5; um <= '0; uw <= '0; st <= S_U0; end
            Q_LM:   begin sel <= 4'd5; mk <= '0; mn <= '0; macc <= '0;
                          mb <= -32'sd1; best_n <= '0; st <= S_M0; end
            default: st <= S_FIN;
          endcase
        end

        // ---------------------------------------------------- 登记 gemm 作业
        S_L_GEMM: begin
          g_nt <= nt;
          case (seq)
            Q_WQ: begin
              g_nrows <= 9'd128; g_klen <= 10'd128; g_wbase <= wb_wq;
              g_trow <= trow_wq;
              g_abase <= GB[13:0] + NGO;      // 读 norm1 的输出（G 区暂存）
              g_ybase <= qb15[13:0];
              g_ystride <= 6'd16; g_sh <= sh_wq;
              perf_macs <= perf_macs + nt * 128 * 128;
              perf_wbytes <= perf_wbytes + 128 * 128;     // int8：128 行 x 128 B
            end
            Q_WK: begin
              g_nrows <= 9'd32; g_klen <= 10'd128; g_wbase <= wb_wk;
              g_trow <= trow_wk;
              g_abase <= GB[13:0] + NGO;
              g_ybase <= kb15[13:0];
              g_ystride <= 6'd4; g_sh <= sh_wk;
              perf_macs <= perf_macs + nt * 32 * 128;
              perf_wbytes <= perf_wbytes + 32 * 128;
            end
            Q_WV: begin
              g_nrows <= 9'd32; g_klen <= 10'd128; g_wbase <= wb_wv;
              g_trow <= trow_wv;
              g_abase <= GB[13:0] + NGO;
              g_ybase <= vb15[13:0];
              g_ystride <= 6'd4; g_sh <= sh_wv;
              perf_macs <= perf_macs + nt * 32 * 128;
              perf_wbytes <= perf_wbytes + 32 * 128;
            end
            Q_WO: begin
              g_nrows <= 9'd128; g_klen <= 10'd128; g_wbase <= wb_wo;
              g_trow <= trow_wo;
              g_abase <= qb15[13:0]; g_ybase <= HB[13:0];   // 暂存（相对 token 0）
              g_ystride <= 6'd16; g_sh <= sh_wo;
              perf_macs <= perf_macs + nt * 128 * 128;
              perf_wbytes <= perf_wbytes + 128 * 128;     // int8：128 行 x 128 B
            end
            Q_GATE: begin
              g_nrows <= g_nrows_ch; g_klen <= 10'd128; g_wbase <= wb_gate_ch;
              g_trow <= trow_gate;
              g_abase <= QB[13:0] + NQO;      // 读 norm2 的输出（Q 区暂存）
              g_ybase <= hb_ch[13:0];
              g_ystride <= FW[5:0]; g_sh <= sh_gate;
              perf_macs <= perf_macs + nt * g_nrows_ch * 128;
              perf_wbytes <= perf_wbytes + g_nrows_ch * 128;
            end
            Q_UP: begin
              g_nrows <= g_nrows_ch; g_klen <= 10'd128; g_wbase <= wb_up_ch;
              g_trow <= trow_up;
              g_abase <= QB[13:0] + NQO;
              g_ybase <= gb_ch[13:0];
              g_ystride <= FW[5:0]; g_sh <= sh_up;
              perf_macs <= perf_macs + nt * g_nrows_ch * 128;
              perf_wbytes <= perf_wbytes + g_nrows_ch * 128;
            end
            Q_DOWN: begin
              g_nrows <= 9'd128; g_klen <= FFN[9:0]; g_wbase <= wb_dn;
              g_trow <= trow_dn;
              g_abase <= hb15[13:0]; g_ybase <= QB[13:0] + NQO;  // 暂存（相对）
              g_ystride <= 6'd16; g_sh <= sh_dn;
              perf_macs <= perf_macs + nt * 128 * FFN;
              perf_wbytes <= perf_wbytes + 128 * FFN;     // int8：128 行 x FFN 字节
            end
            default: ;
          endcase
          st <= S_L_GO;
        end

        // ---------------------------------------------------- 登记 norm 作业
        S_L_NORM: begin
          n_stride <= 6'd16;
          n_nt <= nt;
          if (seq == Q_LN) begin
            n_base <= QB[13:0] + NQO;          // 末层 norm 只算末位 token → Q 暂存
            n_gam  <= {9'd0, BG_LAST2};       // 末层（layer=NLAYER-1）的 g2 行基址
            n_nt   <= 7'd1;
          end else if (seq == Q_N1) begin
            n_base <= GB[13:0] + NGO;          // norm1 → G 区暂存（不覆盖 X）
            n_gam  <= wb_g1;
          end else begin
            n_base <= QB[13:0] + NQO;          // norm2 → Q 区暂存
            n_gam  <= wb_g2;                   // FIX: 曾误用 wb_g1（g2 norm 用了 g1 的 γ）
          end
          perf_macs   <= perf_macs + nt * 128;
          perf_wbytes <= perf_wbytes + 128;
          st <= S_L_GO;
        end

        // ---------------------------------------------------- 登记 rope 作业
        S_L_ROPE: begin
          r_nt <= nt; r_pos0 <= pos0;
          r_qbase <= qb15[13:0]; r_kbase <= kb15[13:0];
          st <= S_L_GO;
        end

        // ---------------------------------------------------- start 脉冲拍
        S_L_GO: st <= S_WAIT;

        // ---------------------------------------------------- 等 done
        S_WAIT: begin
          case (sel)
            4'd1: if (g_done) st <= S_NEXT;
            4'd2: if (n_done) st <= S_NEXT;
            4'd4: if (r_done) st <= S_NEXT;
            default: st <= S_NEXT;
          endcase
        end

        // ---------------------------------------------------- 步骤推进
        S_NEXT: begin
          if ((seq == Q_GATE || seq == Q_UP) && gch != NCHM1[1:0]) begin
            gch <= gch + 1'b1;                 // 同一组件的下一块（128 行/块，末块 RLAST 行）
            st  <= S_L_GEMM;
          end else begin
            case (seq)
            Q_EMB:  seq <= Q_CP1;
            Q_CP1:  seq <= Q_N1;
            Q_N1:   seq <= Q_WQ;
            Q_WQ:   seq <= Q_WK;
            Q_WK:   seq <= Q_WV;
            Q_WV:   seq <= Q_ROPE;
            Q_ROPE: seq <= Q_ATT;
            Q_WO:   seq <= Q_R1;
            Q_R1:   seq <= Q_CP2;
            Q_CP2:  seq <= Q_N2;
            Q_N2:   seq <= Q_GATE;
            Q_GATE: seq <= Q_UP;
            Q_UP:   seq <= Q_SILU;
            Q_SILU: seq <= Q_DOWN;
            Q_DOWN: seq <= Q_R2;
            Q_R2:   if (layer != LAST_LAYER) begin
                      layer <= layer + 2'd1; seq <= Q_CP1;   // 下一层：norm1 吃残差 X
                    end else seq <= Q_CPL;                    // 末层：末位 token 的末层 Norm
            Q_CPL:  seq <= Q_LN;
            Q_LN:   seq <= Q_LM;
            default: seq <= Q_EMB;
          endcase
            st <= S_DISP;
          end
        end

        // ---------------------------------------------------- 整块拷贝（X → scratch）
        S_C0: begin
          if (cm == cp_nt) st <= S_NEXT;
          else begin
            c_araddr <= cp_src + ({8'b0, cm} * 15'd16) + {12'b0, cw};
            st <= S_C1;
          end
        end
        S_C1: st <= S_C2;
        S_C2: begin
          c_wraddr <= cp_dst + ({8'b0, cm} * 15'd16) + {12'b0, cw};
          c_wrdata <= ardata; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
          if (cw == 6'd15) begin cw <= '0; cm <= cm + 1'b1; end
          else cw <= cw + 1'b1;
          st <= S_C0;
        end

        // ---------------------------------------------------- 嵌入载入
        // v28 64-bit 权重口：emb 是 int8，一行 128 维 = 16 个 64-bit 字；1 拍读 1 个 64-bit 字
        // = 8 个 int8，直接写入 X（X 是 64-bit 字，16 字/token）。2 拍/字（发地址 + 收数据）。
        S_E0: begin
          if (ei == nt) st <= S_NEXT;
          else begin paddr <= ei; st <= S_E1; end
        end
        S_E1: begin
          // v21 BPE：token 9-bit（pdata/tok_cur 均 9-bit），prompt 阶段不再截断低 8 位。
          // v28：emb 行 = AEW + etok*16 个 64-bit 字：etok 最大 511 → 511*16+15 = 8191 字，不越界。
          etok <= (gen_cnt == 0) ? pdata : tok_cur;
          // 采样种子混入 prompt token（仅 prefill 阶段），不同 prompt 得到不同随机序列
          if (gen_cnt == 8'd0) lfsr <= lfsr ^ {23'd0, pdata};
          ew   <= '0;
          c_waddr <= AEW + (((gen_cnt == 8'd0) ? pdata : tok_cur) * 16'd16);  // 行首 64-bit 字
          st   <= S_E2;
        end
        S_E2: st <= S_E3;                                               // 等 wdata（c_waddr→wdata 2 拍）
        S_E3: begin
          c_wraddr <= xb15 + (ei * 15'd16) + {8'b0, ew};
          c_wrdata <= wdata; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;         // 64-bit 字 = 8 个 int8
          if (ew == 7'd15) begin ew <= '0; ei <= ei + 1'b1; st <= S_E0; end
          else begin
            ew <= ew + 1'b1;
            c_waddr <= AEW + (etok * 16'd16) + {8'b0, ew} + 16'd1;      // 下一个 64-bit 字
            st <= S_E2;
          end
        end

        // ---------------------------------------------------- 残差
        S_R0: begin
          if (rm == nt) st <= S_NEXT;
          else begin
            c_araddr <= xb15 + ({8'b0, rm} * 15'd16) + {8'b0, rw};
            st <= S_R1;
          end
        end
        S_R1: begin
          c_araddr <= res_yb + ({8'b0, rm} * 15'd16) + {8'b0, rw};
          st <= S_R2;
        end
        S_R2: begin xw <= ardata; st <= S_R3; end
        S_R3: begin
          c_wraddr <= xb15 + ({8'b0, rm} * 15'd16) + {8'b0, rw};
          c_wrdata <= res_w; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
          if (rw == 6'd15) begin rw <= '0; rm <= rm + 1'b1; end
          else rw <= rw + 1'b1;
          st <= S_R0;
        end

        // ---------------------------------------------------- SwiGLU
        // v30-pipe：silu ROM 是 1 拍寄存输出，地址是 silu_idx 的组合函数。
        //   U3 时 si=0：silu_addr 已指向字节 0 的 8 位 LUT 组，同时锁存 idx_r=字节0；
        //   U4 循环 si=1..8：本拍 silu_data 对应字节 si-1（上一拍地址），算 resw[si-1]；
        //   同时（si<=7）把下一字节 si 的 idx_r 锁存，供下一拍用。1 字节/拍。
        //   每字 U0,U1,U2,U3,U6 + U4×8 = 13 拍（原 21）。
        S_U0: begin
          if (um == nt) st <= S_NEXT;
          else begin
            c_araddr <= hb15 + ({7'b0, um} * FW[14:0]) + {8'b0, uw};
            si <= '0;
            st <= S_U1;
          end
        end
        S_U1: begin
            c_araddr <= gb15 + ({7'b0, um} * FW[14:0]) + {8'b0, uw};
          st <= S_U2;
        end
        S_U2: begin hw <= ardata; st <= S_U3; end
        S_U3: begin
          gw    <= ardata;             // G 字到
          idx_r <= silu_idx;           // 字节 0 的完整 silu_idx（silu_addr 已按字节 0 发）
          si    <= 4'd1;
          st    <= S_U4;
        end
        S_U4: begin
          resw[silu_sb*8 +: 8] <= f_sat8(f_rsh(
              int'($signed(silu_data[(idx_r[2:0])*8 +: 8])) *
              int'($signed(gw[silu_sb*8 +: 8])), 7));
          if (si != 4'd8) idx_r <= silu_idx;   // 预取下一字节（si=1..7 → 字节 1..7）
          si <= si + 1'b1;
          st <= (si == 4'd8) ? S_U6 : S_U4;
        end
        S_U6: begin
            c_wraddr <= hb15 + ({7'b0, um} * FW[14:0]) + {8'b0, uw};
          c_wrdata <= resw; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
            if (uw == (FW[5:0] - 6'd1)) begin uw <= '0; um <= um + 1'b1; end
          else uw <= uw + 1'b1;
          st <= S_U0;
        end

        // ---------------------------------------------------- 注意力：分数
        S_A_H: begin a_r <= '0; st <= S_A_ROW; end
        S_A_ROW: begin
          if (a_r == nt) st <= S_A_SM0;
          else begin
            qi <= pos0 + {1'b0, a_r};
            a_j <= '0; mx <= -8'sd128;
            st <= S_A_Q0;
          end
        end
        S_A_Q0: begin
          c_araddr <= prow_q + {11'b0, a_head, 1'b0};
          st <= S_A_Q1;
        end
        S_A_Q1: begin
          c_araddr <= prow_q + {11'b0, a_head, 1'b0} + 15'd1;
          k_rd <= 9'd0;
          st <= S_A_Q2;
        end
        // v30-pipe 分数流水：Q2 起每拍发一个 K 字（字 0..2N-1），数据 2 拍后到。
        //   Q2/Q3：收 q0/q1，同时发出 K 字 0/1；K3(m)：收 key m 的 w0 → prd_a；
        //   同时求和 key m-1（用上一轮 prd_a/prd_b）写分数 + 更新 mx；
        //   K4(m)：收 key m 的 w1 → prd_b；末 key（a_j==qi）后进 K0 做最后一次求和。
        //   每 key 2 拍（读口下限）；N=12 时 4+24+1=29 拍（原 4+5N=64）。
        S_A_Q2: begin
          q0 <= ardata;
          c_araddr <= kaddr;            // k_rd=0：key0 w0
          k_rd <= 9'd1;
          st <= S_A_Q3;
        end
        S_A_Q3: begin
          q1 <= ardata;
          c_araddr <= kaddr;            // k_rd=1：key0 w1
          k_rd <= 9'd2;
          a_j <= '0;
          st <= S_A_K3;
        end
        S_A_K3: begin
          // 收 key a_j 的 w0；若 a_j!=0，同一拍求和 key a_j-1 并写回分数
          for (int i = 0; i < 8; i++)
            prd_a[i] <= $signed(q0[i*8 +: 8]) * $signed(ardata[i*8 +: 8]);
          if (a_j != 7'd0) begin
            c_wraddr <= prow_p + {11'b0, sk[6:3]};
            c_wrdata <= {8{sc_val}};
            c_wrsel  <= 8'd1 << sk[2:0];
            c_wr_en  <= 1'b1;
            if (sc_val > mx) mx <= sc_val;
          end
          if (k_rd <= k_last) begin c_araddr <= kaddr; k_rd <= k_rd + 1'b1; end
          st <= S_A_K4;
        end
        S_A_K4: begin
          // 收 key a_j 的 w1 → prd_b；末 key 的 w1 到 → 进 K0 求和
          for (int i = 0; i < 8; i++)
            prd_b[i] <= $signed(q1[i*8 +: 8]) * $signed(ardata[i*8 +: 8]);
          if (k_rd <= k_last) begin c_araddr <= kaddr; k_rd <= k_rd + 1'b1; end
          if (a_j == {1'b0, qi}) st <= S_A_K0;
          else begin a_j <= a_j + 1'b1; st <= S_A_K3; end
        end
        S_A_K0: begin
          // 级 2：末 key 的加法树 + rs(·,2) + sat8 → 写分数 / 更新行内 max
          c_wraddr <= prow_p + {11'b0, a_j[6:3]};
          c_wrdata <= {8{sc_val}};
          c_wrsel  <= 8'd1 << a_j[2:0];
          c_wr_en  <= 1'b1;
          if (sc_val > mx) mx <= sc_val;
          st <= S_A_PT;
        end
        S_A_PT: begin
          fill <= 8'sd77;              // 未用 lane：d = m-s = 100-77 = 23 → e=0
          pw   <= 5'd1;
          c_araddr <= prow_p;          // 先读字 0（每拍发下一个字地址）
          st   <= S_A_PT0;
        end
        S_A_PT0: begin
          // 流水：pw=1..15 发读字 pw；pw=2..17 写回字 pt_wi=pw-2（ardata 此时正是该字）。
          // 读口比写口早 2 拍 → 读到的始终是旧分数（写回在 1 拍后才提交）。
          if (pw <= 5'd15) c_araddr <= prow_p + {11'b0, pw[3:0]};
          if (pw <= 5'd16) begin
            c_wraddr <= prow_p + {11'b0, pt_wi};
            c_wrdata <= pat_w; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
          end
          if (pw == 5'd17) begin a_r <= a_r + 1'b1; st <= S_A_ROW; end
          else pw <= pw + 1'b1;
        end
        S_A_PT1: st <= S_A_PT2;
        S_A_PT2: begin
          c_wraddr <= prow_p + {11'b0, pw[3:0]};
          c_wrdata <= pat_w; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
          pw <= pw + 1'b1; st <= S_A_PT0;                    // 整行重写（平移 + 填洞）
        end

        // ---------------------------------------------------- 注意力：softmax
        S_A_SM0: begin
          m_rows   <= {1'b0, nt};
          m_stride <= 6'd16;
          m_base   <= pb15[13:0];
          sel      <= 4'd3;
          st       <= S_A_SM1;
        end
        S_A_SM1: st <= S_A_SM2;                              // start 脉冲拍
        S_A_SM2: begin
          if (m_done) begin a_r <= '0; sel <= 4'd5; st <= S_A_VROW; end
        end

        // ---------------------------------------------------- 注意力：AV
        // v30-pipe：单循环流水。VROW 先发 P 组 0；V0 每拍按需发 P 组（每 8 key 1 字）或
        //   下一个 V 字（每 key 2 字：w0→v0/acc[8..15]、w1→acc[0..7]/v1），读延迟 2 拍
        //   用 tag_d1/tag_d2 对齐 ardata；末 key 的 w1 的 acc[8..15] 在 VW0 补齐（同拍写 avw0）。
        //   乘加操作数全部来自寄存器（v0/v1 × avp_a/avp_b），与基线 V3/V4 同结构。
        //   每行 2N+G+4 拍（N=12,G=2 → 30 拍；原 1+3G+5N+2=69）。
        S_A_VROW: begin
          if (a_r == nt) st <= S_A_NEXT;
          else begin
            qi <= pos0 + {1'b0, a_r};
            a_j <= '0;
            c_araddr <= prow_p_nx;          // 发 P 组 0
            p_next <= 9'd1;
            v_lin  <= 9'd0;
            v_c    <= 9'd0;
            tag_d1 <= 11'b1_1_000000000;
            tag_d2 <= 11'd0;
            avp_a  <= '0; avp_b <= '0;
            for (int b = 0; b < 16; b++) acc[b] <= '0;
            st <= S_A_V0;
          end
        end
        S_A_V0: begin
          // ---- 发地址（每拍至多 1 个字：P 组或 V 字）
          if (v_need_p) begin
            c_araddr <= prow_p + {11'b0, p_next[3:0]};
            p_next   <= p_next + 1'b1;
          end else if (v_iss_v) begin
            c_araddr <= vaddr;
            v_lin    <= v_lin + 1'b1;
          end
          tag_d1 <= tag0;
          tag_d2 <= tag_d1;
          // ---- 收数据（tag_d2 对应本拍 ardata）
          if (tag_d2[10]) begin
            if (tag_d2[9]) begin
              pword <= ardata;
            end else begin
              if (!tag_d2[0]) begin
                // w0：收 v0；并用上一 key 的 w1（v1）与 avp_b 完成 acc[8..15]
                v0    <= ardata;
                avp_a <= pword[tag_d2[3:1]*8 +: 8];
                if (tag_d2[8:1] != 8'd0)
                  for (int b = 0; b < 8; b++)
                    acc[b+8] <= acc[b+8] + int'($signed(avp_b)) * int'($signed(v1[b*8 +: 8]));
              end else begin
                // w1：用 avp_a × v0 完成本 key 的 acc[0..7]；收 v1 供下一拍 acc[8..15]
                for (int b = 0; b < 8; b++)
                  acc[b] <= acc[b] + int'($signed(avp_a)) * int'($signed(v0[b*8 +: 8]));
                v1    <= ardata;
                avp_b <= avp_a;
              end
              v_c <= v_c + 1'b1;
              if (v_c == v_last_n - 9'd1) st <= S_A_VW0;
            end
          end
        end
        S_A_VW0: begin
          c_wraddr <= prow_q + {11'b0, a_head, 1'b0};
          c_wrdata <= avw0; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
          // 末 key 的 w1 仍留在 v1/avp_b：同拍补齐 acc[8..15]（下一拍 VW1 写 avw1）
          for (int b = 8; b < 16; b++)
            acc[b] <= acc[b] + int'($signed(avp_b)) * int'($signed(v1[(b-8)*8 +: 8]));
          st <= S_A_VW1;
        end
        S_A_VW1: begin
          c_wraddr <= prow_q + {11'b0, a_head, 1'b0} + 15'd1;
          c_wrdata <= avw1; c_wrsel <= 8'hFF; c_wr_en <= 1'b1;
          a_r <= a_r + 1'b1;
          st  <= S_A_VROW;
        end
        S_A_NEXT: begin
          if (a_head == 3'd7) begin
            a_head <= '0;
            seq    <= Q_WO;
            st     <= S_DISP;          // 回到分发，让 Q_WO 真正发一次 gemm
          end else begin
            a_head <= a_head + 1'b1;
            st <= S_A_H;
          end
        end

        // ---------------------------------------------------- LM Head
        // logits[n] = X_last · emb[n]：emb 是 int8，一行 128 维 = 16 个 64-bit 切片。
        // v28：每切片 1 拍（S_M4 算 8 个乘积寄存），下一拍（下一 S_M4 或 S_M4B）msum 求和并累加；
        //   每行 = S_M3(1) + 16×S_M4 + S_M4B(1) = 18 拍（首行 +S_M2 共 19 拍；旧 v25 = 34 拍/行）。
        S_M0: begin
          if (mk == 7'd16) begin mn <= '0; macc <= '0; mb <= -32'sd1;
                                   best_n <= '0; st <= S_M2; end
          else begin c_araddr <= QB + NQO + {8'b0, mk}; st <= S_M1; end
        end
        S_M1: st <= S_M1B;
        S_M1B: begin xl[mk] <= ardata; mk <= mk + 1'b1; st <= S_M0; end
        //   地址时序（c_waddr→wdata 2 拍）：S_M2 发 slice0、S_M3 发 slice1，S_M4(mk) 发 slice mk+2；
        //   mk=15 时发下一行 slice0（= base+16，行间连续）；S_M4B 发下一行 slice1。
        S_M2: begin
          if (mn == 10'd512) begin
            if (sample_en) begin z_sum <= 32'd0; sidx <= 9'd0; st <= S_Z0; end
            else st <= S_FIN;
          end else begin
            mk <= '0; macc <= '0;
            for (int i = 0; i < 8; i++) mp[i] <= '0;
            c_waddr <= AEW + (mn * 16'd16);                 // 行首 slice0
            st <= S_M3;
          end
        end
        S_M3: begin
          mk <= '0; macc <= '0;
          for (int i = 0; i < 8; i++) mp[i] <= '0;
          c_waddr <= AEW + (mn * 16'd16) + 16'd1;           // 行首 slice1
          st <= S_M4;
        end
        S_M4: begin
          // 切片 mk：8 个乘积寄存；累加上一切片（已寄存的 mp）的 msum；发 slice mk+2
          for (int i = 0; i < 8; i++)
            mp[i] <= $signed(xl[mk[3:0]][i*8 +: 8]) * $signed(wdata[i*8 +: 8]);
          macc <= macc + msum;
          mk <= mk + 1'b1;
          if (mk == 7'd15) begin c_waddr <= AEW + (mn * 16'd16) + 16'd16; st <= S_M4B; end
          else c_waddr <= AEW + (mn * 16'd16) + {9'b0, mk[6:0]} + 16'd2;
        end
        S_M4B: begin
          // 收尾：la = 累加和 + 切片 15 的 msum；写 logits / PB / argmax / perf；行间预置下一行 slice1
          automatic logic signed [31:0] la = macc + msum;
          lg_addr <= mn[8:0];
          lg_data <= la;
          lg_we   <= 1'b1;
          // 采样模式：把 512 个 logit（int32）存 PB[0..511]；贪心模式不写，行为逐位不变
          if (sample_en) begin
            c_wraddr <= PB + {6'b0, mn[8:0]};
            c_wrdata <= {32'd0, la};
            c_wrsel  <= 8'hFF;
            c_wr_en  <= 1'b1;
          end
          if (la > mb) begin mb <= la; best_n <= mn[8:0]; end
          perf_macs   <= perf_macs + 32'd128;
          perf_wbytes <= perf_wbytes + 32'd128;     // 128 个 int8 = 128 字节
          mn <= mn + 10'd1;
          if (mn == 10'd511) begin macc <= '0; for (int i = 0; i < 8; i++) mp[i] <= '0; st <= S_M2; end  // mn→512
          else begin
            macc <= '0;
            for (int i = 0; i < 8; i++) mp[i] <= '0;
            mk <= '0;
            c_waddr <= AEW + ((mn + 10'd1) * 16'd16) + 16'd1;   // 下一行 slice1
            st <= S_M4;
          end
        end

        // ---------------------------------------------------- 采样（CTRL[2]=1）
        // 复用 softmax 的 exp LUT：e = EXP_LUT[clamp((mb-logit)>>(T2?1:0),0,31)]
        // （EXP_LUT[d]=round(128*exp(-d/4))，T=2 等价于 exp(-d/8) 的粗粒度温度）。
        // 先求 Z=Σe，再取 r=(lfsr[23:12]*Z)>>12 ∈ [0,Z)，扫 logit 累计到 >r 的 token。
        // 温度标定（v18）：exp(-d/4) 且 d=(mb-logit)>>shift → 有效 scale=4*2^shift。
        // 模型 logit std≈35000（训练固定温度口径 lscale≈34250），直接 shift=13
        // （scale≈32768≈1×T）时分布极平（top1≈0.17，10% 质量落在未训练的 256..511
        // token 上）→ 采样=乱码。实测 shift=11（≈0.23×T）可读且不循环，shift=12
        // （≈0.47×T）更发散但仍可读；shift=13 起发散成乱码。故 T=1→shift 11，T=2→shift 12。
        S_Z0: begin c_araddr <= PB + {6'b0, sidx}; st <= S_Z1; end
        S_Z1: st <= S_Z2;
        S_Z2: begin
          automatic logic signed [31:0] dd32 = mb - $signed(ardata);
          automatic logic signed [31:0] d2   = sample_t2 ? (dd32 >>> 12) : (dd32 >>> 11);
          automatic int dd = (d2 < 0) ? 0 : ((d2 > 31) ? 31 : int'(d2));
          automatic logic [7:0] ee = f_expv(dd);
          z_sum <= z_sum + {24'd0, ee};
          if (sidx == 9'd511) st <= S_S0;
          else begin
            sidx <= sidx + 9'd1;
            c_araddr <= PB + {6'b0, sidx} + 15'd1;
            st <= S_Z1;
          end
        end
        S_S0: begin
          r_thr    <= (z_sum * {20'd0, lfsr[23:12]}) >> 12;
          lfsr     <= lfsr_next;
          cum      <= 32'd0;
          sidx     <= 9'd0;
          c_araddr <= PB;
          st <= S_S1;
        end
        S_S1: st <= S_S2;
        S_S2: begin
          automatic logic signed [31:0] dd32 = mb - $signed(ardata);
          automatic logic signed [31:0] d2   = sample_t2 ? (dd32 >>> 12) : (dd32 >>> 11);
          automatic int dd = (d2 < 0) ? 0 : ((d2 > 31) ? 31 : int'(d2));
          automatic logic [7:0] ee = f_expv(dd);
          automatic logic [31:0] cc = cum + {24'd0, ee};
          cum <= cc;
          if (cc > r_thr) begin best_n <= sidx; st <= S_FIN; end
          else if (sidx == 9'd511) begin best_n <= 9'd511; st <= S_FIN; end
          else begin
            sidx <= sidx + 9'd1;
            c_araddr <= PB + {6'b0, sidx} + 15'd1;
            st <= S_S1;
          end
        end

        // ---------------------------------------------------- 收尾 / 生成循环
        S_FIN: begin
          // v32：上游 FIFO 满（tok_ready=0）时停在本状态等，不再静默丢 token
          if (tok_ready) begin
            token_out   <= best_n;
            token_valid <= 1'b1;
            if (gen_cnt + 8'd1 >= n_gen) st <= S_DONE;
            else begin
              pos0    <= pos0 + {1'b0, nt};
              nt      <= 7'd1;
              layer   <= 2'd0;
              tok_cur <= best_n;
              gen_cnt <= gen_cnt + 8'd1;
              seq     <= Q_EMB;
              st      <= S_DISP;
            end
          end
        end
        S_DONE: begin
          busy <= 1'b0;
          done <= 1'b1;
          st   <= S_IDLE;
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
