// Tessera-440K 量化参数 —— 由 tools/tessera/quantize.py 自动生成，勿手改
`ifndef TESS_PARAMS_SVH
`define TESS_PARAMS_SVH
// 训练权重 trained.npz, 标定 prompt='tessera!' (BPE [80, 388, 96, 61, 3], 5 token), 标定前向 8 趟
// 语义（有 per-channel 表时）：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))
// 语义（无表 / 兜底）：y_q = sat8(rs(y32, SH))；SH = max(0, bitlen(max|y32|) - 7)
// 残差：r = sat8(x + rs(y_q, SH_ADD))，加数就是上一步的 y_q

localparam int SH_WQ_L0      = 10;   // max|y32| = 113774
localparam int SH_WK_L0      = 11;   // max|y32| = 139975
localparam int SH_WV_L0      = 10;   // max|y32| = 107648
localparam int SH_WO_L0      = 10;   // max|y32| = 328529
localparam int SH_GATE_L0    = 13;   // max|y32| = 1114770
localparam int SH_UP_L0      = 13;   // max|y32| = 1040155
localparam int SH_DOWN_L0    =  7;   // max|y32| = 582539
localparam int SH_WQ_L1      = 11;   // max|y32| = 255457
localparam int SH_WK_L1      = 12;   // max|y32| = 397768
localparam int SH_WV_L1      = 11;   // max|y32| = 203383
localparam int SH_WO_L1      = 10;   // max|y32| = 355503
localparam int SH_GATE_L1    = 13;   // max|y32| = 737746
localparam int SH_UP_L1      = 13;   // max|y32| = 726868
localparam int SH_DOWN_L1    = 11;   // max|y32| = 824491

localparam int SH_AV_L0      =  7;   // max|AV y32| = 16129
localparam int SH_AV_L1      =  7;   // max|AV y32| = 16256
localparam int SH_ADD_L0     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）
localparam int SH_ADD_L1     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）

// CONTRACT 2.9 的命名（与上面对应项等值）
localparam int SH_G_L0       = SH_GATE_L0;
localparam int SH_U_L0       = SH_UP_L0;
localparam int SH_DN_L0      = SH_DOWN_L0;
localparam int SH_G_L1       = SH_GATE_L1;
localparam int SH_U_L1       = SH_UP_L1;
localparam int SH_DN_L1      = SH_DOWN_L1;

// int8 平铺布局（docs/66 §2）：w.mem = 连续 int8 字节流（emb → L0... → L1.down），
// 每行 1 字节（1 个权重），行主序、无 padding；A_* = 字节偏移（w.mem 行号），
// AN_* = 32-bit 字偏移（= A_*/4，RTL 的 wbase 用这个；每字 4 个 int8 权重）。
// γ 4×128 不在 w.mem 里：mem/gamma.mem（512 B）→ mem/hex/gram.mem（64×64-bit），
// gram[r*16+q]：r=0..3 → L0.g1,L0.g2,L1.g1,L1.g2；q=0..15 为行内第 q 个 64-bit 字。
localparam int A_EMB       =      0;   // 0x00000  512x128 int8
localparam int AN_EMB      =      0;   // 0x00000  32-bit 字地址（4 权重/字）
localparam int A_L0_WQ     =  65536;   // 0x10000  128x128 int8
localparam int AN_L0_WQ    =  16384;   // 0x04000  32-bit 字地址（4 权重/字）
localparam int A_L0_WK     =  81920;   // 0x14000  32x128 int8
localparam int AN_L0_WK    =  20480;   // 0x05000  32-bit 字地址（4 权重/字）
localparam int A_L0_WV     =  86016;   // 0x15000  32x128 int8
localparam int AN_L0_WV    =  21504;   // 0x05400  32-bit 字地址（4 权重/字）
localparam int A_L0_WO     =  90112;   // 0x16000  128x128 int8
localparam int AN_L0_WO    =  22528;   // 0x05800  32-bit 字地址（4 权重/字）
localparam int A_L0_GATE   = 106496;   // 0x1A000  320x128 int8
localparam int AN_L0_GATE  =  26624;   // 0x06800  32-bit 字地址（4 权重/字）
localparam int A_L0_UP     = 147456;   // 0x24000  320x128 int8
localparam int AN_L0_UP    =  36864;   // 0x09000  32-bit 字地址（4 权重/字）
localparam int A_L0_DOWN   = 188416;   // 0x2E000  128x320 int8
localparam int AN_L0_DOWN  =  47104;   // 0x0B800  32-bit 字地址（4 权重/字）
localparam int A_L1_WQ     = 229376;   // 0x38000  128x128 int8
localparam int AN_L1_WQ    =  57344;   // 0x0E000  32-bit 字地址（4 权重/字）
localparam int A_L1_WK     = 245760;   // 0x3C000  32x128 int8
localparam int AN_L1_WK    =  61440;   // 0x0F000  32-bit 字地址（4 权重/字）
localparam int A_L1_WV     = 249856;   // 0x3D000  32x128 int8
localparam int AN_L1_WV    =  62464;   // 0x0F400  32-bit 字地址（4 权重/字）
localparam int A_L1_WO     = 253952;   // 0x3E000  128x128 int8
localparam int AN_L1_WO    =  63488;   // 0x0F800  32-bit 字地址（4 权重/字）
localparam int A_L1_GATE   = 270336;   // 0x42000  320x128 int8
localparam int AN_L1_GATE  =  67584;   // 0x10800  32-bit 字地址（4 权重/字）
localparam int A_L1_UP     = 311296;   // 0x4C000  320x128 int8
localparam int AN_L1_UP    =  77824;   // 0x13000  32-bit 字地址（4 权重/字）
localparam int A_L1_DOWN   = 352256;   // 0x56000  128x320 int8
localparam int AN_L1_DOWN  =  88064;   // 0x15800  32-bit 字地址（4 权重/字）
localparam int A_TOTAL   = 393216;   // w.mem 行数（字节）= emb+linears
localparam int AN_TOTAL  = 98304;   // 32-bit 字数（= A_TOTAL/4）
localparam int G_TOTAL   = 512;   // gamma.mem 行数（字节）= γ 4×128
localparam int GN_TOTAL  = 64;   // gram ROM 行数（64-bit 字）

// per-channel 重量化表的行基址（MUL/SH 两张表共用；表长 = 权重行数）
// y_q[n] = sat8(rs(y32[n] * MUL[T_<名> + n], 7 + SH[T_<名> + n]))
localparam int T_L0_WQ     =     0;   // +128 行
localparam int T_L0_WK     =   128;   // +32 行
localparam int T_L0_WV     =   160;   // +32 行
localparam int T_L0_WO     =   192;   // +128 行
localparam int T_L0_GATE   =   320;   // +320 行
localparam int T_L0_UP     =   640;   // +320 行
localparam int T_L0_DOWN   =   960;   // +128 行
localparam int T_L1_WQ     =  1088;   // +128 行
localparam int T_L1_WK     =  1216;   // +32 行
localparam int T_L1_WV     =  1248;   // +32 行
localparam int T_L1_WO     =  1280;   // +128 行
localparam int T_L1_GATE   =  1408;   // +320 行
localparam int T_L1_UP     =  1728;   // +320 行
localparam int T_L1_DOWN   =  2048;   // +128 行
localparam int T_LM        =  2176;   // +512 行
localparam int T_TOTAL   = 2688;   // 表行数（MUL/SH 各这么多字节）
// LM Head 不用 per-channel（logits 跨行必须可比，逐行缩放会改 argmax）；T_LM 那 512 行在表里恒为 (MUL=127, SH=0)，RTL 不消费。

`endif  // TESS_PARAMS_SVH
