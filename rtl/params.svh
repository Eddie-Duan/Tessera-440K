// Tessera-440K 量化参数 —— 由 tools/tessera/quantize.py 自动生成，勿手改
`ifndef TESS_PARAMS_SVH
`define TESS_PARAMS_SVH
// 训练权重 trained.npz, 标定 prompt='calib_long_128: natural-text 128-token window (train corpus bytes [100000:100128])' (128 token (calib_long_128)), 标定前向 8 趟
// 语义（有 per-channel 表时）：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))
// per-channel MUL：16-bit Q15 尾数（TESS_Q15=1）
// 语义（无表 / 兜底）：y_q = sat8(rs(y32, SH))；SH = max(0, bitlen(max|y32|) - 7)
// 残差：r = sat8(x + rs(y_q, SH_ADD))，加数就是上一步的 y_q

localparam int SH_WQ_L0      = 11;   // max|y32| = 209020
localparam int SH_WK_L0      = 11;   // max|y32| = 215688
localparam int SH_WV_L0      = 11;   // max|y32| = 231238
localparam int SH_WO_L0      = 11;   // max|y32| = 1387011
localparam int SH_GATE_L0    = 10;   // max|y32| = 108148
localparam int SH_UP_L0      = 10;   // max|y32| = 134841
localparam int SH_DOWN_L0    =  8;   // max|y32| = 64392
localparam int SH_WQ_L1      = 13;   // max|y32| = 793222
localparam int SH_WK_L1      = 11;   // max|y32| = 227287
localparam int SH_WV_L1      =  9;   // max|y32| = 46970
localparam int SH_WO_L1      = 10;   // max|y32| = 177063
localparam int SH_GATE_L1    = 11;   // max|y32| = 203168
localparam int SH_UP_L1      = 11;   // max|y32| = 194154
localparam int SH_DOWN_L1    =  5;   // max|y32| = 39769
localparam int SH_WQ_L2      = 12;   // max|y32| = 393868
localparam int SH_WK_L2      = 11;   // max|y32| = 209199
localparam int SH_WV_L2      = 10;   // max|y32| = 180026
localparam int SH_WO_L2      = 11;   // max|y32| = 318474
localparam int SH_GATE_L2    = 11;   // max|y32| = 335522
localparam int SH_UP_L2      = 11;   // max|y32| = 345549
localparam int SH_DOWN_L2    =  5;   // max|y32| = 54457
localparam int SH_WQ_L3      = 11;   // max|y32| = 347721
localparam int SH_WK_L3      = 12;   // max|y32| = 345518
localparam int SH_WV_L3      = 11;   // max|y32| = 146545
localparam int SH_WO_L3      =  9;   // max|y32| = 131848
localparam int SH_GATE_L3    = 12;   // max|y32| = 452883
localparam int SH_UP_L3      = 12;   // max|y32| = 554701
localparam int SH_DOWN_L3    =  6;   // max|y32| = 88138

localparam int SH_AV_L0      =  6;   // max|AV y32| = 16129
localparam int SH_AV_L1      =  6;   // max|AV y32| = 16129
localparam int SH_AV_L2      =  6;   // max|AV y32| = 16256
localparam int SH_AV_L3      =  6;   // max|AV y32| = 16129
localparam int SH_ADD_L0     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）
localparam int SH_ADD_L1     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）
localparam int SH_ADD_L2     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）
localparam int SH_ADD_L3     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）

// CONTRACT 2.9 的命名（与上面对应项等值）
localparam int SH_G_L0       = SH_GATE_L0;
localparam int SH_U_L0       = SH_UP_L0;
localparam int SH_DN_L0      = SH_DOWN_L0;
localparam int SH_G_L1       = SH_GATE_L1;
localparam int SH_U_L1       = SH_UP_L1;
localparam int SH_DN_L1      = SH_DOWN_L1;
localparam int SH_G_L2       = SH_GATE_L2;
localparam int SH_U_L2       = SH_UP_L2;
localparam int SH_DN_L2      = SH_DOWN_L2;
localparam int SH_G_L3       = SH_GATE_L3;
localparam int SH_U_L3       = SH_UP_L3;
localparam int SH_DN_L3      = SH_DOWN_L3;

// int8 平铺布局（docs/66 §2）：w.mem = 连续 int8 字节流（emb → L0... → L3.down），
// 每行 1 字节（1 个权重），行主序、无 padding；A_* = 字节偏移（w.mem 行号），
// AN_* = 32-bit 字偏移（= A_*/4，RTL 的 wbase 用这个；每字 4 个 int8 权重）。
// γ 8×128 不在 w.mem 里：mem/gamma.mem（1024 B）→ mem/hex/gram.mem（128×64-bit），
// gram[r*16+q]：r=0..7 → L0.g1,L0.g2,L1.g1,L1.g2,L2.g1,L2.g2,L3.g1,L3.g2；q=0..15 为行内第 q 个 64-bit 字。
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
localparam int A_L0_GATE   = 106496;   // 0x1A000  104x128 int8
localparam int AN_L0_GATE  =  26624;   // 0x06800  32-bit 字地址（4 权重/字）
localparam int A_L0_UP     = 119808;   // 0x1D400  104x128 int8
localparam int AN_L0_UP    =  29952;   // 0x07500  32-bit 字地址（4 权重/字）
localparam int A_L0_DOWN   = 133120;   // 0x20800  128x104 int8
localparam int AN_L0_DOWN  =  33280;   // 0x08200  32-bit 字地址（4 权重/字）
localparam int A_L1_WQ     = 146432;   // 0x23C00  128x128 int8
localparam int AN_L1_WQ    =  36608;   // 0x08F00  32-bit 字地址（4 权重/字）
localparam int A_L1_WK     = 162816;   // 0x27C00  32x128 int8
localparam int AN_L1_WK    =  40704;   // 0x09F00  32-bit 字地址（4 权重/字）
localparam int A_L1_WV     = 166912;   // 0x28C00  32x128 int8
localparam int AN_L1_WV    =  41728;   // 0x0A300  32-bit 字地址（4 权重/字）
localparam int A_L1_WO     = 171008;   // 0x29C00  128x128 int8
localparam int AN_L1_WO    =  42752;   // 0x0A700  32-bit 字地址（4 权重/字）
localparam int A_L1_GATE   = 187392;   // 0x2DC00  104x128 int8
localparam int AN_L1_GATE  =  46848;   // 0x0B700  32-bit 字地址（4 权重/字）
localparam int A_L1_UP     = 200704;   // 0x31000  104x128 int8
localparam int AN_L1_UP    =  50176;   // 0x0C400  32-bit 字地址（4 权重/字）
localparam int A_L1_DOWN   = 214016;   // 0x34400  128x104 int8
localparam int AN_L1_DOWN  =  53504;   // 0x0D100  32-bit 字地址（4 权重/字）
localparam int A_L2_WQ     = 227328;   // 0x37800  128x128 int8
localparam int AN_L2_WQ    =  56832;   // 0x0DE00  32-bit 字地址（4 权重/字）
localparam int A_L2_WK     = 243712;   // 0x3B800  32x128 int8
localparam int AN_L2_WK    =  60928;   // 0x0EE00  32-bit 字地址（4 权重/字）
localparam int A_L2_WV     = 247808;   // 0x3C800  32x128 int8
localparam int AN_L2_WV    =  61952;   // 0x0F200  32-bit 字地址（4 权重/字）
localparam int A_L2_WO     = 251904;   // 0x3D800  128x128 int8
localparam int AN_L2_WO    =  62976;   // 0x0F600  32-bit 字地址（4 权重/字）
localparam int A_L2_GATE   = 268288;   // 0x41800  104x128 int8
localparam int AN_L2_GATE  =  67072;   // 0x10600  32-bit 字地址（4 权重/字）
localparam int A_L2_UP     = 281600;   // 0x44C00  104x128 int8
localparam int AN_L2_UP    =  70400;   // 0x11300  32-bit 字地址（4 权重/字）
localparam int A_L2_DOWN   = 294912;   // 0x48000  128x104 int8
localparam int AN_L2_DOWN  =  73728;   // 0x12000  32-bit 字地址（4 权重/字）
localparam int A_L3_WQ     = 308224;   // 0x4B400  128x128 int8
localparam int AN_L3_WQ    =  77056;   // 0x12D00  32-bit 字地址（4 权重/字）
localparam int A_L3_WK     = 324608;   // 0x4F400  32x128 int8
localparam int AN_L3_WK    =  81152;   // 0x13D00  32-bit 字地址（4 权重/字）
localparam int A_L3_WV     = 328704;   // 0x50400  32x128 int8
localparam int AN_L3_WV    =  82176;   // 0x14100  32-bit 字地址（4 权重/字）
localparam int A_L3_WO     = 332800;   // 0x51400  128x128 int8
localparam int AN_L3_WO    =  83200;   // 0x14500  32-bit 字地址（4 权重/字）
localparam int A_L3_GATE   = 349184;   // 0x55400  104x128 int8
localparam int AN_L3_GATE  =  87296;   // 0x15500  32-bit 字地址（4 权重/字）
localparam int A_L3_UP     = 362496;   // 0x58800  104x128 int8
localparam int AN_L3_UP    =  90624;   // 0x16200  32-bit 字地址（4 权重/字）
localparam int A_L3_DOWN   = 375808;   // 0x5BC00  128x104 int8
localparam int AN_L3_DOWN  =  93952;   // 0x16F00  32-bit 字地址（4 权重/字）
localparam int A_TOTAL   = 393216;   // w.mem 行数（字节）= emb+linears
localparam int AN_TOTAL  = 98304;   // 32-bit 字数（= A_TOTAL/4）
localparam int G_TOTAL   = 1024;   // gamma.mem 行数（字节）= γ 8×128
localparam int GN_TOTAL  = 128;   // gram ROM 行数（64-bit 字）

// per-channel 重量化表的行基址（MUL/SH 两张表共用；表长 = 权重行数）
// y_q[n] = sat8(rs(y32[n] * MUL[T_<名> + n], 7 + SH[T_<名> + n]))
localparam int T_L0_WQ     =     0;   // +128 行
localparam int T_L0_WK     =   128;   // +32 行
localparam int T_L0_WV     =   160;   // +32 行
localparam int T_L0_WO     =   192;   // +128 行
localparam int T_L0_GATE   =   320;   // +104 行
localparam int T_L0_UP     =   424;   // +104 行
localparam int T_L0_DOWN   =   528;   // +128 行
localparam int T_L1_WQ     =   656;   // +128 行
localparam int T_L1_WK     =   784;   // +32 行
localparam int T_L1_WV     =   816;   // +32 行
localparam int T_L1_WO     =   848;   // +128 行
localparam int T_L1_GATE   =   976;   // +104 行
localparam int T_L1_UP     =  1080;   // +104 行
localparam int T_L1_DOWN   =  1184;   // +128 行
localparam int T_L2_WQ     =  1312;   // +128 行
localparam int T_L2_WK     =  1440;   // +32 行
localparam int T_L2_WV     =  1472;   // +32 行
localparam int T_L2_WO     =  1504;   // +128 行
localparam int T_L2_GATE   =  1632;   // +104 行
localparam int T_L2_UP     =  1736;   // +104 行
localparam int T_L2_DOWN   =  1840;   // +128 行
localparam int T_L3_WQ     =  1968;   // +128 行
localparam int T_L3_WK     =  2096;   // +32 行
localparam int T_L3_WV     =  2128;   // +32 行
localparam int T_L3_WO     =  2160;   // +128 行
localparam int T_L3_GATE   =  2288;   // +104 行
localparam int T_L3_UP     =  2392;   // +104 行
localparam int T_L3_DOWN   =  2496;   // +128 行
localparam int T_LM        =  2624;   // +512 行
localparam int T_TOTAL   = 3136;   // 表行数（MUL/SH 各这么多行；MUL 16-bit 时 hex 每行 4 hex）
// LM Head 不用 per-channel（logits 跨行必须可比，逐行缩放会改 argmax）；T_LM 那 512 行在表里恒为 (MUL=127, SH=0)，RTL 不消费。

`endif  // TESS_PARAMS_SVH
