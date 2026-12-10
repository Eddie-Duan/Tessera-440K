// Tessera-440K 量化参数 —— 由 tools/tessera/quantize.py 自动生成，勿手改
`ifndef TESS_PARAMS_SVH
`define TESS_PARAMS_SVH
// 训练权重 trained.npz, 标定 prompt=b'tessera!' (8 token), 标定前向 8 趟
// 语义（有 per-channel 表时）：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))
// 语义（无表 / 兜底）：y_q = sat8(rs(y32, SH))；SH = max(0, bitlen(max|y32|) - 7)
// 残差：r = sat8(x + rs(y_q, SH_ADD))，加数就是上一步的 y_q

localparam int SH_WQ_L0      =  7;   // max|y32| = 15432
localparam int SH_WK_L0      =  6;   // max|y32| = 7535
localparam int SH_WV_L0      =  6;   // max|y32| = 7612
localparam int SH_WO_L0      =  7;   // max|y32| = 13027
localparam int SH_GATE_L0    =  8;   // max|y32| = 33094
localparam int SH_UP_L0      =  8;   // max|y32| = 26583
localparam int SH_DOWN_L0    =  3;   // max|y32| = 16423
localparam int SH_WQ_L1      =  9;   // max|y32| = 39557
localparam int SH_WK_L1      =  9;   // max|y32| = 35481
localparam int SH_WV_L1      =  7;   // max|y32| = 13155
localparam int SH_WO_L1      =  6;   // max|y32| = 15525
localparam int SH_GATE_L1    =  9;   // max|y32| = 45589
localparam int SH_UP_L1      =  9;   // max|y32| = 42537
localparam int SH_DOWN_L1    =  5;   // max|y32| = 47294

localparam int SH_AV_L0      =  7;   // max|AV y32| = 16129
localparam int SH_AV_L1      =  7;   // max|AV y32| = 16129
localparam int SH_ADD_L0     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）
localparam int SH_ADD_L1     =  2;   // 公式值 0 + 残差分辨率修正 2（加数 max|y_q| = 127）

// CONTRACT 2.9 的命名（与上面对应项等值）
localparam int SH_G_L0       = SH_GATE_L0;
localparam int SH_U_L0       = SH_UP_L0;
localparam int SH_DN_L0      = SH_DOWN_L0;
localparam int SH_G_L1       = SH_GATE_L1;
localparam int SH_U_L1       = SH_UP_L1;
localparam int SH_DN_L1      = SH_DOWN_L1;

// w.mem 起始偏移：A_* = 行号（w.mem 每行 = 1 字节，int4 两个/字节）；
// AN_* = 64 位字地址（每字 16 个 int4 权重），RTL 的 wbase 用这个
localparam int A_EMB       =      0;   // 0x00000  512x128 int8
localparam int AN_EMB      =      0;   // 0x00000  字地址（16 权重/字）
localparam int A_L0_WQ     =  65536;   // 0x10000  128x128 int4
localparam int AN_L0_WQ    =   8192;   // 0x02000  字地址（16 权重/字）
localparam int A_L0_WK     =  73728;   // 0x12000  32x128 int4
localparam int AN_L0_WK    =   9216;   // 0x02400  字地址（16 权重/字）
localparam int A_L0_WV     =  75776;   // 0x12800  32x128 int4
localparam int AN_L0_WV    =   9472;   // 0x02500  字地址（16 权重/字）
localparam int A_L0_WO     =  77824;   // 0x13000  128x128 int4
localparam int AN_L0_WO    =   9728;   // 0x02600  字地址（16 权重/字）
localparam int A_L0_GATE   =  86016;   // 0x15000  320x128 int4
localparam int AN_L0_GATE  =  10752;   // 0x02A00  字地址（16 权重/字）
localparam int A_L0_UP     = 106496;   // 0x1A000  320x128 int4
localparam int AN_L0_UP    =  13312;   // 0x03400  字地址（16 权重/字）
localparam int A_L0_DOWN   = 126976;   // 0x1F000  128x320 int4
localparam int AN_L0_DOWN  =  15872;   // 0x03E00  字地址（16 权重/字）
localparam int A_L1_WQ     = 147456;   // 0x24000  128x128 int4
localparam int AN_L1_WQ    =  18432;   // 0x04800  字地址（16 权重/字）
localparam int A_L1_WK     = 155648;   // 0x26000  32x128 int4
localparam int AN_L1_WK    =  19456;   // 0x04C00  字地址（16 权重/字）
localparam int A_L1_WV     = 157696;   // 0x26800  32x128 int4
localparam int AN_L1_WV    =  19712;   // 0x04D00  字地址（16 权重/字）
localparam int A_L1_WO     = 159744;   // 0x27000  128x128 int4
localparam int AN_L1_WO    =  19968;   // 0x04E00  字地址（16 权重/字）
localparam int A_L1_GATE   = 167936;   // 0x29000  320x128 int4
localparam int AN_L1_GATE  =  20992;   // 0x05200  字地址（16 权重/字）
localparam int A_L1_UP     = 188416;   // 0x2E000  320x128 int4
localparam int AN_L1_UP    =  23552;   // 0x05C00  字地址（16 权重/字）
localparam int A_L1_DOWN   = 208896;   // 0x33000  128x320 int4
localparam int AN_L1_DOWN  =  26112;   // 0x06600  字地址（16 权重/字）
localparam int A_L0_G1     = 229376;   // 0x38000  1x128 int8 γ
localparam int AN_L0_G1    =  28672;   // 0x07000  字地址（16 权重/字）
localparam int A_L0_G2     = 229504;   // 0x38080  1x128 int8 γ
localparam int AN_L0_G2    =  28688;   // 0x07010  字地址（16 权重/字）
localparam int A_L1_G1     = 229632;   // 0x38100  1x128 int8 γ
localparam int AN_L1_G1    =  28704;   // 0x07020  字地址（16 权重/字）
localparam int A_L1_G2     = 229760;   // 0x38180  1x128 int8 γ
localparam int AN_L1_G2    =  28720;   // 0x07030  字地址（16 权重/字）
localparam int A_TOTAL   = 229888;   // w.mem 行数（字节）
localparam int AN_TOTAL  = 28736;   // wmem 字数（64 位）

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
