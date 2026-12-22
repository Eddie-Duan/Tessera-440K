// Tessera-440K 公共定义与整数语义函数（对应 CONTRACT.md 第 2 节）
`ifndef TESS_PKG_SVH
`define TESS_PKG_SVH

`include "norm_lut.svh"   // 精确 RMSNorm（v27）rsqrt 表（自动生成）

localparam int D       = 128;   // d_model
localparam int VOCAB   = 512;   // 词表
// P2（L3F176）：NLAYER=3, FFN=176（默认）。层数/FFN 是唯一的形状开关；其余推导量（KV 区大小、
// 权重切分、g_trow 表、amem 基址）在 sched/tess_top/tess_axil 中全部由 NLAYER/FFN 与
// params.svh 的 A_*/T_* 常量推出。
// 构建开关：**默认 = L4F104**（v30/v31 生产；不定义任何宏；定义 TESS_HAS_L2/TESS_HAS_L3）。
// 其他形状（实验/回归）：
//   L3F176：xvlog 加 `-d TESS_L3F176` + params.svh 换回 results/exp/params_l3f176.svh；
//   L2F320（旧基线）：xvlog 加 `-d TESS_L2F320` + params.svh 换回 results/exp/params_l2f320_backup.svh。
//   sched.sv 的 SH 选通只在对应宏存在时才生成 SH_*_L2 / SH_*_L3 分支
//   （params.svh 只在 NLAYER>=3 / >=4 时才生成这些键）。
`ifdef TESS_L2F320
  // ---- L2F320 回归构建（旧基线：L=2, FFN=320, γ 64 字） ----
  localparam int NLAYER  = 2;     // 层数
  localparam int FFN     = 320;   // FFN 中间维
  localparam int GRAM_W  = 64;    // γ ROM 深度（4 行 × 16 字）
  localparam int WROM_BYTES = 393216;  // w.mem 字节数（= A_TOTAL；emb+linears，不含 γ）
  localparam int WBYTES     = 393728;  // 总参数字节数（= WROM_BYTES + γ 512）
  localparam int WW32       = 98304;   // 32-bit 字数（= WROM_BYTES/4 = AN_TOTAL）
`elsif TESS_L3F176
  // ---- L3F176 实验构建（12/19 评估：old 2.64232 / new 2.52864，未优于 L4F104 → 未部署；实际参数 391,936 B） ----
  localparam int NLAYER  = 3;     // 层数
  `define TESS_HAS_L2
  localparam int FFN     = 176;   // FFN 中间维
  localparam int GRAM_W  = 96;    // γ ROM 深度（= 2*NLAYER 行 × 16 字 = 96 × 64-bit = 768 B）
  localparam int WROM_BYTES = 393216;  // w.mem ROM 容量字节数（6 个 32,768 深 32-bit 字数组）；L3F176 实际用 391,168 B
  localparam int WBYTES     = 393984;  // 总参数容量字节数（= WROM_BYTES 393,216 + γ 容量 768）；L3F176 实际 391,168 + 768 = 391,936
  localparam int WW32       = 98304;   // 32-bit 字容量（= WROM_BYTES/4）；L3F176 实际 97,792 字
`else
  // ---- 默认：L4F104（v30 起生产：L=4, FFN=104, γ 128 字；实际参数 390,144 B = 权重 389,120 + γ 1,024；ROM 容量 393,216 B） ----
  localparam int NLAYER  = 4;     // 层数
  `define TESS_HAS_L2
  `define TESS_HAS_L3
  localparam int FFN     = 104;   // FFN 中间维
  localparam int GRAM_W  = 128;   // γ ROM 深度（= 2*NLAYER 行 × 16 字 = 128 × 64-bit = 1,024 B）
  localparam int WROM_BYTES = 393216;  // w.mem ROM 容量字节数（6 个 32,768 深 32-bit 字数组）；L4F104 实际用 390,144 B
  localparam int WBYTES     = 394240;  // 总参数容量字节数（= WROM_BYTES 393,216 + γ 容量 1,024）；L4F104 实际 390,144 + 1,024 = 391,168
  localparam int WW32       = 98304;   // 32-bit 字容量（= WROM_BYTES/4）；L4F104 实际 97,536 字
`endif
localparam int NHEAD   = 8;     // q 头
localparam int HDIM    = 16;    // 头维
localparam int KVHEAD  = 2;     // kv 头
localparam int TMAX    = 128;   // 上下文上限（L4F104 下保持 128）

// 权重存储（int8 版本，见 docs/66_int8.md §2/§3；P1 L4F104 见 results/exp/_p1_l4f104_spec.md）
//   w.mem 平铺 int8 字节：emb 65,536 B + NLAYER 层各 14 个矩阵（FFN=104 时每层 80,896 B）
//   → L4F104 实际 390,144 B；ROM 容量保持 393,216 B（w0..w5 共 6×32,768 深 32-bit 字）。
//   32-bit 字 w32[k] = {b[4k+3], b[4k+2], b[4k+1], b[4k]}，容量 k = 0..98,303；
//   3 个逻辑 ROM 数组：数组号 = k[16:15]（= k>>15），数组内地址 = k[14:0]。
//   γ 不走 w.mem，单独 128×64-bit 分布式 ROM（gram）：每层 2 行，行 r=2*l 为 L{l}_G1、
//   r=2*l+1 为 L{l}_G2；每行 16 个 64-bit 字（q=0..15），地址 = r*16 + q。
//   L4F104：8 行 × 16 = 128 字（1,024 B）；L2F320：4 行 = 64 字（512 B）。
//   注意 WROM_BYTES/WBYTES/WW32 是 ROM 容量口径，不是实际参数字节数（在顶部 `ifdef 内定义）。
localparam int WM_DEPTH = 32768;   // 单个权重 ROM 数组深度（3 个数组共 98,304 字）

// rs(x,s) = round-half-up 算术右移；sat8 饱和到 [-127,127]
function automatic logic signed [31:0] f_rsh(input logic signed [31:0] x, input int s);
  if (s <= 0) f_rsh = x;
  else        f_rsh = (x + (32'sd1 <<< (s-1))) >>> s;
endfunction

// 48-bit 宽乘 + 舍入右移（Q15 per-channel 表：acc32 × MUL16 → 48 位；s = 7+SH 仍适用）。
// 结果保证落在 int32（|acc|≤5.2e6、MUL≤65535、s≥7 ⇒ |值| < 2^31），取低 32 位即可。
function automatic logic signed [31:0] f_rshmul(input logic signed [31:0] a,
                                                input logic [15:0] m, input int s);
  logic signed [47:0] p;
  p = $signed({{16{a[31]}}, a}) * $signed({32'd0, m});
  if (s <= 0) p = p;
  else        p = p + (48'sd1 <<< (s-1));
  p = p >>> s;
  f_rshmul = p[31:0];
endfunction

// 饱和到 [-127,127]。位级实现（不依赖有符号比较/负常量）：在板上实测发现原
// 有符号比较写法在综合后对负向溢出失效（回绕成低 8 位），正向饱和正常。
// 语义等价：x[31:7] 全 0 或全 1 ⇒ x ∈ [-128,127]；-128 再钳到 -127；否则按符号给 ±127。
function automatic logic signed [7:0] f_sat8(input logic signed [31:0] x);
  logic [7:0] o;
  if (x[31:7] == 25'd0 || x[31:7] == 25'h1FFFFFF) o = x[7:0];
  else                                             o = x[31] ? 8'h81 : 8'h7F;
  if (o == 8'h80) o = 8'h81;
  f_sat8 = o;
endfunction

function automatic logic signed [31:0] f_requant(input logic signed [31:0] x, input int s);
  logic signed [7:0] q;
  q = f_sat8(f_rsh(x, s));
  f_requant = {{24{q[7]}}, q};
endfunction

// bitlen(x)：floor(log2(x))+1，x<=0 时返回 0
function automatic int f_bitlen(input logic signed [31:0] x);
  int i;
  f_bitlen = 0;
  for (i = 31; i >= 0; i--) begin
    if (f_bitlen == 0 && x[i]) f_bitlen = i + 1;
  end
endfunction

// 8 字节打包取第 i 个
function automatic logic signed [7:0] f_byte(input logic [63:0] w, input int i);
  f_byte = w[i*8 +: 8];
endfunction

// ---- 权重统一为 int8：取 64 位字里的第 i 个字节（i=0..7），即 f_byte ----
// 旧的 int4 打包函数（f_nib4 / f_dot8q / f_exp4）已随 int8 切换移除；RTL 与 tb
// 只需要 f_byte。wrow 的 64-bit 条目 = {hi32, lo32}，lane i 权重 = f_byte(entry, i)。
// ---- 向量化算子（RTL 与 tb 共用，保证"参考"与"实现"同一份代码）----
// 8 字节平方和
function automatic int f_sq8(input logic [63:0] w);
  int s; logic signed [7:0] v;
  s = 0;
  for (int i = 0; i < 8; i++) begin
    v = w[i*8 +: 8];
    s = s + int'(v) * int'(v);
  end
  return s;
endfunction

// 8 字节最大值
function automatic logic signed [7:0] f_max8(input logic [63:0] w);
  logic signed [7:0] m, v;
  m = -8'sd128;
  for (int i = 0; i < 8; i++) begin
    v = w[i*8 +: 8];
    if (v > m) m = v;
  end
  return m;
endfunction

// exp 近似：EXP_LUT[d] = round(128*exp(-d/4))，d=0..32（统一 8 位：128=1.0，d>32 记 0）
// 与 tools/tessera/ref_int.py:make_exp_lut() 逐项一致（mem/exp_lut.mem 同源）。
function automatic logic [7:0] f_expv(input int d);
  case (d)
    0:  return 8'd128; 1:  return 8'd100; 2:  return 8'd78;  3:  return 8'd60;
    4:  return 8'd47;  5:  return 8'd37;  6:  return 8'd29;  7:  return 8'd22;
    8:  return 8'd17;  9:  return 8'd13; 10:  return 8'd11; 11:  return 8'd8;
    12: return 8'd6;  13:  return 8'd5;  14:  return 8'd4;  15:  return 8'd3;
    16: return 8'd2;  17:  return 8'd2;  18:  return 8'd1;  19:  return 8'd1;
    20: return 8'd1;  21:  return 8'd1;  22:  return 8'd1;  23:  return 8'd0;
    default: return 8'd0;      // 24..32
  endcase
endfunction

// 8 字节 → 指数值（打包成 8 个字节）；d clamp 到 31（与 Python np.minimum(m-s,31) 一致）
function automatic logic [63:0] f_exp8(input logic [63:0] w, input int mx);
  logic [63:0] o; int d;
  for (int i = 0; i < 8; i++) begin
    d = mx - int'($signed(w[i*8 +: 8]));
    if (d < 0)  d = 0;
    if (d > 31) d = 31;
    o[i*8 +: 8] = f_expv(d);
  end
  return o;
endfunction

function automatic int f_esum8(input logic [63:0] w, input int mx);
  int s; int d;
  s = 0;
  for (int i = 0; i < 8; i++) begin
    d = mx - int'($signed(w[i*8 +: 8]));
    if (d < 0)  d = 0;
    if (d > 31) d = 31;
    s = s + int'(f_expv(d));
  end
  return s;
endfunction

// 8 个 e（u8） → 概率 p = sat8((e*R)>>23)
function automatic logic [63:0] f_prob8(input logic [63:0] e, input logic [31:0] R);
  logic [63:0] o;
  for (int i = 0; i < 8; i++) begin
    automatic logic [31:0] prod = e[i*8 +: 8] * R;
    o[i*8 +: 8] = f_sat8(int'(prod >> 23));
  end
  return o;
endfunction

// 精确 RMSNorm（v27，docs/90 §21）：由 ss=Σx²(≤2^21) 求 T ≈ 2^17·√128/√ss
//   与 tools/tessera/norm_exact.py 的 t_of_ss() 逐位一致：
//   e=floor(log2 ss), u=e-15, w=floor(u/2), par=u&1；
//   m = ss<<(15-e) (e<15) 或 ss>>(e-15)（m∈[2^15,2^16)），idx=m[14:8]；
//   T = LUT[par][idx] >> (6+w)（6+w<0 时左移）；ss=0 → T=0。
function automatic logic [21:0] f_rms_T(input logic [20:0] ss);
  logic [20:0] m, lut, t;
  logic [4:0]  e;
  logic signed [5:0] u, w, s;
  logic par;
  int bl;
  if (ss == 21'd0) return 22'd0;
  bl  = f_bitlen(int'(ss));              // bitlen(ss) ∈ 1..21
  e   = bl[4:0] - 5'd1;                  // floor(log2 ss) ∈ 0..20
  u   = $signed({1'b0, e}) - 6'sd15;     // u ∈ -15..5
  w   = u >>> 1;                         // floor(u/2)
  par = u[0];
  m   = (e >= 5'd15) ? (ss >> (e - 5'd15)) : (ss << (5'd15 - e));
  lut = f_rsqrt_lut(par, m[14:8]);
  s   = 6'sd6 + w;                       // 2..8（ss≥128）/ 0..1 甚至负（ss<128 → 左移）
  t   = (s >= 0) ? (lut >> s) : (lut << (-s));
  return {1'b0, t};
endfunction

// 8 字节精确归一：y = sat8( (x*γ*T + 2^16) >>> 17 )（x*γ 16-bit signed，乘积 35-bit）
function automatic logic [63:0] f_norm8(input logic [63:0] x, input logic [63:0] g,
                                        input logic [21:0] T);
  logic [63:0] o;
  longint p, prod;
  int q;
  for (int i = 0; i < 8; i++) begin
    p    = longint'($signed(x[i*8 +: 8])) * longint'($signed(g[i*8 +: 8]));
    prod = p * longint'(T);
    q    = int'((prod + 64'sd65536) >>> 17);
    o[i*8 +: 8] = f_sat8(q);
  end
  return o;
endfunction

// RoPE：4 对 (x,y) 的旋转，cos/sin 为 Q15
function automatic logic [63:0] f_rope8(input logic [63:0] x,
                                       input logic [63:0] c,
                                       input logic [63:0] s);
  logic [63:0] o;
  int xv, yv, cv, sv;
  for (int p = 0; p < 4; p++) begin
    xv = int'($signed(x[p*16 +: 8]));
    yv = int'($signed(x[p*16 + 8 +: 8]));
    cv = int'($signed(c[p*16 +: 16]));
    sv = int'($signed(s[p*16 +: 16]));
    o[p*16 +: 8]     = f_sat8(f_rsh(xv*cv - yv*sv, 15));
    o[p*16 + 8 +: 8] = f_sat8(f_rsh(xv*sv + yv*cv, 15));
  end
  return o;
endfunction
`endif
