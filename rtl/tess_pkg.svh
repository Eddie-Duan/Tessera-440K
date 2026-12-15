// Tessera-440K 公共定义与整数语义函数（对应 CONTRACT.md 第 2 节）
`ifndef TESS_PKG_SVH
`define TESS_PKG_SVH

localparam int D       = 128;   // d_model
localparam int VOCAB   = 512;   // 词表
localparam int NLAYER  = 2;     // 层数
localparam int NHEAD   = 8;     // q 头
localparam int HDIM    = 16;    // 头维
localparam int KVHEAD  = 2;     // kv 头
localparam int FFN     = 320;   // FFN 中间维（可配 320/384/448：改这里 + rtl/params.svh + mem/hex；FFN=448 实验见 docs/90 §10）
localparam int TMAX    = 128;   // 上下文上限（int4 权重腾出 ROM 后恢复到 128）

// 权重总字节数（CONTRACT 第 3 节）
localparam int WBYTES  = 393728;

// rs(x,s) = round-half-up 算术右移；sat8 饱和到 [-127,127]
function automatic logic signed [31:0] f_rsh(input logic signed [31:0] x, input int s);
  if (s <= 0) f_rsh = x;
  else        f_rsh = (x + (32'sd1 <<< (s-1))) >>> s;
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

// ---- int4 权重（64 位字装 16 个，低半字节在前）----
// 取第 half 个半字（0=bits[31:0]，1=bits[63:32]）里的第 i 个 nibble，符号扩展成 int8
function automatic logic signed [7:0] f_nib4(input logic [63:0] w,
                                             input logic half, input int i);
  logic [3:0] q;
  q = w[(half ? 32 : 0) + i*4 +: 4];
  f_nib4 = {{4{q[3]}}, q};              // 4 位有符号 [-8,7] → int8
endfunction

// 8 路点积：8 个 int8 激活 × 8 个 int4 权重（由 half 选低/高半字），int32 累加
function automatic logic signed [31:0] f_dot8q(input logic [63:0] a,
                                               input logic [63:0] w,
                                               input logic half);
  logic signed [31:0] s;
  s = 32'sd0;
  for (int i = 0; i < 8; i++)
    s = s + $signed(a[i*8 +: 8]) * f_nib4(w, half, i);
  return s;
endfunction

// 16 个 int4 权重展开成 2 个 64 位激活字（每字 8 个 int8），供 embedding 查表用
function automatic logic [63:0] f_exp4(input logic [63:0] w, input logic half);
  logic [63:0] o;
  for (int i = 0; i < 8; i++)
    o[i*8 +: 8] = f_nib4(w, half, i);
  return o;
endfunction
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

// 8 字节归一：y = sat8(rs(x*γ, k))
function automatic logic [63:0] f_norm8(input logic [63:0] x, input logic [63:0] g, input int k);
  logic [63:0] o; int p;
  for (int i = 0; i < 8; i++) begin
    p = int'($signed(x[i*8 +: 8])) * int'($signed(g[i*8 +: 8]));
    o[i*8 +: 8] = f_sat8(f_rsh(p, k));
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
