L, F = 4, 104
LAYOUT = [("emb",512,128)]
for l in range(L):
    LAYOUT += [(f"L{l}.wq",128,128),(f"L{l}.wk",32,128),(f"L{l}.wv",32,128),(f"L{l}.wo",128,128),
               (f"L{l}.gate",F,128),(f"L{l}.up",F,128),(f"L{l}.down",128,F)]
for l in range(L):
    LAYOUT += [(f"L{l}.g1",1,128),(f"L{l}.g2",1,128)]
off=0; ent=[]
for nm,r,c in LAYOUT:
    ent.append((nm,off,r,c)); off+=r*c
wbytes=sum(r*c for nm,o,r,c in ent if not nm.endswith(("g1","g2")))
gbytes=off-wbytes
lines=["// Tessera-440K 量化参数 —— L4F104 临时版（lead 手生成；最终由 quantize.write_svh 覆盖）",
"`ifndef TESS_PARAMS_SVH","`define TESS_PARAMS_SVH",""]
for l in range(L):
    for t in ("WQ","WK","WV","WO","GATE","UP","DOWN"):
        lines.append(f"localparam int SH_{t}_L{l}     = 8;   // provisional")
lines.append("")
for l in range(L):
    lines.append(f"localparam int SH_AV_L{l}      = 8;")
lines.append("")
for l in range(L):
    lines.append(f"localparam int SH_ADD_L{l}     = 1;   // provisional")
lines.append("")
for l in range(L):
    for t in ("G","U","DN"):
        lines.append(f"localparam int SH_{t}_L{l}      = 8;")
lines += ["","// int8 平铺布局（A_* 字节偏移，AN_* = A/4）"]
for nm,o,r,c in ent:
    if nm.endswith(("g1","g2")): continue
    k=nm.replace(".","_").upper()
    lines.append(f"localparam int A_{k:<9s} = {o:6d};")
    lines.append(f"localparam int AN_{k:<8s} = {o//4:6d};")
lines += [f"localparam int A_TOTAL   = 393216;",f"localparam int AN_TOTAL  = 98304;",
          f"localparam int G_TOTAL   = {gbytes};",f"localparam int GN_TOTAL  = {gbytes//8};","",
          "// per-channel 表行基址"]
b=0
for nm,o,r,c in ent:
    if nm=="emb" or nm.endswith(("g1","g2")): continue
    k=nm.replace(".","_").upper()
    lines.append(f"localparam int T_{k:<9s} = {b:5d};   // +{r} 行")
    b+=r
lines.append(f"localparam int T_LM      = {b:5d};   // +512 行"); b+=512
lines.append(f"localparam int T_TOTAL   = {b:5d};")
lines += ["","`endif  // TESS_PARAMS_SVH"]
open(r"results\exp\params_l4f104_provisional.svh","w",encoding="utf-8").write("\n".join(lines)+"\n")
print("written", off, wbytes, gbytes, "T_TOTAL", b)
