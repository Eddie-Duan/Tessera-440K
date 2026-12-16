import io, collections
lines = io.open("results/cycles_hist.log", encoding="utf-8").read().splitlines()
st = {}; gm = {}; nw = rw = None; prefill=None; steps=[]
for ln in lines:
    p = ln.split()
    if not p: continue
    if p[0]=="PREFILL_CYC": prefill=int(p[1])
    elif p[0]=="STEP_CYC": steps.append(int(p[2]))
    elif p[0]=="ST": st[int(p[1])] = (int(p[2]), int(p[3]))
    elif p[0]=="GM": gm[int(p[1])] = (int(p[2]), int(p[3]))
    elif p[0]=="NW": nw = (int(p[1]), int(p[2]))
    elif p[0]=="RW": rw = (int(p[1]), int(p[2]))
dec_total = sum(steps); ntok = len(steps)
names_gm = {2:"WQ",3:"WK",4:"WV",7:"WO",10:"GATE",11:"UP",13:"DOWN"}
attn = [27,28,29]+list(range(30,42))+list(range(42,45))+[45,46,47,48]+list(range(49,54))+[54,55,56]
lm = list(range(57,63))+[66,73]
emb = list(range(10,16)); res=[16,17,18,19]; swig=[20,21,22,23,24,25,26]; cpy=[63,64,65]
def sumset(s, idx, i): return sum(s.get(k,(0,0))[i] for k in idx)
groups = [
 ("WQ 128x128", [2]), ("WK 32x128", [3]), ("WV 32x128", [4]), ("WO 128x128", [7]),
 ("GATE 320x128", [10]), ("UP 320x128", [11]), ("DOWN 128x320", [13]),
]
out = []
out.append("== prefill (np=12) total=%d  decode total=%d (7 tok, avg %.0f/tok) ==" % (prefill, dec_total, dec_total/ntok))
tot_pre_p = prefill; tot_dec_p = dec_total
rows = []
for nm, idx in groups:
    pre = sum(gm.get(i,(0,0))[0] for i in idx); dec = sum(gm.get(i,(0,0))[1] for i in idx)
    rows.append((nm, pre, dec))
def add_group(nm, pre, dec): rows.append((nm, pre, dec))
add_group("norm", nw[0], nw[1]); add_group("rope", rw[0], rw[1])
add_group("attn(S_A_*)", sumset(st,attn,0), sumset(st,attn,1))
add_group("LM_head(M*/C*, note C in copy)", sumset(st,lm,0), sumset(st,lm,1))
add_group("emb(E*)", sumset(st,emb,0), sumset(st,emb,1))
add_group("residual(R*)", sumset(st,res,0), sumset(st,res,1))
add_group("swiglu(U*)", sumset(st,swig,0), sumset(st,swig,1))
add_group("copy(C0-C2)", sumset(st,cpy,0), sumset(st,cpy,1))
s_pre = s_dec = 0
for nm, pre, dec in rows:
    s_pre += pre; s_dec += dec
    out.append("%-34s pre=%9d (%5.1f%%)  dec=%9d (%5.1f%%)  dec/tok=%8.0f" % (nm, pre, 100.0*pre/tot_pre_p, dec, 100.0*dec/tot_dec_p, dec/ntok))
out.append("%-34s pre=%9d (%5.1f%%)  dec=%9d (%5.1f%%)  dec/tok=%8.0f" % ("[sum tracked]", s_pre, 100.0*s_pre/tot_pre_p, s_dec, 100.0*s_dec/tot_dec_p, s_dec/ntok))
out.append("%-34s pre=%9d  dec=%9d" % ("[misc: IDLE/DISP/L_*/NEXT/FIN/DONE]", tot_pre_p-s_pre, tot_dec_p-s_dec))
out.append("")
out.append("decode step cycles: " + ", ".join(str(x) for x in steps))
out.append("prefill per-token: %.0f ; decode per-token: %.0f ; ratio %.2f" % (prefill/12.0, dec_total/ntok, (prefill/12.0)/(dec_total/ntok)))
io.open("results/cycles_summary.txt","w",encoding="utf-8").write("\n".join(out)+"\n")
print("\n".join(out))


