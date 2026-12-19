# MAC/params estimates for docs/80_t2i_style_plan.md (structure-level, not measured on board)
def macs(cin, cout, k, n):
    return n * n * cin * cout * k * k

def params(cin, cout, k):
    return cin * cout * k * k + cout

# VGG19 conv stack (torchvision vgg19), 224x224 input
cfg = [(3,64,224),(64,64,224),(64,128,112),(128,128,112),(128,256,56),(256,256,56),
       (256,256,56),(256,256,56),(256,512,28),(512,512,28),(512,512,28),(512,512,28),
       (512,512,14),(512,512,14),(512,512,14),(512,512,14)]
M = sum(macs(a,b,3,n) for a,b,n in cfg)
P = sum(params(a,b,3) for a,b,n in cfg)
print("VGG19 conv @224: %.2f GMAC, params %.2f M" % (M/1e9, P/1e6))
for s in (128, 64):
    print("  @%d: %.2f GMAC" % (s, M*(s/224)**2/1e9))

# StyleNet-128 candidate: 3->16 (128), 16->32 s2 (64), 2 residual blocks (32ch @64), up 32->16 (128), 16->3 (128)
layers = [(3,16,128),(16,32,64),(32,32,64),(32,32,64),(32,32,64),(32,32,64),(32,16,128),(16,3,128)]
Mn = sum(macs(ci,co,3,n) for ci,co,n in layers)
Pn = sum(params(ci,co,3) for ci,co in [(a,b) for a,b,_ in layers])
print("StyleNet-128: %.1f MMAC, params %.1f K" % (Mn/1e6, Pn/1e3))
for s in (96, 160, 256):
    print("  @%d: %.1f MMAC" % (s, Mn*(s/128)**2/1e6))

# StyleNet-64: 3->16 (64), 16->32 s2 (32), 1 residual block (32ch @32), up 32->16 (64), 16->3 (64)
Mn2 = macs(3,16,3,64)+macs(16,32,3,32)+2*macs(32,32,3,32)+macs(32,16,3,64)+macs(16,3,3,64)
Pn2 = params(3,16,3)+params(16,32,3)+2*params(32,32,3)+params(32,16,3)+params(16,3,3)
print("StyleNet-64: %.1f MMAC, params %.1f K" % (Mn2/1e6, Pn2/1e3))

# VQ decoder 8x8 -> 32x32 (3 convs, upsample x4)
Vd = macs(128,128,3,8)+macs(128,64,3,16)+macs(64,3,3,32)
Vp = 128*128*9+128*64*9+64*3*9
print("VQ decoder (8->32): %.1f MMAC, params %.1f K" % (Vd/1e6, Vp/1e3))
