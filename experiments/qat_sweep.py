import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

afhq  = torch.load('data/cache_afhq.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)

def load_data(task='afhq_dw', res=32):
    k = f'x{res}'
    X = afhq[k].float() / 255.0
    y = afhq['label']
    g = torch.Generator().manual_seed(1337)
    sp = {'tr': {}, 'va': {}, 'te': {}}
    for c, name in [(0, 'cat'), (1, 'dog'), (2, 'wild')]:
        idx = (y == c).nonzero().squeeze()
        perm = idx[torch.randperm(len(idx), generator=g)]
        n = len(perm)
        n_tr, n_va = int(0.8 * n), int(0.1 * n)
        sp['tr'][name] = X[perm[:n_tr]]
        sp['va'][name] = X[perm[n_tr:n_tr+n_va]]
        sp['te'][name] = X[perm[n_tr+n_va:]]
    pos_tr, pos_va, pos_te = sp['tr']['cat'], sp['va']['cat'], sp['te']['cat']
    neg_tr = torch.cat([sp['tr']['dog'], sp['tr']['wild']], 0)
    neg_va = torch.cat([sp['va']['dog'], sp['va']['wild']], 0)
    neg_te = torch.cat([sp['te']['dog'], sp['te']['wild']], 0)
    if task == 'general':
        im_tr_x = im_tr[k].float() / 255.0
        im_te_x = im_te[k].float() / 255.0
        n_va = int(0.1 * len(im_tr_x))
        neg_tr = torch.cat([neg_tr, im_tr_x[:-n_va]], 0)
        neg_va = torch.cat([neg_va, im_tr_x[-n_va:]], 0)
        neg_te = torch.cat([neg_te, im_te_x], 0)
    return pos_tr, neg_tr, pos_va, neg_va, pos_te, neg_te

# Quantization grids that match exact 1-line Python unpackers!
# base=2 (6 w/byte): vals = {-0.5, +0.5} * scale  -> ((c>>i&1)-.5) * scale
# base=3 (4 w/byte): vals = {-1, 0, +1} * scale   -> (c//i%3-1) * scale
# base=4 (3 w/byte): vals = {-1.5, -0.5, 0.5, 1.5} * scale -> (c//i%4-1.5) * scale
# base=9 (2 w/byte): vals = {-4..+4}/8 * scale -> (c//i%9/8-.5) * scale
def quantize_ste(w, base, scale):
    if base == 0:
        return w
    if base == 2:
        # grid: {-0.5, +0.5} * scale
        q = torch.where(w >= 0, 0.5, -0.5) * scale
    elif base == 3:
        # grid: {-1, 0, +1} * scale
        q = (w / scale).round().clamp(-1, 1) * scale
    elif base == 4:
        # grid: {-1.5, -0.5, 0.5, 1.5} * scale
        q = ((w / scale - 0.5).round().clamp(-2, 1) + 0.5) * scale
    elif base == 9:
        # grid: {-0.5, -0.375, ..., +0.5} * scale
        q = ((w / scale + 0.5) * 8.0).round().clamp(0, 8) / 8.0 - 0.5
        q = q * scale
    else:
        raise ValueError(base)
    return w + (q - w).detach()

class QuantCatNet(nn.Module):
    def __init__(self, arch, C, base, scale, res=32, input_mode='dup'):
        super().__init__()
        self.arch = arch
        self.C = C
        self.base = base
        self.scale = scale
        self.input_mode = input_mode

        if arch == 'conv3x3':
            n_layers, kh, kw = (5 if res == 32 else 6), 3, 3
        elif arch == 'conv2x3_mT':
            n_layers, kh, kw = (5 if res == 32 else 6), 2, 3
        elif arch == 'conv2x2_pad1':
            n_layers, kh, kw = (5 if res == 32 else 6), 2, 2
        elif arch == 'conv2x2_nopad':
            n_layers, kh, kw = (4 if res == 32 else 5), 2, 2
        elif arch == 'divam_1x3':
            n_layers, kh, kw = (5 if res == 32 else 6), 1, 3
        else:
            raise ValueError(arch)

        n_out = (n_layers - 1) * C + 1
        init_std = scale * (0.5 if base in (2, 9) else 0.7) if base > 0 else 0.25
        self.w = nn.Parameter(torch.randn(n_out, C, kh, kw) * init_std)

    def forward(self, x, quant=True):
        if self.C == 6:
            x = torch.cat([x, 1.0 - x], 1) if self.input_mode == 'inv' else torch.cat([x, x], 1)
        w = quantize_ste(self.w, self.base, self.scale) if quant else self.w
        for k in w.split(self.C):
            if self.arch == 'conv3x3':
                x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
            elif self.arch == 'conv2x3_mT':
                x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin().mT
            elif self.arch == 'conv2x2_pad1':
                x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
            elif self.arch == 'conv2x2_nopad':
                x = F.max_pool2d(F.conv2d(x, k), 2).sin()
            elif self.arch == 'divam_1x3':
                x = F.max_pool2d(F.conv2d(x, k, None, 1, (0, 1)), 2).sin().mT
        return x.reshape(-1)

def est_bytes(arch, C, base, scale, n_weights, input_mode='dup'):
    # Exact byte estimate for pure printable ASCII Python (p=X>0)
    wpb = {2: 6, 3: 4, 4: 3, 9: 2}[base]
    w_bytes = math.ceil(n_weights / wpb)
    rem = w_bytes * wpb - n_weights
    slice_bytes = 0 if rem == 0 else len(f'[{rem}:]')
    # Base overhead: "from torch import*\n" (19) + "\np=X>0" (6) = 25
    cat_bytes = 0 if C == 3 else (15 if input_mode == 'dup' else 17)
    if base == 2:
        # tensor([(c>>i&1)-.5for c in b"..."for i in range(6)])
        dec = 53
    elif base == 3:
        # tensor([c//i%3-1.for c in b"..."for i in(1,3,9,27)])
        dec = 52
    elif base == 4:
        # tensor([c//i%4-1.5for c in b"..."for i in(1,4,16)])
        dec = 51
    elif base == 9:
        # tensor([c//i%9/8-.5for c in b"..."for i in(9,1)])
        dec = 49
    # Scale string inside conv2d(X, k*scale, ...) or k/div
    if base == 2 and abs(scale - 1.0) < 1e-6:
        ks = 'k'
    elif base == 3 and abs(scale - 1.0) < 1e-6:
        ks = 'k'
    elif base == 9 and abs(scale - 1.0) < 1e-6:
        ks = 'k'
    else:
        inv = round(1.0 / scale)
        if abs(1.0 / inv - scale) < 1e-6 and inv <= 9:
            ks = f'k/{inv}'
        else:
            ks = f'k*{scale:.1g}'.replace('0.', '.')
    kh, kw = {'conv3x3': (3,3), 'conv2x3_mT': (2,3), 'conv2x2_pad1': (2,2), 'conv2x2_nopad': (2,2), 'divam_1x3': (1,3)}[arch]
    if arch == 'conv2x2_nopad':
        body = f'for k in {slice_bytes*"x"}.view(-1,{C},{kh},{kw}).split({C}):X=max_pool2d(conv2d(X,{ks}),2).sin()'
    elif arch in ('conv3x3', 'conv2x2_pad1'):
        body = f'for k in {slice_bytes*"x"}.view(-1,{C},{kh},{kw}).split({C}):X=max_pool2d(conv2d(X,{ks},None,1,1),2).sin()'
    elif arch == 'conv2x3_mT':
        body = f'for k in {slice_bytes*"x"}.view(-1,{C},{kh},{kw}).split({C}):X=max_pool2d(conv2d(X,{ks},None,1,1),2).sin().mT'
    elif arch == 'divam_1x3':
        body = f'for k in {slice_bytes*"x"}.view(-1,{C},{kh},{kw}).split({C}):X=max_pool2d(conv2d(X,{ks},None,1,(0,1)),2).sin().mT'
    return 25 + cat_bytes + dec + len(body) + w_bytes

def train_qat(task, arch, C, base, scale, steps=2500, seed=42, input_mode='dup'):
    torch.manual_seed(seed)
    pos_tr, neg_tr, pos_va, neg_va, pos_te, neg_te = load_data(task, 32)
    m = QuantCatNet(arch, C, base, scale, res=32, input_mode=input_mode)
    # Warmup float for 30% of steps, then QAT with STE for 70% of steps!
    opt = torch.optim.AdamW(m.parameters(), lr=0.025, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best_va, best_w = 0.0, None
    t0 = time.time()
    warmup = int(0.25 * steps)
    for step in range(steps):
        m.train()
        pi = torch.randint(len(pos_tr), (64,))
        ni = torch.randint(len(neg_tr), (64,))
        xb = torch.cat([pos_tr[pi], neg_tr[ni]], 0)
        yb = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        fl = torch.rand(128) < 0.5
        xb[fl] = xb[fl].flip(-1)
        use_q = (step >= warmup)
        out = m(xb, quant=use_q)
        # Fixed threshold = 0 so final code is just p=X>0!
        loss = F.binary_cross_entropy_with_logits(out * 6.0, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if use_q and (step + 1) % 250 == 0:
            m.eval()
            with torch.no_grad():
                pv, nv = m(pos_va, quant=True), m(neg_va, quant=True)
                va_bal = 0.5 * ((pv > 0).float().mean().item() + (nv <= 0).float().mean().item())
                if va_bal > best_va:
                    best_va = va_bal
                    best_w = m.w.detach().clone()
    if best_w is not None:
        m.w.data.copy_(best_w)
    m.eval()
    with torch.no_grad():
        pt, nt = m(pos_te, quant=True), m(neg_te, quant=True)
        tpr = (pt > 0).float().mean().item()
        tnr = (nt <= 0).float().mean().item()
        te_bal = 0.5 * (tpr + tnr)
        y = torch.cat([torch.ones_like(pt), torch.zeros_like(nt)]).numpy()
        s = torch.cat([pt, nt]).numpy()
        auc = roc_auc_score(y, s)
    eb = est_bytes(arch, C, base, scale, m.w.numel(), input_mode)
    print(f"[{task:7s}] {arch:13s} C={C} b={base} s={scale:.2f} | W={m.w.numel():3d} | ~{eb:3d}B | val={best_va*100:.2f}% test={te_bal*100:.2f}% (cat={tpr*100:.1f}%,neg={tnr*100:.1f}%) AUC={auc*100:.2f}% [{time.time()-t0:.1f}s]")

if __name__ == '__main__':
    print("=== PARETO FRONTIER: AFHQ CAT vs (DOG + WILDLIFE) ===")
    for cfg in [
        ('afhq_dw', 'conv2x2_pad1', 3, 3, 0.333333),
        ('afhq_dw', 'conv2x2_pad1', 3, 4, 0.25),
        ('afhq_dw', 'conv2x2_pad1', 3, 9, 1.0),
        ('afhq_dw', 'conv2x3_mT',   3, 2, 0.5),
        ('afhq_dw', 'conv2x3_mT',   3, 3, 0.333333),
        ('afhq_dw', 'conv2x3_mT',   3, 4, 0.25),
        ('afhq_dw', 'conv3x3',      3, 2, 0.5),
        ('afhq_dw', 'conv3x3',      3, 3, 0.333333),
        ('afhq_dw', 'conv3x3',      3, 4, 0.25),
        ('afhq_dw', 'conv2x2_nopad',6, 2, 0.5),
        ('afhq_dw', 'conv2x2_nopad',6, 3, 0.333333),
        ('afhq_dw', 'divam_1x3',    6, 2, 0.5),
        ('afhq_dw', 'divam_1x3',    6, 3, 0.333333),
    ]:
        train_qat(*cfg)

    print("\n=== PARETO FRONTIER: GENERAL CAT vs (DOG + WILDLIFE + IMAGENETTE) ===")
    for cfg in [
        ('general', 'conv2x2_pad1', 3, 3, 0.333333),
        ('general', 'conv2x3_mT',   3, 3, 0.333333),
        ('general', 'conv3x3',      3, 2, 0.5),
        ('general', 'conv3x3',      3, 3, 0.333333),
        ('general', 'divam_1x3',    6, 2, 0.5),
        ('general', 'divam_1x3',    6, 3, 0.333333),
    ]:
        train_qat(*cfg)
