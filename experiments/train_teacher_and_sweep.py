import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

afhq  = torch.load('data/cache_afhq.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)

def load_general_data():
    X = afhq['x32'].float() / 255.0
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

    im_tr_x = im_tr['x32'].float() / 255.0
    im_te_x = im_te['x32'].float() / 255.0
    n_im_va = int(0.1 * len(im_tr_x))

    data = {
        'pos_tr': sp['tr']['cat'],
        'pos_va': sp['va']['cat'],
        'pos_te': sp['te']['cat'],
        'dw_tr':  torch.cat([sp['tr']['dog'], sp['tr']['wild']], 0),
        'dw_va':  torch.cat([sp['va']['dog'], sp['va']['wild']], 0),
        'dw_te':  torch.cat([sp['te']['dog'], sp['te']['wild']], 0),
        'im_tr':  im_tr_x[:-n_im_va],
        'im_va':  im_tr_x[-n_im_va:],
        'im_te':  im_te_x,
    }
    data['neg_tr'] = torch.cat([data['dw_tr'], data['im_tr']], 0)
    data['neg_va'] = torch.cat([data['dw_va'], data['im_va']], 0)
    data['neg_te'] = torch.cat([data['dw_te'], data['im_te']], 0)
    return data

class TeacherCNN(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(c, c*2, 3, padding=1), nn.BatchNorm2d(c*2), nn.GELU(),
            nn.Conv2d(c*2, c*2, 3, padding=1), nn.BatchNorm2d(c*2), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(c*2, c*3, 3, padding=1), nn.BatchNorm2d(c*3), nn.GELU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c*3, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

def get_teacher_probs(data):
    cache_path = 'data/teacher_soft_general.pt'
    try:
        return torch.load(cache_path, weights_only=True)
    except Exception:
        pass
    print("Training Teacher CNN for knowledge distillation...")
    t0 = time.time()
    torch.manual_seed(0)
    m = TeacherCNN(24)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        m.train()
        pi = torch.randint(len(data['pos_tr']), (64,))
        # sample 32 from dog+wild and 32 from imagenette for balanced hard negatives
        di = torch.randint(len(data['dw_tr']), (32,))
        ii = torch.randint(len(data['im_tr']), (32,))
        xb = torch.cat([data['pos_tr'][pi], data['dw_tr'][di], data['im_tr'][ii]], 0)
        yb = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        fl = torch.rand(128) < 0.5
        xb[fl] = xb[fl].flip(-1)
        loss = F.binary_cross_entropy_with_logits(m(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    def infer(x):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                # average original and flipped for clean teacher probability
                l1 = m(x[i:i+512])
                l2 = m(x[i:i+512].flip(-1))
                out.append(torch.sigmoid(0.5 * (l1 + l2)))
        return torch.cat(out)

    p_te = infer(data['pos_te'])
    dw_te = infer(data['dw_te'])
    im_te = infer(data['im_te'])
    print(f"  Teacher ready in {time.time()-t0:.1f}s | Test bal: DW={0.5*((p_te>0.5).float().mean()+(dw_te<=0.5).float().mean())*100:.2f}%, ImNet={0.5*((p_te>0.5).float().mean()+(im_te<=0.5).float().mean())*100:.2f}%")
    soft = {
        'pos_tr': infer(data['pos_tr']),
        'dw_tr':  infer(data['dw_tr']),
        'im_tr':  infer(data['im_tr']),
    }
    torch.save(soft, cache_path)
    return soft

def quantize_ste(w, base, scale):
    if base == 2:
        q = torch.where(w >= 0, 0.5, -0.5) * scale
    elif base == 3:
        q = (w / scale).round().clamp(-1, 1) * scale
    elif base == 4:
        q = ((w / scale - 0.5).round().clamp(-2, 1) + 0.5) * scale
    else:
        raise ValueError(base)
    return w + (q - w).detach()

class Conv3x3Tiny(nn.Module):
    def __init__(self, n_layers=5, base=3, scale=1/3, act='sin', pool_mode='none'):
        super().__init__()
        self.n_layers = n_layers
        self.base = base
        self.scale = scale
        self.act = act
        self.pool_mode = pool_mode
        n_out = (n_layers - 1) * 3 + 1
        # Initialize cleanly within quantization range
        init_std = scale * (0.4 if base == 2 else 0.7)
        self.w = nn.Parameter(torch.randn(n_out, 3, 3, 3) * init_std)

    def forward(self, x, quant=True):
        w = quantize_ste(self.w, self.base, self.scale) if quant else self.w
        for k in w.split(3):
            x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2)
            x = x.sin() if self.act == 'sin' else x.tanh()
        if self.n_layers == 4:
            if self.pool_mode == 'sum':
                return x.sum((1, 2, 3))
            elif self.pool_mode == 'amax':
                return x.amax((1, 2, 3))
        return x.reshape(-1)

def eval_all(m, data):
    m.eval()
    with torch.no_grad():
        p_va, dw_va, im_va = m(data['pos_va'], True), m(data['dw_va'], True), m(data['im_va'], True)
        p_te, dw_te, im_te = m(data['pos_te'], True), m(data['dw_te'], True), m(data['im_te'], True)
        tpr_va = (p_va > 0).float().mean().item()
        tnr_dw_va = (dw_va <= 0).float().mean().item()
        tnr_im_va = (im_va <= 0).float().mean().item()
        # Equal weight to DW and ImageNette in neg val
        va_gen = 0.5 * (tpr_va + 0.5 * (tnr_dw_va + tnr_im_va))

        tpr_te = (p_te > 0).float().mean().item()
        tnr_dw_te = (dw_te <= 0).float().mean().item()
        tnr_im_te = (im_te <= 0).float().mean().item()
        te_dw = 0.5 * (tpr_te + tnr_dw_te)
        te_im = 0.5 * (tpr_te + tnr_im_te)
        te_gen = 0.5 * (tpr_te + 0.5 * (tnr_dw_te + tnr_im_te))
        te_raw_neg = 0.5 * (tpr_te + (torch.cat([dw_te, im_te]) <= 0).float().mean().item())
    return va_gen, te_gen, te_dw, te_im, te_raw_neg

def run_cfg(data, soft, n_layers, base, div, act='sin', pool_mode='none', steps=5000, seed=42, distill=0.5, dw_ratio=0.5):
    torch.manual_seed(seed)
    scale = 1.0 / div
    m = Conv3x3Tiny(n_layers=n_layers, base=base, scale=scale, act=act, pool_mode=pool_mode)
    opt = torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    warmup = int(0.2 * steps)
    best_va, best_w = 0.0, None
    t0 = time.time()
    n_dw = int(64 * dw_ratio)
    n_im = 64 - n_dw
    for step in range(steps):
        m.train()
        pi = torch.randint(len(data['pos_tr']), (64,))
        di = torch.randint(len(data['dw_tr']), (n_dw,))
        ii = torch.randint(len(data['im_tr']), (n_im,))
        xb = torch.cat([data['pos_tr'][pi], data['dw_tr'][di], data['im_tr'][ii]], 0)
        yb_hard = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        yb_soft = torch.cat([soft['pos_tr'][pi], soft['dw_tr'][di], soft['im_tr'][ii]], 0)
        yb = (1.0 - distill) * yb_hard + distill * yb_soft
        fl = torch.rand(128) < 0.5
        xb[fl] = xb[fl].flip(-1)
        use_q = (step >= warmup)
        out = m(xb, quant=use_q)
        temp = 6.0 if n_layers == 5 else (2.5 if pool_mode == 'sum' else 6.0)
        loss = F.binary_cross_entropy_with_logits(out * temp, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if use_q and (step + 1) % 250 == 0:
            va_gen, _, _, _, _ = eval_all(m, data)
            if va_gen > best_va:
                best_va = va_gen
                best_w = m.w.detach().clone()
    if best_w is not None:
        m.w.data.copy_(best_w)
    va_gen, te_gen, te_dw, te_im, te_raw = eval_all(m, data)
    wpb = {2: 6, 3: 4, 4: 3}[base]
    nw = m.w.numel()
    wb = math.ceil(nw / wpb)
    # Approximate total bytes
    base_code = 154 if n_layers == 5 else (164 if pool_mode == 'sum' else 165)
    if base == 2 and n_layers == 4: base_code -= 4 # exact div by 6
    tot_b = base_code + wb
    print(f"L={n_layers} b={base} k/{div} {act:4s} {pool_mode:4s} | W={nw:3d} ~{tot_b:3d}B | val={va_gen*100:.2f}% | TEST gen={te_gen*100:.2f}% (DW={te_dw*100:.2f}%, ImNet={te_im*100:.2f}%, allNeg={te_raw*100:.2f}%) [{time.time()-t0:.1f}s]")

if __name__ == '__main__':
    data = load_general_data()
    soft = get_teacher_probs(data)
    print("\n=== SWEEP ON GENERAL CAT vs (DOG + WILDLIFE + IMAGENETTE) WITH DISTILLATION ===")
    for cfg in [
        # 5-layer binary (~214B!) across scales k/2, k/3, k/4, k/5
        (5, 2, 2, 'sin',  'none'),
        (5, 2, 3, 'sin',  'none'),
        (5, 2, 4, 'sin',  'none'),
        (5, 2, 5, 'sin',  'none'),
        (5, 2, 3, 'tanh', 'none'),
        # 5-layer ternary (~242B!) across scales k/2, k/3, k/4, k/5
        (5, 3, 2, 'sin',  'none'),
        (5, 3, 3, 'sin',  'none'),
        (5, 3, 4, 'sin',  'none'),
        (5, 3, 5, 'sin',  'none'),
        (5, 3, 3, 'tanh', 'none'),
        # 4-layer binary (~207B!) and ternary (~233B!)
        (4, 2, 3, 'sin',  'sum'),
        (4, 3, 3, 'sin',  'sum'),
        (4, 3, 3, 'sin',  'amax'),
    ]:
        run_cfg(data, soft, *cfg, steps=3500, seed=42)
