import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

afhq  = torch.load('data/cache_afhq.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)
soft  = torch.load('data/teacher_soft_general.pt', weights_only=True)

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

    return {
        'pos_tr': sp['tr']['cat'], 'pos_va': sp['va']['cat'], 'pos_te': sp['te']['cat'],
        'dw_tr':  torch.cat([sp['tr']['dog'], sp['tr']['wild']], 0),
        'dw_va':  torch.cat([sp['va']['dog'], sp['va']['wild']], 0),
        'dw_te':  torch.cat([sp['te']['dog'], sp['te']['wild']], 0),
        'im_tr':  im_tr_x[:-n_im_va], 'im_va': im_tr_x[-n_im_va:], 'im_te': im_te_x,
    }

def forward_exact(x, q_int, scale):
    w = q_int * scale
    for k in w.split(3):
        x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
    return x.reshape(-1)

def eval_q(q_int, scale, data, thresh=0.0):
    with torch.no_grad():
        p_va  = forward_exact(data['pos_va'], q_int, scale)
        dw_va = forward_exact(data['dw_va'],  q_int, scale)
        im_va = forward_exact(data['im_va'],  q_int, scale)
        va_tpr = (p_va > thresh).float().mean().item()
        va_dw_s = (dw_va <= thresh).float().mean().item()
        va_im_s = (im_va <= thresh).float().mean().item()
        va_gen = 0.5 * (va_tpr + 0.5 * (va_dw_s + va_im_s))

        p_te  = forward_exact(data['pos_te'], q_int, scale)
        dw_te = forward_exact(data['dw_te'],  q_int, scale)
        im_te = forward_exact(data['im_te'],  q_int, scale)
        te_tpr = (p_te > thresh).float().mean().item()
        te_dw_s = (dw_te <= thresh).float().mean().item()
        te_im_s = (im_te <= thresh).float().mean().item()
        te_gen = 0.5 * (te_tpr + 0.5 * (te_dw_s + te_im_s))
        te_dw  = 0.5 * (te_tpr + te_dw_s)
        te_im  = 0.5 * (te_tpr + te_im_s)
        te_all = 0.5 * (te_tpr + (torch.cat([dw_te, im_te]) <= thresh).float().mean().item())
        y_all = torch.cat([torch.ones_like(p_te), torch.zeros_like(dw_te), torch.zeros_like(im_te)]).numpy()
        s_all = torch.cat([p_te, dw_te, im_te]).numpy()
        auc = roc_auc_score(y_all, s_all)
    return {
        'va_gen': va_gen, 'te_gen': te_gen, 'te_dw': te_dw, 'te_im': te_im,
        'te_all': te_all, 'auc': auc, 'te_tpr': te_tpr, 'te_dw_s': te_dw_s, 'te_im_s': te_im_s
    }

class ProgSTEConv3x3(nn.Module):
    def __init__(self, base=3, scale=1/3):
        super().__init__()
        self.base = base
        self.scale = scale
        # Latent weights in unscaled grid units: [-1, 1] for base=3, [-1.5, 1.5] for base=4
        self.w = nn.Parameter(torch.randn(13, 3, 3, 3) * (0.65 if base == 3 else 0.9))
        self.log_temp = nn.Parameter(torch.tensor(math.log(6.0)))

    def quant_grid(self, w):
        if self.base == 3:
            return w.round().clamp(-1.0, 1.0)
        elif self.base == 4:
            return (w - 0.5).round().clamp(-2.0, 1.0) + 0.5
        raise ValueError(self.base)

    def forward(self, x, alpha=1.0):
        # Progressive soft-to-hard STE!
        # Clamp latent weights softly to grid range
        lim = 1.25 if self.base == 3 else 1.75
        wc = self.w.clamp(-lim, lim)
        q = self.quant_grid(wc)
        q_ste = wc + (q - wc).detach()
        w_eff = ((1.0 - alpha) * wc + alpha * q_ste) * self.scale
        for k in w_eff.split(3):
            x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
        return x.reshape(-1)

import math

def train_one(data, base=3, div=3, steps=5500, seed=0, distill=0.45, lr=0.04):
    torch.manual_seed(seed)
    scale = 1.0 / div
    m = ProgSTEConv3x3(base=base, scale=scale)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.03)
    best_va, best_q = 0.0, None
    t0 = time.time()
    for step in range(steps):
        m.train()
        frac = step / steps
        # Progressive alpha: 0 for first 15%, ramp 0->1 over 15%..45%, pure STE 1.0 for 45%..100%
        if frac < 0.15:
            alpha = 0.0
        elif frac < 0.45:
            alpha = (frac - 0.15) / 0.30
        else:
            alpha = 1.0

        pi = torch.randint(len(data['pos_tr']), (64,))
        di = torch.randint(len(data['dw_tr']), (32,))
        ii = torch.randint(len(data['im_tr']), (32,))
        xb = torch.cat([data['pos_tr'][pi], data['dw_tr'][di], data['im_tr'][ii]], 0)
        yb_h = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        yb_s = torch.cat([soft['pos_tr'][pi], soft['dw_tr'][di], soft['im_tr'][ii]], 0)
        yb = (1.0 - distill) * yb_h + distill * yb_s
        fl = torch.rand(128) < 0.5
        xb[fl] = xb[fl].flip(-1)

        out = m(xb, alpha=alpha)
        temp = m.log_temp.exp().clamp(3.0, 14.0)
        loss = F.binary_cross_entropy_with_logits(out * temp, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        if frac >= 0.45 and (step + 1) % 250 == 0:
            q = m.quant_grid(m.w.detach())
            res = eval_q(q, scale, data, 0.0)
            if res['va_gen'] > best_va:
                best_va = res['va_gen']
                best_q = q.clone()

    res = eval_q(best_q, scale, data, 0.0)
    print(f"  seed={seed:2d} (b={base} k/{div}) | val={res['va_gen']*100:.2f}% | TEST gen={res['te_gen']*100:.2f}% (DW={res['te_dw']*100:.2f}%, ImNet={res['te_im']*100:.2f}%, allNeg={res['te_all']*100:.2f}%, AUC={res['auc']*100:.2f}%) [{time.time()-t0:.1f}s]")
    return best_q, res

def fast_coord_descent(q_init, vals, scale, data, max_sweeps=6, avoid_v11=True):
    # Use 3,072 balanced train images (1536 cats, 768 dw, 768 im) — fast & generalizes well!
    g = torch.Generator().manual_seed(777)
    pi = torch.randperm(len(data['pos_tr']), generator=g)[:1536]
    di = torch.randperm(len(data['dw_tr']), generator=g)[:768]
    ii = torch.randperm(len(data['im_tr']), generator=g)[:768]
    X_cd = torch.cat([data['pos_tr'][pi], data['dw_tr'][di], data['im_tr'][ii]], 0)
    y_h = torch.cat([torch.ones(1536), torch.zeros(1536)], 0)
    y_s = torch.cat([soft['pos_tr'][pi], soft['dw_tr'][di], soft['im_tr'][ii]], 0)
    y_cd = 0.6 * y_h + 0.4 * y_s

    q = q_init.clone()
    # First: if any byte currently has v == 11 (backslash), fix it immediately!
    def check_byte_v(q_flat, b):
        base_idx = b * 4 - 1
        w4 = [int(q_flat[base_idx + s].item()) for s in range(4)]
        return (w4[0]+1)*1 + (w4[1]+1)*3 + (w4[2]+1)*9 + (w4[3]+1)*27

    def violates_v11(q_flat, idx, new_val):
        if not avoid_v11:
            return False
        pos = idx + 1
        b = pos // 4
        if b == 0:
            return False
        base_idx = b * 4 - 1
        w4 = [int(q_flat[base_idx + s].item()) for s in range(4)]
        w4[pos % 4] = int(new_val)
        return ((w4[0]+1)*1 + (w4[1]+1)*3 + (w4[2]+1)*9 + (w4[3]+1)*27) == 11

    def run_from(x_in, q_cur, start_l):
        x = x_in
        ws = (q_cur * scale).split(3)
        for li in range(start_l, 5):
            x = F.max_pool2d(F.conv2d(x, ws[li], None, 1, 1), 2).sin()
        return x.reshape(-1)

    def get_loss(out):
        return F.binary_cross_entropy_with_logits(out * 7.0, y_cd).item()

    with torch.no_grad():
        # Fix any existing v==11 bytes first (choose best single-weight tweak)
        if avoid_v11:
            qf = q.view(-1)
            for b in range(1, 88):
                if check_byte_v(qf, b) == 11:
                    best_l, best_s, best_v = 1e9, 0, 0.0
                    base_idx = b * 4 - 1
                    for s in range(4):
                        orig = qf[base_idx + s].item()
                        for v in vals:
                            if v == orig: continue
                            qf[base_idx + s] = v
                            l = get_loss(forward_exact(X_cd, q, scale))
                            if l < best_l:
                                best_l, best_s, best_v = l, s, v
                        qf[base_idx + s] = orig
                    qf[base_idx + best_s] = best_v

        best_q = q.clone()
        best_va = eval_q(q, scale, data, 0.0)['va_gen']
        cur_loss = get_loss(forward_exact(X_cd, q, scale))

        for sweep in range(max_sweeps):
            t0 = time.time()
            changes = 0
            for li in [4, 3, 2, 1, 0]:
                x_in = X_cd
                ws = (q * scale).split(3)
                for lj in range(li):
                    x_in = F.max_pool2d(F.conv2d(x_in, ws[lj], None, 1, 1), 2).sin()
                r0, r1 = li * 3, min(li * 3 + 3, 13)
                for r in range(r0, r1):
                    for c in range(3):
                        for kh in range(3):
                            for kw in range(3):
                                flat_idx = ((r * 3 + c) * 3 + kh) * 3 + kw
                                orig = q[r, c, kh, kw].item()
                                best_v, best_l = orig, cur_loss
                                qf = q.view(-1)
                                for v in vals:
                                    if v == orig: continue
                                    if violates_v11(qf, flat_idx, v): continue
                                    q[r, c, kh, kw] = v
                                    l = get_loss(run_from(x_in, q, li))
                                    if l < best_l - 1e-6:
                                        best_l, best_v = l, v
                                q[r, c, kh, kw] = best_v
                                if best_v != orig:
                                    cur_loss = best_l
                                    changes += 1
            res = eval_q(q, scale, data, 0.0)
            if res['va_gen'] >= best_va:
                best_va = res['va_gen']
                best_q = q.clone()
            print(f"    CD sweep {sweep+1}: chg={changes:3d} loss={cur_loss:.4f} val={res['va_gen']*100:.2f}% | TEST gen={res['te_gen']*100:.2f}% (DW={res['te_dw']*100:.2f}%, ImNet={res['te_im']*100:.2f}%, AUC={res['auc']*100:.2f}%) [{time.time()-t0:.1f}s]")
            if changes == 0:
                break
    return best_q

if __name__ == '__main__':
    data = load_general_data()
    print("=== PROGRESSIVE-STE TERNARY (242 BYTES!) conv3x3 C=3 k/3 — 6 SEEDS ===")
    cands = []
    for seed in [42, 0, 1, 2, 3, 4]:
        q, res = train_one(data, base=3, div=3, steps=5500, seed=seed, distill=0.45, lr=0.04)
        cands.append((res['va_gen'], seed, q, res))
    cands.sort(key=lambda x: -x[0])

    print("\n=== FAST EXACT DISCRETE COORDINATE DESCENT ON TOP 3 SEEDS ===")
    best_all = None
    for rank, (va, seed, q, res) in enumerate(cands[:3]):
        print(f"  Rank {rank+1} (seed={seed}, init val={va*100:.2f}%, test={res['te_gen']*100:.2f}%):")
        q_cd = fast_coord_descent(q, [-1.0, 0.0, 1.0], 1.0/3.0, data, max_sweeps=6, avoid_v11=True)
        res_cd = eval_q(q_cd, 1.0/3.0, data, 0.0)
        print(f"  ==> POLISHED seed={seed}: val={res_cd['va_gen']*100:.2f}% | TEST gen={res_cd['te_gen']*100:.2f}% (DW={res_cd['te_dw']*100:.2f}%, ImNet={res_cd['te_im']*100:.2f}%, allNeg={res_cd['te_all']*100:.2f}%, AUC={res_cd['auc']*100:.2f}%)")
        if best_all is None or res_cd['va_gen'] > best_all[0]:
            best_all = (res_cd['va_gen'], q_cd, res_cd, seed)

    torch.save({'q': best_all[1], 'scale': 1.0/3.0, 'res': best_all[2], 'seed': best_all[3]}, 'data/champ_ternary_242b.pt')
    print("\nSaved data/champ_ternary_242b.pt!")
