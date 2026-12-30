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

def forward_exact(x, q_int, scale):
    # q_int: (13, 3, 3, 3) float tensor of exact discrete values
    w = q_int * scale
    for k in w.split(3):
        x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
    return x.reshape(-1)

class CategoricalQuantNet(nn.Module):
    def __init__(self, vals, scale):
        super().__init__()
        self.register_buffer('vals', torch.tensor(vals, dtype=torch.float32))
        self.scale = scale
        # 13 filters x 3 x 3 x 3 = 351 weights, K choices each
        self.logits = nn.Parameter(torch.randn(13, 3, 3, 3, len(vals)) * 0.3)

    def get_w(self, tau=1.0, hard=False):
        probs = F.softmax(self.logits / tau, dim=-1)
        w_soft = (probs * self.vals).sum(dim=-1)
        if not hard:
            return w_soft * self.scale
        idx = self.logits.argmax(dim=-1)
        w_hard = self.vals[idx]
        return (w_soft + (w_hard - w_soft).detach()) * self.scale

    def get_discrete(self):
        return self.vals[self.logits.argmax(dim=-1)].detach().clone()

    def forward(self, x, tau=1.0, hard=False):
        w = self.get_w(tau=tau, hard=hard)
        for k in w.split(3):
            x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
        return x.reshape(-1)

def eval_q(q_int, scale, data, thresh=0.0):
    with torch.no_grad():
        p_va  = forward_exact(data['pos_va'], q_int, scale)
        dw_va = forward_exact(data['dw_va'],  q_int, scale)
        im_va = forward_exact(data['im_va'],  q_int, scale)
        va_tpr = (p_va > thresh).float().mean().item()
        va_dw  = (dw_va <= thresh).float().mean().item()
        va_im  = (im_va <= thresh).float().mean().item()
        va_gen = 0.5 * (va_tpr + 0.5 * (va_dw + va_im))
        va_dw_bal = 0.5 * (va_tpr + va_dw)
        va_im_bal = 0.5 * (va_tpr + va_im)

        p_te  = forward_exact(data['pos_te'], q_int, scale)
        dw_te = forward_exact(data['dw_te'],  q_int, scale)
        im_te = forward_exact(data['im_te'],  q_int, scale)
        te_tpr = (p_te > thresh).float().mean().item()
        te_dw_s = (dw_te <= thresh).float().mean().item()
        te_im_s = (im_te <= thresh).float().mean().item()
        te_gen = 0.5 * (te_tpr + 0.5 * (te_dw_s + te_im_s))
        te_dw_bal = 0.5 * (te_tpr + te_dw_s)
        te_im_bal = 0.5 * (te_tpr + te_im_s)
        te_all_neg = 0.5 * (te_tpr + (torch.cat([dw_te, im_te]) <= thresh).float().mean().item())
    return {
        'va_gen': va_gen, 'va_dw': va_dw_bal, 'va_im': va_im_bal,
        'te_gen': te_gen, 'te_dw': te_dw_bal, 'te_im': te_im_bal, 'te_all': te_all_neg,
        'te_tpr': te_tpr, 'te_dw_s': te_dw_s, 'te_im_s': te_im_s,
    }

def coordinate_descent(q_init, vals, scale, data, soft, max_sweeps=10, thresh=0.0, avoid_v11=False):
    # Fast exact discrete coordinate descent using ONLY training data!
    # Subsample a fixed large balanced training set (all 4522 cats + 2261 dw + 2261 im = 9044 imgs)
    g = torch.Generator().manual_seed(99)
    n_pos = len(data['pos_tr'])
    di = torch.randperm(len(data['dw_tr']), generator=g)[:n_pos // 2]
    ii = torch.randperm(len(data['im_tr']), generator=g)[:n_pos // 2]
    X_cd = torch.cat([data['pos_tr'], data['dw_tr'][di], data['im_tr'][ii]], 0)
    y_hard = torch.cat([torch.ones(n_pos), torch.zeros(len(di) + len(ii))], 0)
    y_soft = torch.cat([soft['pos_tr'], soft['dw_tr'][di], soft['im_tr'][ii]], 0)
    y_cd = 0.6 * y_hard + 0.4 * y_soft

    q = q_init.clone()
    best_q = q.clone()
    best_va = eval_q(q, scale, data, thresh)['va_gen']

    # Precompute layer-by-layer cached activations for blazing fast coordinate descent!
    def run_from_layer(act_in, q_cur, start_layer):
        x = act_in
        ws = (q_cur * scale).split(3)
        for li in range(start_layer, 5):
            x = F.max_pool2d(F.conv2d(x, ws[li], None, 1, 1), 2).sin()
        return x.reshape(-1)

    def get_loss(out):
        return F.binary_cross_entropy_with_logits((out - thresh) * 6.0, y_cd).item()

    # Check if avoiding v=11 (backslash in ternary encoding with [1:] prefix):
    # In flat array of length 352 = [pad_w0, q_flat[0..350]], byte b has indices (4b, 4b+1, 4b+2, 4b+3)
    # So q_flat index idx corresponds to flat pos = idx + 1, byte = (idx + 1) // 4, slot = (idx + 1) % 4
    def violates_v11(q_flat, idx, new_val):
        if not avoid_v11:
            return False
        pos = idx + 1
        b = pos // 4
        if b == 0:
            return False # pad_w0 can always be chosen to avoid 11!
        base_idx = b * 4 - 1
        w4 = [int(q_flat[base_idx + s].item()) for s in range(4)]
        w4[pos % 4] = int(new_val)
        v = (w4[0]+1)*1 + (w4[1]+1)*3 + (w4[2]+1)*9 + (w4[3]+1)*27
        return v == 11

    with torch.no_grad():
        cur_loss = get_loss(forward_exact(X_cd, q, scale))
        for sweep in range(max_sweeps):
            changes = 0
            # Sweep from deep layers (fast!) to shallow layers (L=4, 3, 2, 1, 0)
            for li in [4, 3, 2, 1, 0]:
                # Compute input activation to layer li ONCE
                x_in = X_cd
                ws = (q * scale).split(3)
                for lj in range(li):
                    x_in = F.max_pool2d(F.conv2d(x_in, ws[lj], None, 1, 1), 2).sin()
                r0 = li * 3
                r1 = min(r0 + 3, 13)
                for r in range(r0, r1):
                    for c in range(3):
                        for kh in range(3):
                            for kw in range(3):
                                flat_idx = ((r * 3 + c) * 3 + kh) * 3 + kw
                                orig = q[r, c, kh, kw].item()
                                best_v, best_l = orig, cur_loss
                                q_flat = q.view(-1)
                                for v in vals:
                                    if v == orig:
                                        continue
                                    if violates_v11(q_flat, flat_idx, v):
                                        continue
                                    q[r, c, kh, kw] = v
                                    l = get_loss(run_from_layer(x_in, q, li))
                                    if l < best_l - 1e-6:
                                        best_l = l
                                        best_v = v
                                q[r, c, kh, kw] = best_v
                                if best_v != orig:
                                    cur_loss = best_l
                                    changes += 1
            res = eval_q(q, scale, data, thresh)
            if res['va_gen'] > best_va:
                best_va = res['va_gen']
                best_q = q.clone()
            print(f"    CD sweep {sweep+1}: changes={changes:3d} tr_loss={cur_loss:.4f} val={res['va_gen']*100:.2f}% test={res['te_gen']*100:.2f}% (DW={res['te_dw']*100:.2f}%, ImNet={res['te_im']*100:.2f}%)")
            if changes == 0:
                break
    return best_q, best_va

def train_categorical(vals, scale, data, soft, steps=5500, seed=0, distill=0.45):
    torch.manual_seed(seed)
    m = CategoricalQuantNet(vals, scale)
    opt = torch.optim.AdamW(m.parameters(), lr=0.06, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.003)
    best_va, best_q = 0.0, None
    t0 = time.time()
    for step in range(steps):
        m.train()
        frac = step / steps
        # Smooth exponential temperature annealing 1.8 -> 0.06
        tau = 1.8 * ((0.06 / 1.8) ** frac)
        hard = (frac >= 0.72)
        pi = torch.randint(len(data['pos_tr']), (64,))
        di = torch.randint(len(data['dw_tr']), (32,))
        ii = torch.randint(len(data['im_tr']), (32,))
        xb = torch.cat([data['pos_tr'][pi], data['dw_tr'][di], data['im_tr'][ii]], 0)
        yb_h = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        yb_s = torch.cat([soft['pos_tr'][pi], soft['dw_tr'][di], soft['im_tr'][ii]], 0)
        yb = (1.0 - distill) * yb_h + distill * yb_s
        # Augmentation: hflip + mild random 1-pixel shift + mild brightness jitter
        fl = torch.rand(128) < 0.5
        xb[fl] = xb[fl].flip(-1)
        if torch.rand(1) < 0.5:
            dx = int(torch.randint(-1, 2, (1,)).item())
            dy = int(torch.randint(-1, 2, (1,)).item())
            xb = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
        out = m(xb, tau=tau, hard=hard)
        loss = F.binary_cross_entropy_with_logits(out * 6.0, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if frac >= 0.55 and (step + 1) % 250 == 0:
            q = m.get_discrete()
            res = eval_q(q, scale, data, 0.0)
            if res['va_gen'] > best_va:
                best_va = res['va_gen']
                best_q = q
    res = eval_q(best_q, scale, data, 0.0)
    print(f"  seed={seed:2d} | val={res['va_gen']*100:.2f}% | TEST gen={res['te_gen']*100:.2f}% (DW={res['te_dw']*100:.2f}%, ImNet={res['te_im']*100:.2f}%, allNeg={res['te_all']*100:.2f}%) [{time.time()-t0:.1f}s]")
    return best_q, res

if __name__ == '__main__':
    data = load_general_data()

    print("=== 1. TERNARY (242 BYTES!) conv3x3 C=3 k/3 — CATEGORICAL QAT (6 seeds) ===")
    candidates = []
    for seed in range(6):
        q, res = train_categorical([-1.0, 0.0, 1.0], 1.0/3.0, data, soft, steps=5000, seed=seed)
        candidates.append((res['va_gen'], seed, q, res))
    candidates.sort(key=lambda x: -x[0])

    print("\n=== 2. EXACT DISCRETE COORDINATE DESCENT ON TOP 2 TERNARY SEEDS ===")
    best_overall = None
    for rank, (va, seed, q, res) in enumerate(candidates[:2]):
        print(f"  Polishing rank {rank+1} (seed={seed}, init val={va*100:.2f}%):")
        q_cd, va_cd = coordinate_descent(q, [-1.0, 0.0, 1.0], 1.0/3.0, data, soft, max_sweeps=6, thresh=0.0, avoid_v11=True)
        res_cd = eval_q(q_cd, 1.0/3.0, data, 0.0)
        print(f"  --> FINAL seed={seed}: val={res_cd['va_gen']*100:.2f}% | TEST gen={res_cd['te_gen']*100:.2f}% (DW={res_cd['te_dw']*100:.2f}%, ImNet={res_cd['te_im']*100:.2f}%, allNeg={res_cd['te_all']*100:.2f}%)")
        if best_overall is None or res_cd['va_gen'] > best_overall[0]:
            best_overall = (res_cd['va_gen'], q_cd, res_cd, seed)

    torch.save({'q': best_overall[1], 'scale': 1.0/3.0, 'res': best_overall[2], 'seed': best_overall[3]}, 'data/best_ternary_242b.pt')
    print("\nSaved data/best_ternary_242b.pt!")
