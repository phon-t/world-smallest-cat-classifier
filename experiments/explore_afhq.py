import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

afhq = torch.load('data/cache_afhq.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)

# Create deterministic 80/10/10 stratified split for AFHQ (seed=1337)
def make_afhq_splits(res=32):
    k = f'x{res}'
    X = afhq[k].float() / 255.0
    y = afhq['label']
    g = torch.Generator().manual_seed(1337)
    splits = {'tr': {}, 'va': {}, 'te': {}}
    for c, name in [(0, 'cat'), (1, 'dog'), (2, 'wild')]:
        idx = (y == c).nonzero().squeeze()
        perm = idx[torch.randperm(len(idx), generator=g)]
        n = len(perm)
        n_tr, n_va = int(0.8 * n), int(0.1 * n)
        splits['tr'][name] = X[perm[:n_tr]]
        splits['va'][name] = X[perm[n_tr:n_tr+n_va]]
        splits['te'][name] = X[perm[n_tr+n_va:]]
    return splits

class TinyNet(nn.Module):
    def __init__(self, arch, C=6, act='sin', res=32, input_mode='dup'):
        super().__init__()
        self.arch = arch
        self.C = C
        self.act = act
        self.input_mode = input_mode
        if arch == 'divam_1x3':
            n_layers = 5 if res == 32 else 6
            kh, kw = 1, 3
        elif arch == 'nopad_1x2':
            n_layers = 4 if res == 32 else 5
            kh, kw = 1, 2
        elif arch == 'nopad_2x2':
            n_layers = 4 if res == 32 else 5
            kh, kw = 2, 2
        elif arch == 'conv3x3':
            n_layers = 5 if res == 32 else 6
            kh, kw = 3, 3
        elif arch == 'stride2_3x3':
            n_layers = 4 if res == 32 else 5
            kh, kw = 3, 3
        elif arch == 'stride2_2x2':
            n_layers = 5 if res == 32 else 6
            kh, kw = 2, 2
        elif arch == 'mean_1x3_3L':
            n_layers = 3
            kh, kw = 1, 3
        elif arch == 'mean_2x2_3L':
            n_layers = 3
            kh, kw = 2, 2
        elif arch == 'mean_1x3_4L':
            n_layers = 4
            kh, kw = 1, 3
        else:
            raise ValueError(arch)
        n_out = (n_layers - 1) * C + 1
        self.w = nn.Parameter(torch.randn(n_out, C, kh, kw) * 0.25)
        self.thresh = nn.Parameter(torch.tensor(0.0))

    def _act(self, x):
        if self.act == 'sin': return x.sin()
        if self.act == 'tanh': return x.tanh()
        return x.sin()

    def forward(self, x):
        if self.C == 6:
            x = torch.cat([x, 1.0 - x], 1) if self.input_mode == 'inv' else torch.cat([x, x], 1)
        elif self.C == 3:
            pass
        for k in self.w.split(self.C):
            if self.arch in ('divam_1x3', 'mean_1x3_3L', 'mean_1x3_4L'):
                x = self._act(F.max_pool2d(F.conv2d(x, k, None, 1, (0, 1)), 2)).mT
            elif self.arch == 'nopad_1x2':
                x = self._act(F.max_pool2d(F.conv2d(x, k), 2)).mT
            elif self.arch in ('nopad_2x2', 'mean_2x2_3L'):
                x = self._act(F.max_pool2d(F.conv2d(x, k), 2))
            elif self.arch == 'conv3x3':
                x = self._act(F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2))
            elif self.arch in ('stride2_3x3', 'stride2_2x2'):
                x = self._act(F.conv2d(x, k, None, 2))
        if self.arch.startswith('mean_'):
            return x.mean((1, 2, 3))
        return x.reshape(-1)

def eval_on_val_test(model, pos_va, neg_va, pos_te, neg_te):
    model.eval()
    with torch.no_grad():
        pv, nv = model(pos_va), model(neg_va)
        lo, hi = min(pv.min().item(), nv.min().item()), max(pv.max().item(), nv.max().item())
        best_v, best_t = 0.0, 0.0
        for t in torch.linspace(lo, hi, 201):
            b = 0.5 * ((pv > t).float().mean().item() + (nv <= t).float().mean().item())
            if b > best_v:
                best_v, best_t = b, t.item()
        pt, nt = model(pos_te), model(neg_te)
        tpr = (pt > best_t).float().mean().item()
        tnr = (nt <= best_t).float().mean().item()
        te_bal = 0.5 * (tpr + tnr)
        y = torch.cat([torch.ones_like(pt), torch.zeros_like(nt)]).numpy()
        s = torch.cat([pt, nt]).numpy()
        auc = roc_auc_score(y, s)
    return best_v, te_bal, auc, best_t

def run_exp(task_name, pos_tr, neg_tr, pos_va, neg_va, pos_te, neg_te, arch, C, act='sin', res=32, mode='dup', steps=2500):
    torch.manual_seed(42)
    m = TinyNet(arch, C=C, act=act, res=res, input_mode=mode)
    opt = torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for step in range(steps):
        m.train()
        pi = torch.randint(len(pos_tr), (64,))
        ni = torch.randint(len(neg_tr), (64,))
        xb = torch.cat([pos_tr[pi], neg_tr[ni]], 0)
        yb = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        fl = torch.rand(128) < 0.5
        xb[fl] = xb[fl].flip(-1)
        out = m(xb)
        loss = F.binary_cross_entropy_with_logits((out - m.thresh) * 6.0, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    va_b, te_b, auc, bt = eval_on_val_test(m, pos_va, neg_va, pos_te, neg_te)
    print(f"[{task_name:18s}] {arch:12s} C={C} {act:4s} {res} {mode:3s} | W={m.w.numel():4d} | val={va_b*100:.2f}% test={te_b*100:.2f}% AUC={auc*100:.2f}% [{time.time()-t0:.1f}s]")

if __name__ == '__main__':
    sp32 = make_afhq_splits(32)
    # Task 1: AFHQ Cat vs Dog+Wild (the classic AFHQ binary Cat benchmark!)
    pos_tr, pos_va, pos_te = sp32['tr']['cat'], sp32['va']['cat'], sp32['te']['cat']
    neg_tr = torch.cat([sp32['tr']['dog'], sp32['tr']['wild']], 0)
    neg_va = torch.cat([sp32['va']['dog'], sp32['va']['wild']], 0)
    neg_te = torch.cat([sp32['te']['dog'], sp32['te']['wild']], 0)

    print("=== AFHQ: CAT vs (DOG + WILDLIFE) @ 32x32 ===")
    for arch, C, act, mode in [
        ('divam_1x3',   6, 'sin', 'dup'),
        ('divam_1x3',   6, 'sin', 'inv'),
        ('divam_1x3',   3, 'sin', 'dup'),
        ('nopad_1x2',   6, 'sin', 'inv'),
        ('nopad_1x2',   3, 'sin', 'dup'),
        ('nopad_2x2',   3, 'sin', 'dup'),
        ('conv3x3',     3, 'sin', 'dup'),
        ('mean_1x3_3L', 6, 'sin', 'inv'),
        ('mean_1x3_4L', 6, 'sin', 'inv'),
        ('mean_2x2_3L', 3, 'sin', 'dup'),
    ]:
        run_exp('AFHQ_Cat_vs_DW', pos_tr, neg_tr, pos_va, neg_va, pos_te, neg_te, arch, C, act, 32, mode, steps=2500)

    # Task 2: AFHQ Cat vs ALL (Dog + Wild + ImageNette) @ 32x32!
    im_tr_x = im_tr['x32'].float() / 255.0
    im_te_x = im_te['x32'].float() / 255.0
    # split im_te into val/test? Actually use half im_te for val threshold, or train on im_tr and split im_tr 90/10 for val, keeping ALL im_te as untouched test!
    n_im_va = int(0.1 * len(im_tr_x))
    neg_tr_all = torch.cat([neg_tr, im_tr_x[:-n_im_va]], 0)
    neg_va_all = torch.cat([neg_va, im_tr_x[-n_im_va:]], 0)
    neg_te_all = torch.cat([neg_te, im_te_x], 0)

    print("\n=== GENERAL: AFHQ CAT vs (DOG + WILDLIFE + IMAGENETTE) @ 32x32 ===")
    for arch, C, act, mode in [
        ('divam_1x3',   6, 'sin', 'dup'),
        ('divam_1x3',   6, 'sin', 'inv'),
        ('divam_1x3',   3, 'sin', 'dup'),
        ('nopad_1x2',   6, 'sin', 'inv'),
        ('nopad_2x2',   3, 'sin', 'dup'),
        ('conv3x3',     3, 'sin', 'dup'),
    ]:
        run_exp('Cat_vs_DW+ImNet', pos_tr, neg_tr_all, pos_va, neg_va_all, pos_te, neg_te_all, arch, C, act, 32, mode, steps=2500)
