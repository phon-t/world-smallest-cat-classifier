import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

ox_tr = torch.load('data/cache_oxford_trainval.pt', weights_only=True)
ox_te = torch.load('data/cache_oxford_test.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)
cvd   = torch.load('data/cache_cats_vs_dogs.pt', weights_only=True)

def best_bal(po, no):
    y = torch.cat([torch.ones_like(po), torch.zeros_like(no)]).numpy()
    s = torch.cat([po, no]).numpy()
    auc = roc_auc_score(y, s)
    lo, hi = float(s.min()), float(s.max())
    best, bt = 0.0, 0.0
    for t in torch.linspace(lo, hi, 201):
        b = 0.5 * ((po > t).float().mean().item() + (no <= t).float().mean().item())
        if b > best:
            best, bt = b, t.item()
    return best, auc, bt

class TinyCatNet(nn.Module):
    def __init__(self, C=9, res=32, act='sin', mode='divam', use_res=False, scale_init=0.35):
        super().__init__()
        self.C = C
        self.res = res
        self.act = act
        self.mode = mode
        self.use_res = use_res
        self.n_layers = 5 if res == 32 else 6
        n_out = (self.n_layers - 1) * C + 1
        if mode == 'divam':
            self.w = nn.Parameter(torch.randn(n_out, C, 1, 3) * scale_init)
        elif mode == 'divam_3x1_1x3_nobias':
            self.w = nn.Parameter(torch.randn(n_out, C, 1, 3) * scale_init)
        elif mode == 'divam_wide_pool':
            # 2 convs per spatial scale before pool? No, keep ultra compact!
            self.w = nn.Parameter(torch.randn(n_out, C, 1, 3) * scale_init)
        self.thresh = nn.Parameter(torch.tensor(0.0))

    def _act(self, x):
        if self.act == 'sin': return x.sin()
        if self.act == 'tanh': return x.tanh()
        if self.act == 'gelu': return F.gelu(x)
        if self.act == 'silu': return F.silu(x)
        if self.act == 'cos': return x.cos()
        return x.sin()

    def forward(self, x):
        # Expand 3 -> C channels
        if self.C == 6:
            x = torch.cat([x, 1.0 - x], 1)
        elif self.C == 9:
            x = torch.cat([x, 1.0 - x, x.mT], 1)
        elif self.C == 12:
            x = torch.cat([x, 1.0 - x, x.mT, 1.0 - x.mT], 1)
        elif self.C == 3:
            pass

        ws = self.w.split(self.C)
        for i, k in enumerate(ws):
            y = F.conv2d(x, k, None, 1, (0, 1))
            if self.use_res and y.shape == x.shape:
                y = y + x
            y = F.max_pool2d(y, 2)
            # Note: for non-monotonic or bounded activations, applying on all layers is identical to Divam
            x = self._act(y).mT if (i < len(ws) - 1 or self.act in ('sin', 'tanh')) else y.mT
        return x.reshape(-1)

def run_test(label, pos_tr, neg_tr, pos_te, neg_te, C=9, res=32, act='sin', use_res=False, steps=4000, lr=0.015, aug=True):
    torch.manual_seed(42)
    m = TinyCatNet(C=C, res=res, act=act, use_res=use_res)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    best_b = 0.0
    for step in range(steps):
        m.train()
        pi = torch.randint(len(pos_tr), (64,))
        ni = torch.randint(len(neg_tr), (64,))
        xb = torch.cat([pos_tr[pi], neg_tr[ni]], 0)
        yb = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        if aug:
            fl = torch.rand(128) < 0.5
            xb[fl] = xb[fl].flip(-1)
            # random brightness/contrast
            scale = 0.85 + 0.3 * torch.rand(128, 1, 1, 1)
            shift = -0.08 + 0.16 * torch.rand(128, 1, 1, 1)
            xb = (xb * scale + shift).clamp(0, 1)
        out = m(xb)
        loss = F.binary_cross_entropy_with_logits((out - m.thresh) * 6.0, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (step + 1) % 1000 == 0:
            m.eval()
            with torch.no_grad():
                b, auc, _ = best_bal(m(pos_te), m(neg_te))
                best_b = max(best_b, b)
    m.eval()
    with torch.no_grad():
        po, no = m(pos_te), m(neg_te)
        b, auc, t = best_bal(po, no)
        best_b = max(best_b, b)
    print(f"{label:38s} | W={m.w.numel():4d} | bal={b*100:.2f}% (best={best_b*100:.2f}%) AUC={auc*100:.2f}% [{time.time()-t0:.1f}s]")

if __name__ == '__main__':
    # 1. Compare Ox-only vs Ox+CvD on 32x32
    ox_pos_32 = ox_tr['x32'][ox_tr['y']==1].float()/255
    all_pos_32 = torch.cat([ox_tr['x32'][ox_tr['y']==1], cvd['x32'][cvd['raw_label']==0]], 0).float()/255
    im_neg_32 = im_tr['x32'].float()/255
    pos_te_32 = ox_te['x32'][ox_te['y']==1].float()/255
    neg_te_32 = im_te['x32'].float()/255
    neg_te_32_nodog = im_te['x32'][im_te['cls']!=1].float()/255
    im_neg_32_nodog = im_tr['x32'][im_tr['cls']!=1].float()/255

    run_test("OxOnly  C=6  32 sin",       ox_pos_32,  im_neg_32, pos_te_32, neg_te_32, C=6,  res=32, act='sin',  steps=3000)
    run_test("Ox+CvD  C=6  32 sin",       all_pos_32, im_neg_32, pos_te_32, neg_te_32, C=6,  res=32, act='sin',  steps=3000)
    run_test("Ox+CvD  C=6  32 sin +RES",  all_pos_32, im_neg_32, pos_te_32, neg_te_32, C=6,  res=32, act='sin',  use_res=True, steps=3000)
    run_test("Ox+CvD  C=9  32 sin",       all_pos_32, im_neg_32, pos_te_32, neg_te_32, C=9,  res=32, act='sin',  steps=3000)
    run_test("Ox+CvD  C=9  32 sin +RES",  all_pos_32, im_neg_32, pos_te_32, neg_te_32, C=9,  res=32, act='sin',  use_res=True, steps=3000)
    run_test("Ox+CvD  C=9  32 gelu +RES", all_pos_32, im_neg_32, pos_te_32, neg_te_32, C=9,  res=32, act='gelu', use_res=True, steps=3000)
    run_test("Ox+CvD  C=12 32 sin +RES",  all_pos_32, im_neg_32, pos_te_32, neg_te_32, C=12, res=32, act='sin',  use_res=True, steps=3000)
    run_test("NoDog   C=9  32 sin +RES",  all_pos_32, im_neg_32_nodog, pos_te_32, neg_te_32_nodog, C=9, res=32, act='sin', use_res=True, steps=3000)
    run_test("OxOnly  C=9  32 sin +RES",  ox_pos_32,  im_neg_32, pos_te_32, neg_te_32, C=9,  res=32, act='sin',  use_res=True, steps=3000)
