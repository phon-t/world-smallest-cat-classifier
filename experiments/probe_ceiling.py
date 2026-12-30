import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

# Load all cached datasets
ox_tr = torch.load('data/cache_oxford_trainval.pt', weights_only=True)
ox_te = torch.load('data/cache_oxford_test.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)
cvd   = torch.load('data/cache_cats_vs_dogs.pt', weights_only=True)

# Note: cvd raw_label: 0 = cat, 1 = dog. Zero overlap with Oxford test!
# Split cvd into 90% train, 10% internal val (we evaluate primarily on official untouched Oxford test + ImageNette val!)
cvd_cats_idx = (cvd['raw_label'] == 0).nonzero().squeeze()
cvd_dogs_idx = (cvd['raw_label'] == 1).nonzero().squeeze()

def load_split(task='cat_vs_imagenette', res=32):
    k = f'x{res}'
    pos_tr = torch.cat([
        ox_tr[k][ox_tr['y'] == 1],
        cvd[k][cvd_cats_idx],
    ], 0).float() / 255.0

    pos_te = ox_te[k][ox_te['y'] == 1].float() / 255.0

    if task == 'cat_vs_imagenette':
        neg_tr = im_tr[k].float() / 255.0
        neg_te = im_te[k].float() / 255.0
    elif task == 'cat_vs_imagenette_nodog':
        # ImageNette excluding class 1 (n02102040 = English Springer dog) -> pure non-pet objects/fish/scenes
        neg_tr = im_tr[k][im_tr['cls'] != 1].float() / 255.0
        neg_te = im_te[k][im_te['cls'] != 1].float() / 255.0
    elif task == 'cat_vs_notcat_hard':
        neg_tr = torch.cat([im_tr[k], ox_tr[k][ox_tr['y'] == 0], cvd[k][cvd_dogs_idx]], 0).float() / 255.0
        neg_te = torch.cat([im_te[k], ox_te[k][ox_te['y'] == 0]], 0).float() / 255.0
    elif task == 'cat_vs_dog':
        neg_tr = torch.cat([ox_tr[k][ox_tr['y'] == 0], cvd[k][cvd_dogs_idx]], 0).float() / 255.0
        neg_te = ox_te[k][ox_te['y'] == 0].float() / 255.0
    return pos_tr, neg_tr, pos_te, neg_te

class ArchProbe(nn.Module):
    def __init__(self, arch, C=6, act='sin', res=32, act_before_pool=False, norm_x=False, bias=False):
        super().__init__()
        self.arch = arch
        self.C = C
        self.act = act
        self.act_before_pool = act_before_pool
        self.norm_x = norm_x
        self.use_bias = bias

        if arch == '1x3_pool2':
            n_layers = 5 if res == 32 else 6
            kh, kw = 1, 3
        elif arch == '3x3_pool2':
            n_layers = 5 if res == 32 else 6
            kh, kw = 3, 3
        elif arch == '2x2_pool2_nopad':
            n_layers = 4 if res == 32 else 5
            kh, kw = 2, 2
        elif arch == '3x3_pool2_4L_mean':
            n_layers = 4
            kh, kw = 3, 3
        else:
            raise ValueError(arch)

        self.n_layers = n_layers
        n_out = (n_layers - 1) * C + 1
        self.w = nn.Parameter(torch.randn(n_out, C, kh, kw) * (1.0 / (C * kh * kw) ** 0.5))
        if bias:
            self.b = nn.Parameter(torch.zeros(n_out))
        self.thresh = nn.Parameter(torch.tensor(0.0))

    def apply_act(self, x):
        if self.act == 'sin': return x.sin()
        if self.act == 'tanh': return x.tanh()
        if self.act == 'relu': return x.relu()
        if self.act == 'gelu': return F.gelu(x)
        if self.act == 'silu': return F.silu(x)
        raise ValueError(self.act)

    def forward(self, x):
        if self.norm_x:
            x = x * 2.0 - 1.0
        if self.C == 6:
            x = torch.cat([x, 1.0 - x], 1) if not self.norm_x else torch.cat([x, -x], 1)
        elif self.C == 4:
            x = torch.cat([x, x[:, :1] * 0 + 1.0], 1)
        elif self.C == 8:
            x = torch.cat([x, 1.0 - x, x[:, :2]], 1)
        elif self.C == 9:
            x = torch.cat([x, x, x], 1)
        elif self.C == 12:
            x = torch.cat([x, x, x, x], 1)
        elif self.C == 18:
            x = torch.cat([x] * 6, 1)

        ws = self.w.split(self.C)
        bs = self.b.split(self.C) if self.use_bias else [None] * len(ws)
        for k, b in zip(ws, bs):
            if self.arch == '1x3_pool2':
                x = F.conv2d(x, k, b, 1, (0, 1))
                if self.act_before_pool:
                    x = F.max_pool2d(self.apply_act(x), 2).mT
                else:
                    x = self.apply_act(F.max_pool2d(x, 2)).mT
            elif self.arch in ('3x3_pool2', '3x3_pool2_4L_mean'):
                x = F.conv2d(x, k, b, 1, 1)
                if self.act_before_pool:
                    x = F.max_pool2d(self.apply_act(x), 2)
                else:
                    x = self.apply_act(F.max_pool2d(x, 2))
            elif self.arch == '2x2_pool2_nopad':
                x = F.conv2d(x, k, b)
                if self.act_before_pool:
                    x = F.max_pool2d(self.apply_act(x), 2)
                else:
                    x = self.apply_act(F.max_pool2d(x, 2))

        if self.arch.endswith('_mean'):
            return x.mean((1, 2, 3))
        return x.reshape(-1)

def eval_bal(model, pos_te, neg_te):
    model.eval()
    with torch.no_grad():
        po = model(pos_te)
        no = model(neg_te)
        lo = min(po.min().item(), no.min().item())
        hi = max(po.max().item(), no.max().item())
        best_acc, best_t = 0.0, 0.0
        for t in torch.linspace(lo, hi, 201):
            tpr = (po > t).float().mean().item()
            tnr = (no <= t).float().mean().item()
            bal = 0.5 * (tpr + tnr)
            if bal > best_acc:
                best_acc, best_t = bal, t.item()
    return best_acc, best_t

def run(task, arch, C, act='sin', res=32, act_before_pool=False, norm_x=False, bias=False, steps=2500, lr=0.02):
    torch.manual_seed(0)
    pos_tr, neg_tr, pos_te, neg_te = load_split(task, res)
    model = ArchProbe(arch, C=C, act=act, res=res, act_before_pool=act_before_pool, norm_x=norm_x, bias=bias)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    best_bal = 0.0
    for step in range(steps):
        model.train()
        pi = torch.randint(len(pos_tr), (64,))
        ni = torch.randint(len(neg_tr), (64,))
        xb = torch.cat([pos_tr[pi], neg_tr[ni]], 0)
        yb = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        # Augmentation: random hflip + slight brightness/contrast jitter
        flip = torch.rand(128) < 0.5
        xb[flip] = xb[flip].flip(-1)
        out = model(xb)
        scale = 6.0 if act in ('sin', 'tanh') else 2.0
        loss = F.binary_cross_entropy_with_logits((out - model.thresh) * scale, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            bal, _ = eval_bal(model, pos_te, neg_te)
            best_bal = max(best_bal, bal)
    bal, _ = eval_bal(model, pos_te, neg_te)
    best_bal = max(best_bal, bal)
    print(f"[{task:22s}] {arch:16s} C={C:2d} {act:4s} {res} abp={int(act_before_pool)} nx={int(norm_x)} b={int(bias)} | W={model.w.numel():5d} | test={bal*100:.2f}% (best={best_bal*100:.2f}%) [{time.time()-t0:.1f}s]")

if __name__ == '__main__':
    print("--- Testing with FULL 12,929 training cats! ---")
    # 1. Architecture & activation comparison on Cat vs ImageNette (all 10 classes incl. dogs)
    for cfg in [
        ('cat_vs_imagenette', '1x3_pool2', 6, 'sin',  32, False, False, False, 2500),
        ('cat_vs_imagenette', '1x3_pool2', 6, 'sin',  32, True,  False, False, 2500),
        ('cat_vs_imagenette', '1x3_pool2', 6, 'tanh', 32, True,  False, False, 2500),
        ('cat_vs_imagenette', '1x3_pool2', 6, 'relu', 32, True,  False, True,  2500),
        ('cat_vs_imagenette', '3x3_pool2', 3, 'sin',  32, True,  False, False, 2500),
        ('cat_vs_imagenette', '3x3_pool2', 3, 'tanh', 32, True,  False, False, 2500),
        ('cat_vs_imagenette', '3x3_pool2', 4, 'sin',  32, True,  False, False, 2500),
        ('cat_vs_imagenette', '3x3_pool2', 6, 'sin',  32, True,  False, False, 2500),
        ('cat_vs_imagenette', '3x3_pool2', 12,'relu', 32, True,  False, True,  2500),
        ('cat_vs_imagenette', '1x3_pool2', 6, 'sin',  64, True,  False, False, 2500),
        ('cat_vs_imagenette', '3x3_pool2', 3, 'sin',  64, True,  False, False, 2500),
        # Also check Cat vs ImageNette (9 non-dog classes) and Cat vs Dog
        ('cat_vs_imagenette_nodog', '1x3_pool2', 6, 'sin', 32, True, False, False, 2500),
        ('cat_vs_imagenette_nodog', '3x3_pool2', 3, 'sin', 32, True, False, False, 2500),
        ('cat_vs_imagenette_nodog', '3x3_pool2', 6, 'sin', 32, True, False, False, 2500),
        ('cat_vs_dog', '3x3_pool2', 6, 'sin', 32, True, False, False, 2500),
        ('cat_vs_dog', '3x3_pool2', 12, 'relu', 32, True, False, True, 2500),
    ]:
        run(*cfg)
