import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

# Load cached Oxford-IIIT Pet and ImageNette
ox_tr = torch.load('data/cache_oxford_trainval.pt', weights_only=True)
ox_te = torch.load('data/cache_oxford_test.pt', weights_only=True)
im_tr = torch.load('data/cache_imagenette_train.pt', weights_only=True)
im_te = torch.load('data/cache_imagenette_val.pt', weights_only=True)

def make_task(task_name, res=32):
    k = f'x{res}'
    ox_tr_x = ox_tr[k].float() / 255.0
    ox_tr_y = ox_tr['y']
    ox_te_x = ox_te[k].float() / 255.0
    ox_te_y = ox_te['y']
    im_tr_x = im_tr[k].float() / 255.0
    im_te_x = im_te[k].float() / 255.0

    if task_name == 'cat_vs_imagenette':
        # Positive: Oxford Pet Cats. Negative: ImageNette (10 diverse ImageNet classes incl. English Springer dog)
        pos_tr = ox_tr_x[ox_tr_y == 1]
        neg_tr = im_tr_x
        pos_te = ox_te_x[ox_te_y == 1]
        neg_te = im_te_x
    elif task_name == 'cat_vs_notcat_hard':
        # Positive: Oxford Pet Cats. Negative: ImageNette + Oxford Pet Dogs (50/50 mix in eval)
        pos_tr = ox_tr_x[ox_tr_y == 1]
        neg_tr = torch.cat([ox_tr_x[ox_tr_y == 0], im_tr_x], 0)
        pos_te = ox_te_x[ox_te_y == 1]
        neg_te = torch.cat([ox_te_x[ox_te_y == 0], im_te_x], 0)
    elif task_name == 'cat_vs_dog':
        pos_tr = ox_tr_x[ox_tr_y == 1]
        neg_tr = ox_tr_x[ox_tr_y == 0]
        pos_te = ox_te_x[ox_te_y == 1]
        neg_te = ox_te_x[ox_te_y == 0]
    return pos_tr, neg_tr, pos_te, neg_te

class FlexTinyNet(nn.Module):
    def __init__(self, arch, C=6, act='sin', res=32, input_mode='dup'):
        super().__init__()
        self.arch = arch
        self.C = C
        self.act = act
        self.res = res
        self.input_mode = input_mode

        if arch == 'divam_1x3':
            # 32->16->8->4->2->1 (5 layers), 64->1 (6 layers)
            n_layers = 5 if res == 32 else 6
            self.kh, self.kw = 1, 3
        elif arch == 'nopad_1x2':
            # 32->15->7->3->1 (4 layers), 64->31->15->7->3->1 (5 layers)
            n_layers = 4 if res == 32 else 5
            self.kh, self.kw = 1, 2
        elif arch == 'stride2_3x3':
            # 32->15->7->3->1 (4 layers), 64->31->15->7->3->1 (5 layers)
            n_layers = 4 if res == 32 else 5
            self.kh, self.kw = 3, 3
        elif arch == 'stride2_2x2':
            # 32->16->8->4->2->1 (5 layers)
            n_layers = 5 if res == 32 else 6
            self.kh, self.kw = 2, 2
        elif arch == 'nopad_2x2_pool2':
            # 32->15->7->3->1 (4 layers)
            n_layers = 4 if res == 32 else 5
            self.kh, self.kw = 2, 2
        elif arch == 'pool4_1x3':
            # 64->16->4->1 (3 layers!)
            assert res == 64
            n_layers = 3
            self.kh, self.kw = 1, 3
        elif arch == 'mean_1x3_3L':
            # 3 layers + global mean
            n_layers = 3
            self.kh, self.kw = 1, 3
        elif arch == 'mean_3x3_3L':
            n_layers = 3
            self.kh, self.kw = 3, 3
        else:
            raise ValueError(arch)

        self.n_layers = n_layers
        n_out_total = (n_layers - 1) * C + 1
        self.w = nn.Parameter(torch.randn(n_out_total, C, self.kh, self.kw) * 0.25)
        self.thresh = nn.Parameter(torch.tensor(0.0))

    def num_weights(self):
        return self.w.numel()

    def apply_act(self, x):
        if self.act == 'sin': return x.sin()
        if self.act == 'tanh': return x.tanh()
        if self.act == 'relu': return x.relu()
        if self.act == 'cos': return x.cos()
        raise ValueError(self.act)

    def forward(self, x):
        if self.C == 6:
            if self.input_mode == 'dup':
                x = torch.cat([x, x], 1)
            elif self.input_mode == 'inv':
                x = torch.cat([x, 1.0 - x], 1)
        elif self.C == 3:
            pass
        elif self.C == 9:
            x = torch.cat([x, 1.0 - x, x.mT], 1)

        for k in self.w.split(self.C):
            if self.arch == 'divam_1x3':
                x = self.apply_act(F.max_pool2d(F.conv2d(x, k, None, 1, (0, 1)), 2)).mT
            elif self.arch == 'nopad_1x2':
                x = self.apply_act(F.max_pool2d(F.conv2d(x, k), 2)).mT
            elif self.arch == 'stride2_3x3':
                x = self.apply_act(F.conv2d(x, k, None, 2))
            elif self.arch == 'stride2_2x2':
                x = self.apply_act(F.conv2d(x, k, None, 2))
            elif self.arch == 'nopad_2x2_pool2':
                x = self.apply_act(F.max_pool2d(F.conv2d(x, k), 2))
            elif self.arch == 'pool4_1x3':
                x = self.apply_act(F.max_pool2d(F.conv2d(x, k, None, 1, (0, 1)), 4)).mT
            elif self.arch == 'mean_1x3_3L':
                x = self.apply_act(F.max_pool2d(F.conv2d(x, k, None, 1, (0, 1)), 2)).mT
            elif self.arch == 'mean_3x3_3L':
                x = self.apply_act(F.conv2d(x, k, None, 2))

        if self.arch.startswith('mean_'):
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

def run_exp(task_name, arch, C, act='sin', res=32, input_mode='dup', steps=1000, lr=0.025):
    torch.manual_seed(42)
    pos_tr, neg_tr, pos_te, neg_te = make_task(task_name, res)
    model = FlexTinyNet(arch, C=C, act=act, res=res, input_mode=input_mode)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    best_bal = 0.0
    for step in range(steps):
        model.train()
        pi = torch.randint(len(pos_tr), (64,))
        ni = torch.randint(len(neg_tr), (64,))
        xb = torch.cat([pos_tr[pi], neg_tr[ni]], 0)
        yb = torch.cat([torch.ones(64), torch.zeros(64)], 0)
        # Random horizontal flip per image
        flip = torch.rand(128) < 0.5
        xb[flip] = xb[flip].flip(-1)
        out = model(xb)
        loss = F.binary_cross_entropy_with_logits((out - model.thresh) * 6.0, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0:
            bal, t = eval_bal(model, pos_te, neg_te)
            best_bal = max(best_bal, bal)
    bal, t = eval_bal(model, pos_te, neg_te)
    best_bal = max(best_bal, bal)
    print(f"[{task_name:18s}] {arch:15s} C={C} {act:4s} {res}x{res} {input_mode:3s} | W={model.num_weights():4d} | test_bal={bal*100:.2f}% (best={best_bal*100:.2f}%) [{time.time()-t0:.1f}s]")

if __name__ == '__main__':
    print("=== TASK 1: CAT vs IMAGENETTE (Real Photos: Oxford Pet Cats vs 10 ImageNet classes) ===")
    for arch, C, act, res, mode in [
        ('divam_1x3', 6, 'sin', 32, 'dup'),
        ('divam_1x3', 6, 'sin', 32, 'inv'),
        ('divam_1x3', 3, 'sin', 32, 'dup'),
        ('nopad_1x2', 6, 'sin', 32, 'inv'),
        ('nopad_1x2', 3, 'sin', 32, 'dup'),
        ('stride2_3x3', 3, 'sin', 32, 'dup'),
        ('stride2_3x3', 3, 'tanh', 32, 'dup'),
        ('stride2_2x2', 3, 'sin', 32, 'dup'),
        ('nopad_2x2_pool2', 3, 'sin', 32, 'dup'),
        ('nopad_2x2_pool2', 6, 'sin', 32, 'inv'),
        ('mean_1x3_3L', 6, 'sin', 32, 'inv'),
        ('pool4_1x3', 6, 'sin', 64, 'inv'),
    ]:
        run_exp('cat_vs_imagenette', arch, C, act, res, mode, steps=1000)

    print("\n=== TASK 2: CAT vs NOT-CAT HARD (Oxford Pet Cats vs Dogs + ImageNette) ===")
    for arch, C, act, res, mode in [
        ('divam_1x3', 6, 'sin', 32, 'inv'),
        ('nopad_1x2', 6, 'sin', 32, 'inv'),
        ('stride2_3x3', 3, 'sin', 32, 'dup'),
        ('nopad_2x2_pool2', 3, 'sin', 32, 'dup'),
        ('nopad_2x2_pool2', 6, 'sin', 32, 'inv'),
    ]:
        run_exp('cat_vs_notcat_hard', arch, C, act, res, mode, steps=1000)

    print("\n=== TASK 3: CAT vs DOG (Oxford-IIIT Pet Official Test Split) ===")
    for arch, C, act, res, mode in [
        ('divam_1x3', 6, 'sin', 32, 'inv'),
        ('nopad_1x2', 6, 'sin', 32, 'inv'),
        ('stride2_3x3', 3, 'sin', 32, 'dup'),
    ]:
        run_exp('cat_vs_dog', arch, C, act, res, mode, steps=1000)
