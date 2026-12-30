import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
import numpy as np

torch.set_num_threads(4)

def load_cifar10_cat():
    tr = datasets.CIFAR10('data', train=True, download=False)
    te = datasets.CIFAR10('data', train=False, download=False)
    # data is (N, 32, 32, 3) uint8
    X_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0
    y_tr = (torch.tensor(tr.targets) == 3).float() # 3 = cat
    X_te = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0
    y_te = (torch.tensor(te.targets) == 3).float()
    return X_tr, y_tr, X_te, y_te

class DivamNet(nn.Module):
    def __init__(self, C=6):
        super().__init__()
        self.C = C
        self.w = nn.Parameter(torch.randn(4 * C + 1, C, 1, 3) * 0.25)
        self.thresh = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        # repeat channels to C (assuming C % 3 == 0)
        x = torch.cat([x] * (self.C // 3), 1)
        for k in self.w.split(self.C):
            x = F.max_pool2d(F.conv2d(x, k, None, 1, (0, 1)), 2).sin().mT
        return x.squeeze(-1).squeeze(-1).squeeze(-1)

def eval_bal(logits, y):
    # find best threshold for balanced accuracy
    pos = logits[y == 1]
    neg = logits[y == 0]
    best_acc, best_t = 0.0, 0.0
    for t in torch.linspace(-1.0, 1.0, 201):
        tpr = (pos > t).float().mean().item()
        tnr = (neg <= t).float().mean().item()
        bal = 0.5 * (tpr + tnr)
        if bal > best_acc:
            best_acc, best_t = bal, t.item()
    return best_acc, best_t

X_tr, y_tr, X_te, y_te = load_cifar10_cat()
pos_idx = (y_tr == 1).nonzero().squeeze()
neg_idx = (y_tr == 0).nonzero().squeeze()

model = DivamNet(C=6)
opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)
t0 = time.time()
for step in range(800):
    # balanced batch of 256 (128 cats, 128 non-cats)
    pi = pos_idx[torch.randint(len(pos_idx), (128,))]
    ni = neg_idx[torch.randint(len(neg_idx), (128,))]
    idx = torch.cat([pi, ni])
    xb = X_tr[idx]
    if torch.rand(1) < 0.5:
        xb = xb.flip(-1)
    yb = y_tr[idx]
    out = model(xb)
    # BCE on scaled output
    loss = F.binary_cross_entropy_with_logits((out - model.thresh) * 5.0, yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if (step + 1) % 200 == 0:
        with torch.no_grad():
            te_out = model(X_te)
            bal, t = eval_bal(te_out, y_te)
            print(f"step {step+1}: loss={loss.item():.4f} test_bal_acc={bal*100:.2f}% (t={t:.3f}) [{time.time()-t0:.1f}s]")
