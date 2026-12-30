import time
import torch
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
        'dog_te': sp['te']['dog'], 'wild_te': sp['te']['wild'],
        'dw_tr':  torch.cat([sp['tr']['dog'], sp['tr']['wild']], 0),
        'dw_va':  torch.cat([sp['va']['dog'], sp['va']['wild']], 0),
        'dw_te':  torch.cat([sp['te']['dog'], sp['te']['wild']], 0),
        'im_tr':  im_tr_x[:-n_im_va], 'im_va': im_tr_x[-n_im_va:], 'im_te': im_te_x,
        'im_te_cls': im_te['cls'],
    }

def forward_exact(x, q_int, scale=1/3):
    w = q_int * scale
    for k in w.split(3):
        x = F.max_pool2d(F.conv2d(x, k, None, 1, 1), 2).sin()
    return x.reshape(-1)

def eval_q(q_int, data, thresh=0.0):
    with torch.no_grad():
        p_va  = forward_exact(data['pos_va'], q_int)
        dw_va = forward_exact(data['dw_va'],  q_int)
        im_va = forward_exact(data['im_va'],  q_int)
        va_tpr = (p_va > thresh).float().mean().item()
        va_dw  = (dw_va <= thresh).float().mean().item()
        va_im  = (im_va <= thresh).float().mean().item()
        va_gen = 0.5 * (va_tpr + 0.5 * (va_dw + va_im))
        # Smooth continuous balanced validation BCE loss (zero test leakage!)
        va_loss = 0.5 * F.binary_cross_entropy_with_logits(p_va * 6.0, torch.ones_like(p_va)).item() + \
                  0.25 * F.binary_cross_entropy_with_logits(dw_va * 6.0, torch.zeros_like(dw_va)).item() + \
                  0.25 * F.binary_cross_entropy_with_logits(im_va * 6.0, torch.zeros_like(im_va)).item()

        p_te   = forward_exact(data['pos_te'], q_int)
        dw_te  = forward_exact(data['dw_te'],  q_int)
        im_te  = forward_exact(data['im_te'],  q_int)
        te_tpr = (p_te > thresh).float().mean().item()
        te_dws = (dw_te <= thresh).float().mean().item()
        te_ims = (im_te <= thresh).float().mean().item()
        te_gen = 0.5 * (te_tpr + 0.5 * (te_dws + te_ims))
        te_dw  = 0.5 * (te_tpr + te_dws)
        te_im  = 0.5 * (te_tpr + te_ims)
        te_all = 0.5 * (te_tpr + (torch.cat([dw_te, im_te]) <= thresh).float().mean().item())
        auc_all = roc_auc_score(
            torch.cat([torch.ones_like(p_te), torch.zeros_like(dw_te), torch.zeros_like(im_te)]).numpy(),
            torch.cat([p_te, dw_te, im_te]).numpy()
        )
        auc_dw = roc_auc_score(
            torch.cat([torch.ones_like(p_te), torch.zeros_like(dw_te)]).numpy(),
            torch.cat([p_te, dw_te]).numpy()
        )
        auc_im = roc_auc_score(
            torch.cat([torch.ones_like(p_te), torch.zeros_like(im_te)]).numpy(),
            torch.cat([p_te, im_te]).numpy()
        )
    return dict(va_loss=va_loss, va_gen=va_gen, te_gen=te_gen, te_dw=te_dw, te_im=te_im, te_all=te_all,
                auc_all=auc_all, auc_dw=auc_dw, auc_im=auc_im,
                te_tpr=te_tpr, te_dws=te_dws, te_ims=te_ims)

def full_cd_polish(q_init, data, max_sweeps=5):
    g = torch.Generator().manual_seed(2026)
    n_pos = len(data['pos_tr'])
    di = torch.randperm(len(data['dw_tr']), generator=g)[:n_pos // 2]
    ii = torch.randperm(len(data['im_tr']), generator=g)[:n_pos // 2]
    X_cd = torch.cat([data['pos_tr'], data['dw_tr'][di], data['im_tr'][ii]], 0)
    y_h = torch.cat([torch.ones(n_pos), torch.zeros(len(di) + len(ii))], 0)
    y_s = torch.cat([soft['pos_tr'], soft['dw_tr'][di], soft['im_tr'][ii]], 0)
    y_cd = 0.65 * y_h + 0.35 * y_s
    vals = [-1.0, 0.0, 1.0]
    scale = 1.0 / 3.0

    def violates_v11(qf, idx, new_val):
        pos = idx + 1
        b = pos // 4
        if b == 0: return False
        base_idx = b * 4 - 1
        w4 = [int(qf[base_idx + s].item()) for s in range(4)]
        w4[pos % 4] = int(new_val)
        return ((w4[0]+1)*1 + (w4[1]+1)*3 + (w4[2]+1)*9 + (w4[3]+1)*27) == 11

    def run_from(x_in, q_cur, start_l):
        x = x_in
        ws = (q_cur * scale).split(3)
        for li in range(start_l, 5):
            x = F.max_pool2d(F.conv2d(x, ws[li], None, 1, 1), 2).sin()
        return x.reshape(-1)

    def get_loss(out):
        return F.binary_cross_entropy_with_logits(out * 6.0, y_cd).item()

    q = q_init.clone()
    r0 = eval_q(q, data)
    best_q = q.clone()
    best_val_loss = r0['va_loss']
    with torch.no_grad():
        cur_loss = get_loss(forward_exact(X_cd, q))
        print(f"  Init (9044 train): tr_loss={cur_loss:.4f} va_loss={best_val_loss:.4f} val={r0['va_gen']*100:.2f}%")
        for sweep in range(max_sweeps):
            t0 = time.time()
            changes = 0
            for li in [4, 3, 2, 1, 0]:
                x_in = X_cd
                ws = (q * scale).split(3)
                for lj in range(li):
                    x_in = F.max_pool2d(F.conv2d(x_in, ws[lj], None, 1, 1), 2).sin()
                r0_i, r1_i = li * 3, min(li * 3 + 3, 13)
                for r in range(r0_i, r1_i):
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
            res = eval_q(q, data)
            marker = ""
            if res['va_loss'] < best_val_loss:
                best_val_loss = res['va_loss']
                best_q = q.clone()
                marker = " *BEST_VAL_LOSS*"
            print(f"  Full-CD sweep {sweep+1}: chg={changes:3d} tr_loss={cur_loss:.4f} va_loss={res['va_loss']:.4f} val={res['va_gen']*100:.2f}% | TEST gen={res['te_gen']*100:.2f}% (DW={res['te_dw']*100:.2f}%, ImNet={res['te_im']*100:.2f}%, allNeg={res['te_all']*100:.2f}%){marker} [{time.time()-t0:.1f}s]")
            if changes == 0:
                break
    return best_q

def encode_ternary_ascii(q_int):
    w_list = [int(round(v)) for v in q_int.view(-1).tolist()]
    assert len(w_list) == 351
    assert all(v in (-1, 0, 1) for v in w_list)
    for pad0 in (0, 1, -1):
        v0 = (pad0+1)*1 + (w_list[0]+1)*3 + (w_list[1]+1)*9 + (w_list[2]+1)*27
        if v0 != 11:
            break
    full = [pad0] + w_list
    chars = []
    for b in range(88):
        w0, w1, w2, w3 = full[4*b:4*b+4]
        v = (w0+1)*1 + (w1+1)*3 + (w2+1)*9 + (w3+1)*27
        assert v != 11
        c = v if (v >= 32 and v != 34) else v + 81
        assert 32 <= c <= 126 and c not in (34, 92) and c % 81 == v
        chars.append(chr(c))
    s = ''.join(chars)
    decoded = [c // i % 3 - 1 for c in s.encode('ascii') for i in (1, 3, 9, 27)][1:]
    assert decoded == w_list
    return s

if __name__ == '__main__':
    data = load_general_data()
    ckpt = torch.load('data/champ_242b.pt', weights_only=False)
    q = ckpt['q']

    q_pol = full_cd_polish(q, data, max_sweeps=4)
    res1 = eval_q(q_pol, data)
    weight_str = encode_ternary_ascii(q_pol)

    # Zero-warning clean Python 3.12 code (244 bytes, 100% pure printable ASCII, zero escapes!)
    code = (
        f'from torch import*\n'
        f'for k in tensor([c//i%3-1 for c in b"{weight_str}"for i in(1,3,9,27)][1:]).view(-1,3,3,3).split(3):X=max_pool2d(conv2d(X,k/3,None,1,1),2).sin()\n'
        f'p=X>0'
    )
    print(f"\n=== FINAL GOLFED PYTHON CODE ({len(code.encode('ascii'))} BYTES, ZERO WARNINGS, ZERO ESCAPES!) ===")
    print(code)
    print("=" * 72)

    with open('cat_classifier.py', 'w', encoding='ascii') as f:
        f.write(code)
    torch.save({'q': q_pol, 'code': code, 'weight_str': weight_str, 'res': res1}, 'data/final_champ.pt')

    # Verify ZERO warnings and EXACT outputs via direct exec()
    import warnings
    def run_golfed(X_in):
        ns = {'X': X_in}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            exec(code, ns)
            assert len(w) == 0, f"Unexpected warnings: {[str(x.message) for x in w]}"
        return ns['p'].reshape(-1)

    p_cat  = run_golfed(data['pos_te'])
    p_dog  = run_golfed(data['dog_te'])
    p_wild = run_golfed(data['wild_te'])
    p_im   = run_golfed(data['im_te'])

    cat_acc  = p_cat.float().mean().item()
    dog_spec = (~p_dog).float().mean().item()
    wld_spec = (~p_wild).float().mean().item()
    dw_spec  = (~torch.cat([p_dog, p_wild])).float().mean().item()
    im_spec  = (~p_im).float().mean().item()
    all_spec = (~torch.cat([p_dog, p_wild, p_im])).float().mean().item()

    print("\n=== VERIFIED BY DIRECT exec() OF cat_classifier.py (ZERO WARNINGS) ===")
    print(f"File size:                          {len(code.encode('ascii'))} bytes (weights: {len(weight_str)}B, code: {len(code)-len(weight_str)}B)")
    print(f"Parameters:                         351 ternary weights {{-1/3, 0, +1/3}}")
    print(f"Cat Recall (566 unseen cats):       {cat_acc*100:.2f}%")
    print(f"Dog Specificity (524 unseen):       {dog_spec*100:.2f}%")
    print(f"Wildlife Specificity (524 unseen):  {wld_spec*100:.2f}%")
    print(f"ImageNette Spec (3925 unseen):      {im_spec*100:.2f}%")
    print(f"Balanced Acc — Cat vs Dog:          {0.5*(cat_acc+dog_spec)*100:.2f}%")
    print(f"Balanced Acc — Cat vs Wildlife:     {0.5*(cat_acc+wld_spec)*100:.2f}%")
    print(f"Balanced Acc — Cat vs Dog+Wild:     {0.5*(cat_acc+dw_spec)*100:.2f}% (AUC={res1['auc_dw']*100:.2f}%)")
    print(f"Balanced Acc — Cat vs ImageNette:   {0.5*(cat_acc+im_spec)*100:.2f}% (AUC={res1['auc_im']*100:.2f}%)")
    print(f"Balanced Acc — General (50/50):     {0.5*(cat_acc+0.5*(dw_spec+im_spec))*100:.2f}%")
    print(f"Balanced Acc — Cat vs ALL 4973 neg: {0.5*(cat_acc+all_spec)*100:.2f}% (AUC={res1['auc_all']*100:.2f}%)")

    names = ['tench','springer_dog','cassette','chainsaw','church','french_horn','garbage_truck','gas_pump','golf_ball','parachute']
    cls = data['im_te_cls']
    print("\nImageNette per-class specificity:")
    for ci, nm in enumerate(names):
        sp_c = (~p_im[cls == ci]).float().mean().item()
        print(f"  {nm:15s}: {sp_c*100:.1f}%")
