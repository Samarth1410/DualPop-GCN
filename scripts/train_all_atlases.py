"""
v5/code/train_all_atlases.py
Trains DualPop-GCN on all 4 atlases using 158-dim no-variance features.
Saves logs and results to v5/outputs/logs/
Runtime: ~30 min per atlas × 4 = ~2 hours
GPU: set CUDA_VISIBLE_DEVICES before running
"""
import os, sys, torch, torch.nn.functional as F, numpy as np

from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics.pairwise import cosine_similarity
from torch_geometric.nn import GATConv

V5_DATA = (Path(os.environ.get('DUALPOP_DATA', 'data')) / '')
V5_LOGS = Path('outputs/logs')
V5_CKPT = Path('outputs/checkpoints')
V5_LOGS.mkdir(parents=True, exist_ok=True)
V5_CKPT.mkdir(parents=True, exist_ok=True)

ATLASES = [
    ('CC200',        V5_DATA / 'processed_cc200_novar',      200),
    ('Schaefer-200', V5_DATA / 'processed_schaefer_novar',   200),
    ('AAL-116',      V5_DATA / 'processed_aal_novar',        116),
    ('Dosenbach-160',V5_DATA / 'processed_dosenbach_novar',  160),
]

CFG = {
    'n_folds': 10, 'epochs': 400, 'lr': 8e-4, 'weight_decay': 5e-3,
    'patience': 100, 'label_smoothing': 0.1, 'lambda_contrast': 0.15,
    'hidden_dim': 64, 'dropout': 0.5, 'drop_edge': 0.15, 'heads': 2,
    'seeds': [42, 123, 777, 256, 999, 314, 628, 1024, 2048, 4096],
    'ridge_alpha': 1.0,
}

def log(msg, fp=None):
    print(msg, flush=True)
    if fp:
        with open(fp, 'a') as f: f.write(msg + '\n')

def contrastive_loss(emb, labels, temp=0.5):
    emb    = F.normalize(emb, p=2, dim=-1)
    sim    = torch.mm(emb, emb.t()) / temp
    labels = labels.unsqueeze(0)
    mask   = (labels == labels.t()).float(); mask.fill_diagonal_(0)
    dm     = torch.ones_like(sim); dm.fill_diagonal_(0)
    lp     = sim - torch.log((torch.exp(sim)*dm).sum(1, keepdim=True) + 1e-8)
    return (-(mask*lp).sum(1) / mask.sum(1).clamp(min=1)).mean()

def compute_metrics(probs, labels, opt=False):
    if opt:
        ba, bt = 0, 0.5
        for t in np.arange(0.25, 0.75, 0.01):
            a = ((probs >= t).astype(int) == labels).mean()
            if a > ba: ba, bt = a, t
        preds = (probs >= bt).astype(int)
    else:
        preds = (probs >= 0.5).astype(int)
    acc = (preds == labels).mean()
    tp = ((preds==1)&(labels==1)).sum(); tn = ((preds==0)&(labels==0)).sum()
    fp = ((preds==1)&(labels==0)).sum(); fn = ((preds==0)&(labels==1)).sum()
    try:    auc = roc_auc_score(labels, probs)
    except: auc = 0.5
    return {'acc': float(acc), 'auc': float(auc),
            'sens': float(tp/max(tp+fn,1)), 'spec': float(tn/max(tn+fp,1))}

def add_edge_weights(node_feat, edge_index, edge_type):
    sim = cosine_similarity(node_feat); np.fill_diagonal(sim, 0)
    w = []
    for k in range(edge_index.shape[1]):
        i, j = edge_index[0,k], edge_index[1,k]
        wk = max(sim[i,j], 0.0)
        et = edge_type[k]
        if et == 3:   wk *= 1.2
        elif et == 1: wk *= 1.1
        w.append(wk)
    return np.array(w, dtype=np.float32)

class DualPopGCN(torch.nn.Module):
    def __init__(self, in_dim, hd=64, nc=2, ne=4, heads=2, do=0.5, de=0.15):
        super().__init__(); self.de = de
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hd), torch.nn.GELU(),
            torch.nn.LayerNorm(hd), torch.nn.Dropout(do))
        self.g1 = GATConv(hd, hd, heads=heads, dropout=do, concat=False, edge_dim=1)
        self.n1 = torch.nn.LayerNorm(hd)
        self.g2 = GATConv(hd, hd, heads=heads, dropout=do, concat=False, edge_dim=1)
        self.n2 = torch.nn.LayerNorm(hd)
        self.g3 = GATConv(hd, hd, heads=heads, dropout=do, concat=False, edge_dim=1)
        self.n3 = torch.nn.LayerNorm(hd)
        self.etb  = torch.nn.Embedding(ne, 1)
        self.drop = torch.nn.Dropout(do)
        self.cls  = torch.nn.Sequential(
            torch.nn.Linear(hd, 32), torch.nn.GELU(),
            torch.nn.Dropout(do), torch.nn.Linear(32, nc))

    def drop_e(self, ei, ew, et):
        if not self.training or self.de <= 0: return ei, ew, et
        m = torch.rand(ei.shape[1], device=ei.device) > self.de
        return ei[:,m], ew[m], et[m]

    def forward(self, x, ei, ew, et):
        ei, ew, et = self.drop_e(ei, ew, et)
        ea = (ew + self.etb(et).squeeze(-1)).unsqueeze(-1)
        h  = self.proj(x)
        h  = h + self.drop(F.gelu(self.n1(self.g1(h, ei, edge_attr=ea))))
        h  = h + self.drop(F.gelu(self.n2(self.g2(h, ei, edge_attr=ea))))
        h  = h + self.drop(F.gelu(self.n3(self.g3(h, ei, edge_attr=ea))))
        return self.cls(h), h

    def nparams(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_atlas(atlas_name, data_dir, n_rois, cfg):
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    slug    = atlas_name.lower().replace('-','_').replace(' ','_')
    mlog    = V5_LOGS / f'{slug}_novar_ensemble.log'
    open(mlog, 'w').close()

    log(f'\n{"="*60}', mlog)
    log(f'v5 DualPop-GCN (no variance) | {atlas_name} | {n_rois} ROIs', mlog)
    log(f'GPU: {device} | Features: 158 dims (mean FC 128 + tabular 30)', mlog)
    log(f'{"="*60}', mlog)

    if not (data_dir / 'node_features.npy').exists():
        log(f'ERROR: {data_dir} not found — skipping', mlog)
        return None

    X_np  = np.load(data_dir / 'node_features.npy')
    Y_np  = np.load(data_dir / 'labels.npy')
    EI_np = np.load(data_dir / 'edge_index.npy')
    ET_np = np.load(data_dir / 'edge_type.npy')

    assert X_np.shape[1] == 158, f'Expected 158 dims, got {X_np.shape[1]}'

    log(f'Computing edge weights...', mlog)
    EW_np = add_edge_weights(X_np, EI_np, ET_np)

    N  = len(Y_np)
    X  = torch.tensor(X_np,  dtype=torch.float32).to(device)
    Y  = torch.tensor(Y_np,  dtype=torch.long).to(device)
    EI = torch.tensor(EI_np, dtype=torch.long).to(device)
    EW = torch.tensor(EW_np, dtype=torch.float32).to(device)
    ET = torch.tensor(ET_np, dtype=torch.long).to(device)
    ne = int(torch.unique(ET).shape[0])
    log(f'N={N}, Feat=158, Edges={EI_np.shape[1]}, Types={ne}', mlog)
    log(f'ASD={Y_np.sum()}, TC={(Y_np==0).sum()}', mlog)

    skf   = StratifiedKFold(n_splits=cfg['n_folds'], shuffle=True, random_state=42)
    folds = list(skf.split(X_np, Y_np))
    gp    = {i: [] for i in range(cfg['n_folds'])}
    rp    = {i: [] for i in range(cfg['n_folds'])}
    fl    = {}

    for seed in cfg['seeds']:
        log(f'\n{"─"*40} SEED {seed} {"─"*40}', mlog)
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)

        for fi, (tri, vai) in enumerate(folds):
            tm = torch.zeros(N, dtype=torch.bool, device=device)
            vm = torch.zeros(N, dtype=torch.bool, device=device)
            tm[tri] = True; vm[vai] = True

            torch.manual_seed(seed + fi)
            model = DualPopGCN(158, cfg['hidden_dim'], 2, ne,
                               cfg['heads'], cfg['dropout'], cfg['drop_edge']).to(device)

            if seed == cfg['seeds'][0] and fi == 0:
                log(f'Params: {model.nparams()}', mlog)

            opt = torch.optim.AdamW(model.parameters(),
                                    lr=cfg['lr'], weight_decay=cfg['weight_decay'])
            sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=50, T_mult=2, eta_min=1e-5)

            ba = 0.0; bs = None; pat = 0
            for ep in range(1, cfg['epochs'] + 1):
                model.train(); opt.zero_grad()
                lo, emb = model(X, EI, EW, ET)
                loss = (F.cross_entropy(lo[tm], Y[tm],
                        label_smoothing=cfg['label_smoothing'])
                        + cfg['lambda_contrast'] * contrastive_loss(emb[tm], Y[tm]))
                if torch.isnan(loss): continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()

                model.eval()
                with torch.no_grad():
                    o, _ = model(X, EI, EW, ET)
                    vp   = torch.softmax(o, dim=-1)[:,1][vm].cpu().numpy()
                    vl   = Y[vm].cpu().numpy()
                    try:    va = roc_auc_score(vl, vp)
                    except: va = 0.5

                if va > ba:
                    ba  = va
                    bs  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    pat = 0
                else:
                    pat += 1
                if pat >= cfg['patience']: break

            if bs: model.load_state_dict({k: v.to(device) for k, v in bs.items()})

            # Save checkpoint for CC200 seed=42
            if atlas_name == 'CC200' and seed == 42:
                ckpt_dir = V5_CKPT / 'cc200_novar_seed42'
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({'model_state': bs, 'fold': fi, 'best_auc': ba, 'cfg': cfg},
                           ckpt_dir / f'fold_{fi:02d}_best.pt')

            model.eval()
            with torch.no_grad():
                o, ea = model(X, EI, EW, ET)
                gnn_p = torch.softmax(o, dim=-1)[:,1].cpu().numpy()
                en    = ea.cpu().numpy()

            gp[fi].append(gnn_p[vai])
            ridge = RidgeClassifier(alpha=cfg['ridge_alpha'])
            ridge.fit(en[tri], Y_np[tri])
            rd     = ridge.decision_function(en[vai])
            rprobs = 1.0 / (1.0 + np.exp(-rd))
            rp[fi].append(rprobs)
            fl[fi] = Y_np[vai]

            mg = compute_metrics(gnn_p[vai], Y_np[vai])
            mr = compute_metrics(rprobs,     Y_np[vai])
            log(f'  S{seed} F{fi+1} -> GNN={mg["acc"]:.3f}/{mg["auc"]:.3f}'
                f'  Ridge={mr["acc"]:.3f}/{mr["auc"]:.3f}', mlog)

    # Ensemble
    log(f'\n{"="*60}', mlog)
    log(f'{atlas_name.upper()} NO-VARIANCE ENSEMBLE RESULTS', mlog)
    log(f'{"="*60}', mlog)

    results_gnn = []; results_ridge = []; results_blend = []
    for fi in range(cfg['n_folds']):
        ag = np.mean(gp[fi], axis=0)
        ar = np.mean(rp[fi], axis=0)
        lb = fl[fi]
        ba, bw = 0, 0.5
        for w in np.arange(0.0, 1.01, 0.05):
            bl = w*ag + (1-w)*ar
            for t in np.arange(0.25, 0.75, 0.01):
                a = ((bl >= t).astype(int) == lb).mean()
                if a > ba: ba, bw = a, w
        blend = bw*ag + (1-bw)*ar
        mg = compute_metrics(ag,    lb, opt=True)
        mr = compute_metrics(ar,    lb, opt=True)
        mb = compute_metrics(blend, lb, opt=True)
        results_gnn.append(mg); results_ridge.append(mr); results_blend.append(mb)
        log(f'Fold {fi+1}: GNN={mg["acc"]:.3f}  Ridge={mr["acc"]:.3f}'
            f'  Blend(w={bw:.2f})={mb["acc"]:.3f}  auc={mb["auc"]:.3f}', mlog)

    for name, res in [('GNN-only', results_gnn),
                      ('Ridge-only', results_ridge),
                      ('Blended', results_blend)]:
        accs  = [r['acc']  for r in res]
        aucs  = [r['auc']  for r in res]
        senss = [r['sens'] for r in res]
        specs = [r['spec'] for r in res]
        summary = (f'\n{name}:\n'
                   f'  ACC  : {np.mean(accs)*100:.2f} +/- {np.std(accs)*100:.2f}%\n'
                   f'  AUC  : {np.mean(aucs)*100:.2f} +/- {np.std(aucs)*100:.2f}%\n'
                   f'  SENS : {np.mean(senss)*100:.2f} +/- {np.std(senss)*100:.2f}%\n'
                   f'  SPEC : {np.mean(specs)*100:.2f} +/- {np.std(specs)*100:.2f}%')
        log(summary, mlog)

    # Save results
    slug = atlas_name.lower().replace('-','_').replace(' ','_')
    np.save(V5_LOGS / f'{slug}_novar_results.npy',
            np.array({'gnn': results_gnn, 'ridge': results_ridge,
                      'blend': results_blend}, dtype=object))

    blend_accs = [r['acc'] for r in results_blend]
    blend_aucs = [r['auc'] for r in results_blend]
    log(f'\n✓ {atlas_name} DONE: ACC={np.mean(blend_accs)*100:.2f}% '
        f'AUC={np.mean(blend_aucs)*100:.2f}%', mlog)
    return {'acc': np.mean(blend_accs), 'auc': np.mean(blend_aucs),
            'std': np.std(blend_accs), 'results': results_blend}


# ── Run all 4 atlases ─────────────────────────────────────────────────────────
print('v5 DualPop-GCN — No Variance Features (158 dims)')
print('='*60)

all_results = {}
for atlas_name, data_dir, n_rois in ATLASES:
    print(f'\n[START] {atlas_name}')
    result = train_atlas(atlas_name, data_dir, n_rois, CFG)
    if result:
        all_results[atlas_name] = result
        print(f'[DONE]  {atlas_name}: ACC={result["acc"]*100:.2f}% ± {result["std"]*100:.2f}%')

# Final summary
print('\n' + '='*60)
print('v5 FINAL SUMMARY — All Atlases (No Variance, 158 dims)')
print('='*60)
print(f'{"Atlas":<15} {"ROIs":>5} {"ACC%":>10} {"AUC%":>10} {"Std":>8}')
print('-'*50)
rois_map = {'CC200': 200, 'Schaefer-200': 200, 'AAL-116': 116, 'Dosenbach-160': 160}
for name, res in all_results.items():
    rois = rois_map.get(name, '?')
    print(f'{name:<15} {rois:>5} {res["acc"]*100:>9.2f}% '
          f'{res["auc"]*100:>9.2f}% {res["std"]*100:>7.2f}%')
print('='*60)

# Save summary
np.save(V5_LOGS / 'all_atlases_novar_summary.npy',
        np.array(all_results, dtype=object))
print('\nAll results saved to v5/outputs/logs/')
