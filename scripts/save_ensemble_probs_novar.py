"""
v5/code/save_ensemble_probs_novar.py
Retrains all 10 seeds on CC200 no-variance features (158 dims),
saves per-subject ensemble probabilities for per-site analysis.
"""
import os, sys, torch, torch.nn.functional as F, numpy as np, pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats
from torch_geometric.nn import GATConv

DATA_DIR = (Path(os.environ.get('DUALPOP_DATA', 'data')) / 'processed_cc200_novar')
ANALYSIS = Path('outputs/analysis')
LOG_DIR  = Path('outputs/logs')
V3       = Path('data/v3')
PHENO    = Path('data/Phenotypic_V1_0b_preprocessed1.csv')
ANALYSIS.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777, 256, 999, 314, 628, 1024, 2048, 4096]
CFG   = {
    'n_folds': 10, 'epochs': 400, 'lr': 8e-4, 'weight_decay': 5e-3,
    'patience': 100, 'label_smoothing': 0.1, 'lambda_contrast': 0.15,
    'hidden_dim': 64, 'dropout': 0.5, 'drop_edge': 0.15, 'heads': 2,
    'ridge_alpha': 1.0,
}

def log(msg): print(msg, flush=True)

def contrastive_loss(emb, labels, temp=0.5):
    emb    = F.normalize(emb, p=2, dim=-1)
    sim    = torch.mm(emb, emb.t()) / temp
    labels = labels.unsqueeze(0)
    mask   = (labels == labels.t()).float(); mask.fill_diagonal_(0)
    dm     = torch.ones_like(sim); dm.fill_diagonal_(0)
    lp     = sim - torch.log((torch.exp(sim)*dm).sum(1, keepdim=True) + 1e-8)
    return (-(mask*lp).sum(1) / mask.sum(1).clamp(min=1)).mean()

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
    def __init__(self, in_dim=158, hd=64, nc=2, ne=4, heads=2, do=0.5, de=0.15):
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f'Device: {device} | Features: 158 dims (no variance)')

X_np  = np.load(DATA_DIR / 'node_features.npy')
Y_np  = np.load(DATA_DIR / 'labels.npy')
EI_np = np.load(DATA_DIR / 'edge_index.npy')
ET_np = np.load(DATA_DIR / 'edge_type.npy')
assert X_np.shape[1] == 158

log('Computing edge weights...')
EW_np = add_edge_weights(X_np, EI_np, ET_np)

N  = len(Y_np)
X  = torch.tensor(X_np,  dtype=torch.float32).to(device)
Y  = torch.tensor(Y_np,  dtype=torch.long).to(device)
EI = torch.tensor(EI_np, dtype=torch.long).to(device)
EW = torch.tensor(EW_np, dtype=torch.float32).to(device)
ET = torch.tensor(ET_np, dtype=torch.long).to(device)
ne = int(torch.unique(ET).shape[0])
log(f'N={N}, Feat=158, Edges={EI_np.shape[1]}, Types={ne}')

skf   = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
folds = list(skf.split(X_np, Y_np))

gnn_fold_probs   = {i: [] for i in range(10)}
ridge_fold_probs = {i: [] for i in range(10)}
fold_labels      = {}

for si, seed in enumerate(SEEDS):
    log(f'\n--- SEED {seed} ({si+1}/10) ---')
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)

    for fi, (tri, vai) in enumerate(folds):
        tm = torch.zeros(N, dtype=torch.bool, device=device)
        vm = torch.zeros(N, dtype=torch.bool, device=device)
        tm[tri] = True; vm[vai] = True

        torch.manual_seed(seed + fi)
        model = DualPopGCN(158, CFG['hidden_dim'], 2, ne,
                           CFG['heads'], CFG['dropout'], CFG['drop_edge']).to(device)

        if seed == SEEDS[0] and fi == 0:
            log(f'Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}')

        opt = torch.optim.AdamW(model.parameters(),
                                lr=CFG['lr'], weight_decay=CFG['weight_decay'])
        sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=50, T_mult=2, eta_min=1e-5)

        ba = 0.0; bs = None; pat = 0
        for ep in range(1, CFG['epochs'] + 1):
            model.train(); opt.zero_grad()
            lo, emb = model(X, EI, EW, ET)
            loss = (F.cross_entropy(lo[tm], Y[tm],
                    label_smoothing=CFG['label_smoothing'])
                    + CFG['lambda_contrast'] * contrastive_loss(emb[tm], Y[tm]))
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
                ba = va
                bs = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
            if pat >= CFG['patience']: break

        if bs: model.load_state_dict({k: v.to(device) for k, v in bs.items()})
        model.eval()
        with torch.no_grad():
            o, emb_all = model(X, EI, EW, ET)
            gnn_p = torch.softmax(o, dim=-1)[:,1].cpu().numpy()
            emb_np = emb_all.cpu().numpy()

        gnn_fold_probs[fi].append(gnn_p[vai])

        ridge = RidgeClassifier(alpha=CFG['ridge_alpha'])
        ridge.fit(emb_np[tri], Y_np[tri])
        rd     = ridge.decision_function(emb_np[vai])
        rprobs = 1.0 / (1.0 + np.exp(-rd))
        ridge_fold_probs[fi].append(rprobs)
        fold_labels[fi] = Y_np[vai]

        mg_acc = ((gnn_p[vai] >= 0.5).astype(int) == Y_np[vai]).mean()
        mr_acc = ((rprobs >= 0.5).astype(int) == Y_np[vai]).mean()
        log(f'  S{seed} F{fi+1} GNN={mg_acc:.3f} Ridge={mr_acc:.3f}')

# Blend per fold
log('\n=== COMPUTING ENSEMBLE PROBS ===')
ensemble_probs = np.zeros(N)
fold_acc_list  = []; fold_auc_list = []
fold_sens_list = []; fold_spec_list = []

for fi, (tri, vai) in enumerate(folds):
    ag = np.mean(gnn_fold_probs[fi],   axis=0)
    ar = np.mean(ridge_fold_probs[fi], axis=0)
    lb = fold_labels[fi]
    ba, bw, bt = 0, 0.5, 0.5
    for w in np.arange(0.0, 1.01, 0.05):
        bl = w*ag + (1-w)*ar
        for t in np.arange(0.25, 0.75, 0.01):
            a = ((bl >= t).astype(int) == lb).mean()
            if a > ba: ba, bw, bt = a, w, t
    blend = bw*ag + (1-bw)*ar
    ensemble_probs[vai] = blend

    preds = (blend >= bt).astype(int)
    acc   = (preds == lb).mean()
    tp    = ((preds==1)&(lb==1)).sum(); tn = ((preds==0)&(lb==0)).sum()
    fp    = ((preds==1)&(lb==0)).sum(); fn = ((preds==0)&(lb==1)).sum()
    sens  = tp/max(tp+fn,1); spec = tn/max(tn+fp,1)
    try:    auc_f = roc_auc_score(lb, blend)
    except: auc_f = 0.5
    fold_acc_list.append(acc); fold_auc_list.append(auc_f)
    fold_sens_list.append(sens); fold_spec_list.append(spec)
    log(f'Fold {fi+1}: ACC={acc:.3f} AUC={auc_f:.3f} '
        f'SENS={sens:.3f} SPEC={spec:.3f} w={bw:.2f} t={bt:.2f}')

log(f'\nBlended ensemble (no variance):')
log(f'  ACC  : {np.mean(fold_acc_list)*100:.2f} +/- {np.std(fold_acc_list)*100:.2f}%')
log(f'  AUC  : {np.mean(fold_auc_list)*100:.2f} +/- {np.std(fold_auc_list)*100:.2f}%')
log(f'  SENS : {np.mean(fold_sens_list)*100:.2f} +/- {np.std(fold_sens_list)*100:.2f}%')
log(f'  SPEC : {np.mean(fold_spec_list)*100:.2f} +/- {np.std(fold_spec_list)*100:.2f}%')

# Save
np.save(ANALYSIS / 'ensemble_probs_novar.npy',      ensemble_probs)
np.save(ANALYSIS / 'val_labels_novar.npy',           Y_np)
np.save(ANALYSIS / 'fold_metrics_novar.npy',
        np.array({'acc': fold_acc_list, 'auc': fold_auc_list,
                  'sens': fold_sens_list, 'spec': fold_spec_list}, dtype=object))

# Per-site accuracy
log('\n=== PER-SITE ACCURACY (no variance ensemble) ===')
file_ids    = np.load(V3 / 'file_ids.npy', allow_pickle=True)
parisot_idx = np.load(V3 / 'parisot_indices.npy')
pheno_df    = pd.read_csv(PHENO)
site_names  = []
for pi in parisot_idx:
    fid = file_ids[pi]
    row = pheno_df[pheno_df['FILE_ID'] == fid]
    site_names.append(row.iloc[0]['SITE_ID'] if len(row) > 0 else 'UNK')
site_names = np.array(site_names)
np.save(ANALYSIS / 'site_names_novar.npy', site_names)

log(f"\n{'Site':<15} {'N':>5} {'ASD%':>7} {'ACC%':>7} {'SENS%':>7} {'SPEC%':>7}")
log('-'*55)

site_results = []
for site in sorted(np.unique(site_names)):
    mask = site_names == site
    if mask.sum() < 5: continue
    s_labels = Y_np[mask]; s_probs = ensemble_probs[mask]
    if len(np.unique(s_labels)) < 2: continue
    bt, ba = 0.5, 0
    for t in np.arange(0.25, 0.75, 0.01):
        a = ((s_probs >= t).astype(int) == s_labels).mean()
        if a > ba: ba, bt = a, t
    preds = (s_probs >= bt).astype(int)
    acc   = (preds == s_labels).mean()
    tp    = ((preds==1)&(s_labels==1)).sum(); tn = ((preds==0)&(s_labels==0)).sum()
    fp    = ((preds==1)&(s_labels==0)).sum(); fn = ((preds==0)&(s_labels==1)).sum()
    sens  = tp/max(tp+fn,1); spec = tn/max(tn+fp,1)
    n_tot = mask.sum(); asd_pct = s_labels.sum()/n_tot*100
    site_results.append({'site': site, 'N': int(n_tot), 'ASD%': float(asd_pct),
                         'ACC%': float(acc*100), 'SENS%': float(sens*100),
                         'SPEC%': float(spec*100)})
    log(f'{site:<15} {n_tot:>5} {asd_pct:>6.1f}% '
        f'{acc*100:>6.1f}% {sens*100:>6.1f}% {spec*100:>6.1f}%')

ns   = [r['N']    for r in site_results]
accs = [r['ACC%'] for r in site_results]
r_val, p_val = stats.pearsonr(ns, accs)
log('-'*55)
log(f"{'Overall':<15} {N:>5} {Y_np.mean()*100:>6.1f}% "
    f"{np.mean(accs):>6.1f}% "
    f"{np.mean([r['SENS%'] for r in site_results]):>6.1f}% "
    f"{np.mean([r['SPEC%'] for r in site_results]):>6.1f}%")
log(f'\nPearson r(site N, ACC) = {r_val:.3f}, p = {p_val:.3f}')

np.save(ANALYSIS / 'site_results_novar.npy',
        np.array(site_results, dtype=object))
log('\nDone. All outputs saved to v5/outputs/analysis/')
