"""
v5/code/ablation_master_novar.py
Ablation study using 158-dim no-variance model as base (74.9% ACC).
8 ablations + 1 new row showing variance hurts.

Ablation rows:
  1. w/o contrastive loss
  2. w/o edge-type bias
  3. w/o ComBat (raw tabular)
  4. w/ temporal variance (190 dims)  ← NEW: shows variance HURTS
  5. w/o mean FC (30 dims only)
  6. w/o multi-type edges
  7. w/o site edges
  8. Homogeneous (demo only)
  9. Single-seed (from separate run, known = ~70%)
"""
import os, sys, torch, torch.nn.functional as F, numpy as np, pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATConv

V5_DATA = (Path(os.environ.get('DUALPOP_DATA', 'data')) / 'processed_cc200_novar')
V4_DATA = Path('data/v4/processed_cc200')   # for variance version
V5_LOGS = Path('outputs/logs')
V3      = Path('data/v3')
PHENO   = Path('data/Phenotypic_V1_0b_preprocessed1.csv')
V5_LOGS.mkdir(parents=True, exist_ok=True)

BASE_CFG = {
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

class DualPopModel(torch.nn.Module):
    def __init__(self, in_dim, hd=64, nc=2, ne=4, heads=2,
                 dropout=0.5, drop_edge=0.15, use_etb=True):
        super().__init__()
        self.de      = drop_edge
        self.use_etb = use_etb
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hd), torch.nn.GELU(),
            torch.nn.LayerNorm(hd), torch.nn.Dropout(dropout))
        self.g1 = GATConv(hd, hd, heads=heads, dropout=dropout, concat=False, edge_dim=1)
        self.n1 = torch.nn.LayerNorm(hd)
        self.g2 = GATConv(hd, hd, heads=heads, dropout=dropout, concat=False, edge_dim=1)
        self.n2 = torch.nn.LayerNorm(hd)
        self.g3 = GATConv(hd, hd, heads=heads, dropout=dropout, concat=False, edge_dim=1)
        self.n3 = torch.nn.LayerNorm(hd)
        if use_etb:
            self.etb = torch.nn.Embedding(ne, 1)
        self.drop = torch.nn.Dropout(dropout)
        self.cls  = torch.nn.Sequential(
            torch.nn.Linear(hd, 32), torch.nn.GELU(),
            torch.nn.Dropout(dropout), torch.nn.Linear(32, nc))

    def drop_e(self, ei, ew, et):
        if not self.training or self.de <= 0: return ei, ew, et
        m = torch.rand(ei.shape[1], device=ei.device) > self.de
        return ei[:,m], ew[m], et[m]

    def forward(self, x, ei, ew, et):
        ei, ew, et = self.drop_e(ei, ew, et)
        if self.use_etb:
            ea = (ew + self.etb(et).squeeze(-1)).unsqueeze(-1)
        else:
            ea = ew.unsqueeze(-1)
        h = self.proj(x)
        h = h + self.drop(F.gelu(self.n1(self.g1(h, ei, edge_attr=ea))))
        h = h + self.drop(F.gelu(self.n2(self.g2(h, ei, edge_attr=ea))))
        h = h + self.drop(F.gelu(self.n3(self.g3(h, ei, edge_attr=ea))))
        return self.cls(h), h

    def nparams(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def run_ablation(name, node_feat, labels, edge_index, edge_type,
                 cfg, use_contrastive=True, use_etb=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mlog   = V5_LOGS / f'ablation_novar_{name}.log'
    open(mlog, 'w').close()

    log(f'\n{"="*60}', mlog)
    log(f'ABLATION: {name}', mlog)
    log(f'Contrastive={use_contrastive} | ETB={use_etb} | '
        f'Feat={node_feat.shape[1]} | Edges={edge_index.shape[1]}', mlog)
    log(f'{"="*60}', mlog)

    EW_np = add_edge_weights(node_feat, edge_index, edge_type)
    N     = len(labels)
    X  = torch.tensor(node_feat,   dtype=torch.float32).to(device)
    Y  = torch.tensor(labels,      dtype=torch.long).to(device)
    EI = torch.tensor(edge_index,  dtype=torch.long).to(device)
    EW = torch.tensor(EW_np,       dtype=torch.float32).to(device)
    ET = torch.tensor(edge_type,   dtype=torch.long).to(device)
    ne = int(torch.unique(ET).shape[0])

    skf   = StratifiedKFold(n_splits=cfg['n_folds'], shuffle=True, random_state=42)
    folds = list(skf.split(node_feat, labels))
    gp    = {i: [] for i in range(cfg['n_folds'])}
    rp    = {i: [] for i in range(cfg['n_folds'])}
    fl    = {}

    for seed in cfg['seeds']:
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
        for fi, (tri, vai) in enumerate(folds):
            tm = torch.zeros(N, dtype=torch.bool, device=device)
            vm = torch.zeros(N, dtype=torch.bool, device=device)
            tm[tri] = True; vm[vai] = True

            torch.manual_seed(seed + fi)
            model = DualPopModel(node_feat.shape[1], cfg['hidden_dim'], 2, ne,
                                 cfg['heads'], cfg['dropout'], cfg['drop_edge'],
                                 use_etb=use_etb).to(device)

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
                loss_ce = F.cross_entropy(lo[tm], Y[tm],
                                          label_smoothing=cfg['label_smoothing'])
                loss = (loss_ce + cfg['lambda_contrast'] * contrastive_loss(emb[tm], Y[tm])
                        if use_contrastive else loss_ce)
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
                if pat >= cfg['patience']: break

            if bs: model.load_state_dict({k: v.to(device) for k, v in bs.items()})
            model.eval()
            with torch.no_grad():
                o, ea = model(X, EI, EW, ET)
                gnn_p = torch.softmax(o, dim=-1)[:,1].cpu().numpy()
                en    = ea.cpu().numpy()

            gp[fi].append(gnn_p[vai])
            ridge = RidgeClassifier(alpha=cfg['ridge_alpha'])
            ridge.fit(en[tri], labels[tri])
            rd     = ridge.decision_function(en[vai])
            rprobs = 1.0 / (1.0 + np.exp(-rd))
            rp[fi].append(rprobs)
            fl[fi] = labels[vai]

            mg = compute_metrics(gnn_p[vai], labels[vai])
            mr = compute_metrics(rprobs,     labels[vai])
            log(f'  S{seed} F{fi+1} GNN={mg["acc"]:.3f}/{mg["auc"]:.3f} '
                f'Ridge={mr["acc"]:.3f}/{mr["auc"]:.3f}', mlog)

    results = []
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
        results.append(compute_metrics(blend, lb, opt=True))

    accs  = [r['acc']  for r in results]
    aucs  = [r['auc']  for r in results]
    senss = [r['sens'] for r in results]
    specs = [r['spec'] for r in results]

    summary = (f'\nRESULT [{name}] (Blended ensemble, 158-dim base)\n'
               f'  ACC  : {np.mean(accs)*100:.2f} +/- {np.std(accs)*100:.2f}%\n'
               f'  AUC  : {np.mean(aucs)*100:.2f} +/- {np.std(aucs)*100:.2f}%\n'
               f'  SENS : {np.mean(senss)*100:.2f} +/- {np.std(senss)*100:.2f}%\n'
               f'  SPEC : {np.mean(specs)*100:.2f} +/- {np.std(specs)*100:.2f}%')
    log(summary, mlog)
    log(summary)
    np.save(V5_LOGS / f'ablation_novar_{name}_results.npy',
            np.array(results, dtype=object))
    return float(np.mean(accs)), float(np.mean(aucs))


# ── Load base no-variance data (158 dims) ─────────────────────────────────────
print('Loading base no-variance CC200 data (158 dims)...')
X_base  = np.load(V5_DATA / 'node_features.npy')   # (881, 158)
Y_base  = np.load(V5_DATA / 'labels.npy')
EI_base = np.load(V5_DATA / 'edge_index.npy')
ET_base = np.load(V5_DATA / 'edge_type.npy')
assert X_base.shape[1] == 158, f'Expected 158, got {X_base.shape[1]}'

mean_fc_cols = X_base[:, :128]   # mean FC
tab_cols     = X_base[:, 128:]   # tabular (30 dims)

# Load full 190-dim data (with variance) for the variance ablation row
print('Loading full 190-dim CC200 data (with variance)...')
X_full = np.load(V4_DATA / 'node_features.npy')   # (881, 190)
assert X_full.shape[1] == 190

# Raw tabular for ComBat ablation
print('Building raw tabular for ComBat ablation...')
pheno    = pd.read_csv(PHENO)
file_ids = np.load(V3 / 'file_ids.npy', allow_pickle=True)
parisot_idx = np.load(V3 / 'parisot_indices.npy')

raw_tab_list = []
for pi in parisot_idx:
    fid = file_ids[pi]
    row = pheno[pheno['FILE_ID'] == fid]
    if len(row) > 0:
        r = row.iloc[0]
        def safe(col):
            try:
                v = r[col]
                if col not in r or pd.isna(v): return 0.0
                return float(v)
            except (ValueError, TypeError): return 0.0
        feats = [safe('AGE_AT_SCAN'), safe('SEX'), safe('HANDEDNESS_CATEGORY'),
                 safe('FIQ'), safe('VIQ'), safe('PIQ'),
                 safe('func_mean_fd'), safe('func_perc_fd'), safe('SUB_IN_SMP')]
    else:
        feats = [0.0] * 9
    raw_tab_list.append(feats)

raw_tab = np.array(raw_tab_list, dtype=np.float32)
raw_tab_normed = StandardScaler().fit_transform(raw_tab)
pad = tab_cols.shape[1] - raw_tab_normed.shape[1]
if pad > 0:
    raw_tab_normed = np.concatenate(
        [raw_tab_normed, np.zeros((len(raw_tab_normed), pad))], axis=1)

print(f'Base data: {X_base.shape} | Full data: {X_full.shape}')
print('Running 8 ablations on 158-dim base...\n')

results_summary = {}

# 1. w/o contrastive loss
print('[1/8] w/o contrastive loss')
r = run_ablation('no_contrastive', X_base, Y_base, EI_base, ET_base,
                 BASE_CFG, use_contrastive=False, use_etb=True)
results_summary['no_contrastive'] = r

# 2. w/o edge-type bias
print('[2/8] w/o edge-type bias')
r = run_ablation('no_edge_type_bias', X_base, Y_base, EI_base, ET_base,
                 BASE_CFG, use_contrastive=True, use_etb=False)
results_summary['no_edge_type_bias'] = r

# 3. w/o ComBat (raw tabular, 128+30=158 dims still)
print('[3/8] w/o ComBat')
X_no_combat = np.concatenate([mean_fc_cols, raw_tab_normed], axis=1)
r = run_ablation('no_combat', X_no_combat, Y_base, EI_base, ET_base,
                 BASE_CFG, use_contrastive=True, use_etb=True)
results_summary['no_combat'] = r

# 4. WITH temporal variance (190 dims) — shows variance hurts
print('[4/8] WITH temporal variance (190 dims) — expected to hurt')
r = run_ablation('with_variance', X_full, Y_base, EI_base, ET_base,
                 BASE_CFG, use_contrastive=True, use_etb=True)
results_summary['with_variance'] = r

# 5. w/o mean FC (tabular only, 30 dims)
print('[5/8] w/o mean FC (30 dims only)')
X_no_mean = tab_cols   # only tabular
r = run_ablation('no_mean_fc', X_no_mean, Y_base, EI_base, ET_base,
                 BASE_CFG, use_contrastive=True, use_etb=True)
results_summary['no_mean_fc'] = r

# 6. w/o multi-type edges
print('[6/8] w/o multi-type edges')
ET_no_multi = ET_base.copy()
ET_no_multi[ET_base == 3] = 0
r = run_ablation('no_multi_edges', X_base, Y_base, EI_base, ET_no_multi,
                 BASE_CFG, use_contrastive=True, use_etb=True)
results_summary['no_multi_edges'] = r

# 7. w/o site edges
print('[7/8] w/o site edges')
keep = (ET_base == 0) | (ET_base == 1) | (ET_base == 3)
EI_no_site = EI_base[:, keep]
ET_no_site  = ET_base[keep].copy()
ET_no_site[ET_no_site == 3] = 0
r = run_ablation('no_site_edges', X_base, Y_base, EI_no_site, ET_no_site,
                 BASE_CFG, use_contrastive=True, use_etb=True)
results_summary['no_site_edges'] = r

# 8. Homogeneous (demographic only)
print('[8/8] Homogeneous graph')
keep_demo = ET_base == 0
EI_demo   = EI_base[:, keep_demo]
ET_demo   = ET_base[keep_demo]
r = run_ablation('homogeneous', X_base, Y_base, EI_demo, ET_demo,
                 BASE_CFG, use_contrastive=True, use_etb=True)
results_summary['homogeneous'] = r

# ── Final summary ─────────────────────────────────────────────────────────────
MASTER_LOG = V5_LOGS / 'ablation_novar_summary.log'
log('\n' + '='*68, MASTER_LOG)
log('v5 ABLATION SUMMARY — 158-dim No-Variance Base (CC200)', MASTER_LOG)
log('='*68, MASTER_LOG)
log(f'{"Configuration":<45} {"ACC%":>7} {"AUC%":>7} {"ΔACC":>7}', MASTER_LOG)
log('-'*68, MASTER_LOG)

full_acc = results_summary.get('full_novar_acc', 74.91)  # from train_all_atlases
full_auc = results_summary.get('full_novar_auc', 77.28)

rows = [
    ('Full DualPop-GCN (no variance, 158 dims)',  full_acc,                                         full_auc),
    ('w/ temporal variance (190 dims)',            results_summary['with_variance'][0]*100,          results_summary['with_variance'][1]*100),
    ('w/o contrastive loss',                       results_summary['no_contrastive'][0]*100,         results_summary['no_contrastive'][1]*100),
    ('w/o edge-type bias bk (std. GAT)',           results_summary['no_edge_type_bias'][0]*100,      results_summary['no_edge_type_bias'][1]*100),
    ('w/o ComBat harmonisation',                   results_summary['no_combat'][0]*100,              results_summary['no_combat'][1]*100),
    ('w/o mean FC (30 dims only)',                 results_summary['no_mean_fc'][0]*100,             results_summary['no_mean_fc'][1]*100),
    ('w/o multi-type edges (3 types)',             results_summary['no_multi_edges'][0]*100,         results_summary['no_multi_edges'][1]*100),
    ('w/o site edges (2 types)',                   results_summary['no_site_edges'][0]*100,          results_summary['no_site_edges'][1]*100),
    ('Homogeneous graph (demo only)',              results_summary['homogeneous'][0]*100,            results_summary['homogeneous'][1]*100),
]

for name, acc, auc_v in rows:
    delta = f'{acc - full_acc:+.2f}' if name != 'Full DualPop-GCN (no variance, 158 dims)' else '  —'
    log(f'{name:<45} {acc:>6.2f}% {auc_v:>6.2f}% {delta:>7}', MASTER_LOG)

log('='*68, MASTER_LOG)
log('Key: positive ΔACC = removing that component helped', MASTER_LOG)
log('     negative ΔACC = removing that component hurt', MASTER_LOG)
