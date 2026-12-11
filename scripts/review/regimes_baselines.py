"""Step 1 of docs/PLAN_BEYOND_PCA.md: cheap baselines on the current surface data, scored with the plan's criteria.

Field: z~ (Tmin, Tmax, cbrt tp; z per pixel and calendar month; per-pixel trend removed), full 94x120, all days
1980-2025 (setup executed from mask_eval.py). Representation: 60 EOFs.
Methods (K = 10, 30):
  km       : k-means (n_init 10)
  pkm c    : persistence-regularised k-means (Falkena et al. 2020): minimise sum ||z_t - mu_s_t||^2
             + C * #(s_t != s_t+1) over consecutive days, labels by dynamic programming (Viterbi), centroids
             as means; C = c * (mean within-cluster squared distance of km), c in C_LIST. Init from km.
  gmm      : Gaussian mixture, diagonal covariance (n_init 3); predictions use the soft posterior.
Criteria
  1 impact skill, out of sample: 5 blocks of consecutive years; fit PCA + clustering on 4, predict the 5th.
    Prediction of a held-out day = training mean z~ of its type (soft for gmm). ev_* = explained variance of
    Tmin / Tmax / tp z~; bss_* = Brier skill score of per-pixel events (hot: Tmax z > train 90th pct;
    cold: Tmin z < 10th pct; wet: tp z > 90th pct) vs the training base rate, probability = event frequency
    of the type at that pixel in the training years. Averaged over pixels and folds.
  2 stability: seed ARI (3 seeds, all days); split ARI (fit on even vs odd years, label all days).
  3 persistence: mean run length (days) and self-transition probability of the all-days fit (seed 0).
  4 driver signal (secondary, all-days fit): ONI R2 from monthly frequencies (blocked CV) and clusters linked to
    ONI | TNA (FWER), as in mask_eval. MJO / SAM not yet available.
  also eta2, coherence (in sample).
usage: .venv/bin/python -I scripts/review/regimes_baselines.py scripts/review <out_dir>
"""
import sys, os
_src = open(os.path.join(sys.argv[1], 'mask_eval.py')).read()
exec(_src[:_src.index('def pca_scores')])          # A (N, 3*H*W), dates, ntr, enso(), field_stats(), KMeans, ARI
from sklearn.mixture import GaussianMixture

K_LIST = (10, 30)
C_LIST = (0.1, 0.25, 0.5, 1.0)
NE = 60
years = dates.year.values
uy = np.unique(years)
blocks = np.array_split(uy, 5)
consec = np.r_[False, (np.diff(dates.values).astype('timedelta64[D]').astype(int) == 1)]  # day t follows t-1
HW = A.shape[1] // 3


def pca_fit(idx):
    m = A[idx].mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(A[idx] - m, q=NE, center=False, niter=4)
    return lambda rows: ((A[rows] - m) @ V).numpy()


def viterbi(D, C, cons):
    """D (T, K) squared distances; cons[t] True if day t directly follows t-1. Returns labels."""
    T, K = D.shape
    cost = D[0].copy(); back = np.zeros((T, K), dtype=np.int32); back[0] = np.arange(K)
    ar = np.arange(K)
    for t in range(1, T):
        j = int(cost.argmin())
        if cons[t]:
            stay, switch = cost, cost[j] + C
            take = stay <= switch
            back[t] = np.where(take, ar, j); cost = np.where(take, stay, switch) + D[t]
        else:
            back[t] = j; cost = cost[j] + D[t]
    lab = np.empty(T, dtype=np.int64); lab[-1] = int(cost.argmin())
    for t in range(T - 1, 0, -1):
        lab[t - 1] = back[t, lab[t]]
    return lab


def sqdist(Z, M):
    return (Z ** 2).sum(1)[:, None] - 2 * Z @ M.T + (M ** 2).sum(1)[None]


class Method:
    """fit(Z, cons, seed) -> self; predict(Z, cons) -> (hard labels, soft posterior or None)."""

    def __init__(self, kind, K, c=None):
        self.kind, self.K, self.c = kind, K, c

    def fit(self, Z, cons, seed=0):
        K = self.K
        if self.kind in ('km', 'pkm'):
            km = KMeans(K, n_init=10, random_state=seed).fit(Z)
            self.M = km.cluster_centers_
            if self.kind == 'pkm':
                s2 = km.inertia_ / len(Z); self.C = self.c * s2
                lab = km.labels_
                for _ in range(50):
                    new = viterbi(sqdist(Z, self.M), self.C, cons)
                    for k in range(K):
                        if (new == k).any(): self.M[k] = Z[new == k].mean(0)
                    if (new == lab).all(): break
                    lab = new
        else:
            self.g = GaussianMixture(K, covariance_type='diag', n_init=3, random_state=seed, reg_covar=1e-4).fit(Z)
        return self

    def predict(self, Z, cons):
        if self.kind == 'km':
            return sqdist(Z, self.M).argmin(1), None
        if self.kind == 'pkm':
            return viterbi(sqdist(Z, self.M), self.C, cons), None
        P = self.g.predict_proba(Z); return P.argmax(1), P


def onehot(lab, K):
    P = np.zeros((len(lab), K)); P[np.arange(len(lab)), lab] = 1; return P


def impact_skill(tr, te, Ptr, Pte):
    """Ptr / Pte: (n, K) memberships (one-hot or soft). Type means and event rates from training days."""
    Xtr, Xte = A[tr], A[te]
    w = torch.as_tensor(Ptr, dtype=torch.float32); wn = w / w.sum(0, keepdim=True).clamp_min(1e-9)
    mu = wn.T @ Xtr                                                  # (K, 3HW)
    pred = torch.as_tensor(Pte, dtype=torch.float32) @ mu
    m = Xtr.mean(0, keepdim=True)
    out = {}
    for ci, nm in enumerate(('tmin', 'tmax', 'tp')):
        s = slice(ci * HW, (ci + 1) * HW)
        out[f'ev_{nm}'] = 1 - float(((Xte[:, s] - pred[:, s]) ** 2).sum() / ((Xte[:, s] - m[:, s]) ** 2).sum())
    for nm, ci, q, sign in (('hot', 1, 0.9, 1), ('cold', 0, 0.1, -1), ('wet', 2, 0.9, 1)):
        s = slice(ci * HW, (ci + 1) * HW)
        thr = torch.quantile(Xtr[::3, s], q, dim=0)                   # per-pixel threshold (subsampled days)
        etr = ((Xtr[:, s] - thr) * sign > 0).float(); ete = ((Xte[:, s] - thr) * sign > 0).float()
        p = (torch.as_tensor(Pte, dtype=torch.float32) @ (wn.T @ etr)).clamp(0, 1)
        base = etr.mean(0, keepdim=True)
        bs = ((p - ete) ** 2).mean(0); bs0 = ((base - ete) ** 2).mean(0)
        out[f'bss_{nm}'] = float(1 - bs.sum() / bs0.sum())
    return out


def run_lengths(lab):
    starts = np.r_[True, (lab[1:] != lab[:-1]) | ~consec[1:]]
    idx = np.flatnonzero(starts); lens = np.diff(np.r_[idx, len(lab)])
    return lens.mean(), float(((lab[1:] == lab[:-1]) & consec[1:]).sum() / consec[1:].sum())


methods = [(f'k-means', 'km', None), *[(f'persistence k-means c={c:g}', 'pkm', c) for c in C_LIST],
           ('GMM diag (soft)', 'gmm', None)]
rows = []
allidx = np.arange(N)
proj_all = pca_fit(allidx); Z_all = proj_all(allidx)
half = [np.isin(years, uy[h::2]) for h in (0, 1)]
proj_h = [pca_fit(np.flatnonzero(h)) for h in half]
Z_h = [p(allidx) for p in proj_h]
folds = []
for b in blocks:
    te = np.flatnonzero(np.isin(years, b)); tr = np.flatnonzero(~np.isin(years, b))
    p = pca_fit(tr); folds.append((tr, te, p(tr), p(te)))
print('PCA ready', flush=True)

for K in K_LIST:
    for name, kind, c in methods:
        r = dict(method=name, K=K)
        # 1. impact skill, blocked CV over years
        sk = []
        for tr, te, Ztr, Zte in folds:
            mth = Method(kind, K, c).fit(Ztr, consec[tr])
            ltr, ptr = mth.predict(Ztr, consec[tr]); lte, pte = mth.predict(Zte, consec[te])
            sk.append(impact_skill(tr, te, ptr if ptr is not None else onehot(ltr, K),
                                   pte if pte is not None else onehot(lte, K)))
            if kind == 'gmm':   # also the hard-label version of the GMM
                sk[-1].update({f'hard_{k}': v for k, v in impact_skill(tr, te, onehot(ltr, K), onehot(lte, K)).items()})
        r.update(pd.DataFrame(sk).mean().to_dict())
        # 2. stability
        labs = [Method(kind, K, c).fit(Z_all, consec, s).predict(Z_all, consec)[0] for s in (0, 1, 2)]
        r['seed_ari'] = np.mean([adjusted_rand_score(labs[i], labs[j]) for i in range(3) for j in range(i + 1, 3)])
        sl = [Method(kind, K, c).fit(Z_h[h][half[h]], consec[half[h]]).predict(Z_h[h], consec)[0] for h in (0, 1)]
        r['split_ari'] = adjusted_rand_score(*sl)
        # 3. persistence, 4. driver signal and in-sample field stats on the all-days fit
        lab = labs[0]
        r['mean_run'], r['p_stay'] = run_lengths(lab)
        en = enso(lab, K); st = field_stats(lab, K)
        sz = np.bincount(lab, minlength=K) / N * 100
        r.update(oni_r2=en['r2'], n_oni=en['nsig'], eta2=st['eta2'], coh=st['coh'], min_size=sz.min(), max_size=sz.max())
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

df = pd.DataFrame(rows); df.to_csv(f'{out}/regimes_baselines.csv', index=False, float_format='%.4f')
cols = ['method', 'K', 'ev_tmin', 'ev_tmax', 'ev_tp', 'bss_hot', 'bss_cold', 'bss_wet', 'seed_ari', 'split_ari',
        'mean_run', 'p_stay', 'oni_r2', 'n_oni', 'eta2', 'coh', 'min_size', 'max_size']
L = ['# Step 1 baselines (docs/PLAN_BEYOND_PCA.md): surface z~ field, 60 EOFs', '',
     'ev_* / bss_*: out-of-sample (5 blocks of consecutive years) explained variance and Brier skill (hot / cold / wet '
     'day per pixel, vs base rate). seed / split ARI: stability. mean_run: mean type duration (days); p_stay: '
     'P(same type tomorrow). ONI R2, n ONI, eta2, coh: all-days fit, as in mask_eval.', '',
     '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
for _, x in df.iterrows():
    L.append('| ' + ' | '.join(str(x[c]) if c in ('method', 'K') else f'{x[c]:.3f}' for c in cols) + ' |')
if 'hard_ev_tmax' in df:
    g = df[df.method.str.startswith('GMM')]
    L += ['', 'GMM with hard labels instead of the soft posterior: ' + '; '.join(
        f'K={int(x.K)}: ev_tmax {x.hard_ev_tmax:.3f}, bss_hot {x.hard_bss_hot:.3f}, bss_wet {x.hard_bss_wet:.3f}'
        for _, x in g.iterrows())]
open(f'{out}/regimes_baselines.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
