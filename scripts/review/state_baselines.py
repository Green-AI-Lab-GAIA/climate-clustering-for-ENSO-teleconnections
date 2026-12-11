"""Step 2 of docs/PLAN_BEYOND_PCA.md: do circulation / state variables give better climate types than the surface field?

Same criteria and target as step 1 (regimes_baselines.py, whose helpers are reused): types are always scored on the
surface z~ field A (Tmin, Tmax, cbrt tp), i.e. "how much does knowing the type tell us about surface weather on
held-out years". Only the representation the clustering sees changes:
  surf        : 60 EOFs of A (step-1 reference)
  circ        : 60 EOFs of the dynamic state: z, u, v at 200/500/850 hPa + msl
  state       : 60 EOFs of all state channels (circ + q 200/500/850, IVT east/north, vimd, OLR, soil moisture)
  state+surf  : 60 EOFs of state and 60 of A, each block scaled to unit total variance, concatenated
State anomalies (../data/era5_state/state_1deg.npz from scripts/download_state_era5.py build): per pixel and
calendar month mean / std and linear trend fitted on the training days (same split as A); ocean pixels of soil
moisture dropped; sqrt(cos lat) weight; each channel scaled to equal total variance. The EOFs are refit inside every
fold / half, so held-out years never shape the representation.
Methods: km (k-means), pkm c=0.25 (persistence k-means, Viterbi), som (batch SOM on a K = rows x cols grid,
Gaussian neighbourhood shrinking to 0.5; the type is the best-matching unit).
usage: .venv/bin/python -I scripts/review/state_baselines.py scripts/review <out_dir> [state_npz]
"""
import sys, os
_d = sys.argv[1]
_src = open(os.path.join(_d, 'regimes_baselines.py')).read()
_pre, _rest = _src.split('methods = [', 1)
exec(_pre)                                  # mask_eval setup (A, dates, ntr, enso, field_stats) + step-1 helpers
STATE = sys.argv[3] if len(sys.argv) > 3 else '../data/era5_state/state_1deg.npz'
CIRC = ('msl',) + tuple(f'{v}{p}' for v in ('z', 'u', 'v') for p in (200, 500, 850))
SOM_GRID = {10: (5, 2), 30: (6, 5)}


def load_state(names_keep=None):
    """Standardised, detrended, weighted state anomalies aligned to `dates` (rows of A). (N, P) float32."""
    f = np.load(STATE, allow_pickle=True)
    X, names, days, lat = f['X'], list(f['names']), pd.DatetimeIndex(f['days']).normalize(), f['lat']
    pos = days.get_indexer(dates)
    assert (pos >= 0).all(), f'state npz misses {int((pos < 0).sum())} of the surface days'
    X = X[pos]
    keep = [i for i, n in enumerate(names) if names_keep is None or n in names_keep]
    mon = dates.month.values - 1
    tt = (dates - dates[0]).days.values / 3652.5
    Dm = np.c_[np.ones(N), tt]
    wlat = np.sqrt(np.cos(np.deg2rad(lat)))[:, None]
    cols = []
    for i in keep:
        x = X[:, i].astype(np.float64)
        if names[i] == 'ttr': x = -x / 3600.                                  # OLR, W m-2
        for m in range(12):
            r = mon == m; rt = r & (np.arange(N) < ntr)
            x[r] = (x[r] - x[rt].mean(0)) / (x[rt].std(0) + 1e-9)
        x = x.reshape(N, -1)
        x -= Dm @ np.linalg.lstsq(Dm[:ntr], x[:ntr], rcond=None)[0]
        x = (x.reshape(N, *X.shape[2:]) * wlat).reshape(N, -1)
        ok = X[:ntr, i].reshape(ntr, -1).std(0) > 1e-3 if names[i] == 'swvl1' else np.ones(x.shape[1], bool)
        x = x[:, ok]
        cols.append((x / np.sqrt((x ** 2).sum() / N)).astype(np.float32))   # unit total variance per channel
    print('state channels', [names[i] for i in keep], flush=True)
    return torch.as_tensor(np.concatenate(cols, 1))


def pca_on(Y, ne=NE):
    def fit(idx):
        m = Y[idx].mean(0, keepdim=True)
        _, _, V = torch.pca_lowrank(Y[idx] - m, q=ne, center=False, niter=4)
        return lambda rows: ((Y[rows] - m) @ V).numpy()
    return fit


def concat_fit(*fits):
    def fit(idx):
        ps = [f(idx) for f in fits]
        sc = [np.sqrt((p(idx) ** 2).sum(1).mean()) for p in ps]           # each block to unit total variance
        return lambda rows: np.concatenate([p(rows) / s for p, s in zip(ps, sc)], 1)
    return fit


class SOM:
    def __init__(self, K, seed=0, iters=40):
        self.r, self.c = SOM_GRID[K]; self.K, self.seed, self.iters = K, seed, iters
        g = np.array([(i, j) for i in range(self.r) for j in range(self.c)], float)
        self.G2 = ((g[:, None] - g[None]) ** 2).sum(-1)

    def fit(self, Z, cons=None, seed=None):
        rng = np.random.default_rng(self.seed if seed is None else seed)
        M = Z[rng.choice(len(Z), self.K, replace=False)].copy()
        s0 = max(self.r, self.c) / 2
        for it in range(self.iters):
            sig = s0 * (0.5 / s0) ** (it / (self.iters - 1))
            H = np.exp(-self.G2 / (2 * sig ** 2))
            b = sqdist(Z, M).argmin(1)
            W = H[b]                                                       # (n, K) neighbourhood weights
            M = (W.T @ Z) / W.sum(0)[:, None]
        self.M = M; return self

    def predict(self, Z, cons=None):
        return sqdist(Z, self.M).argmin(1), None


def make(kind, K, c=None):
    return SOM(K) if kind == 'som' else Method(kind, K, c)


methods = [('k-means', 'km', None), ('persistence k-means c=0.25', 'pkm', 0.25), ('SOM', 'som', None)]
allidx = np.arange(N)
half = [np.isin(years, uy[h::2]) for h in (0, 1)]
fold_idx = [(np.flatnonzero(~np.isin(years, b)), np.flatnonzero(np.isin(years, b))) for b in blocks]
S_all = load_state(); S_circ = load_state(CIRC)
reps = {'surf': pca_fit, 'circ': pca_on(S_circ), 'state': pca_on(S_all)}
reps['state+surf'] = concat_fit(reps['state'], pca_fit)

rows = []
for rep, fit in reps.items():
    Z_all = fit(allidx)(allidx)
    Z_h = [fit(np.flatnonzero(h))(allidx) for h in half]
    folds = []
    for tr, te in fold_idx:
        p = fit(tr); folds.append((tr, te, p(tr), p(te)))
    print('representation ready:', rep, Z_all.shape, flush=True)
    for K in K_LIST:
        for name, kind, c in methods:
            r = dict(rep=rep, method=name, K=K)
            sk = []
            for tr, te, Ztr, Zte in folds:
                mth = make(kind, K, c).fit(Ztr, consec[tr])
                ltr, _ = mth.predict(Ztr, consec[tr]); lte, _ = mth.predict(Zte, consec[te])
                sk.append(impact_skill(tr, te, onehot(ltr, K), onehot(lte, K)))
            r.update(pd.DataFrame(sk).mean().to_dict())
            labs = [make(kind, K, c).fit(Z_all, consec, s).predict(Z_all, consec)[0] for s in (0, 1, 2)]
            r['seed_ari'] = np.mean([adjusted_rand_score(labs[i], labs[j]) for i in range(3) for j in range(i + 1, 3)])
            sl = [make(kind, K, c).fit(Z_h[h][half[h]], consec[half[h]]).predict(Z_h[h], consec)[0] for h in (0, 1)]
            r['split_ari'] = adjusted_rand_score(*sl)
            lab = labs[0]
            r['mean_run'], r['p_stay'] = run_lengths(lab)
            en = enso(lab, K); st = field_stats(lab, K)
            sz = np.bincount(lab, minlength=K) / N * 100
            r.update(oni_r2=en['r2'], n_oni=en['nsig'], eta2=st['eta2'], coh=st['coh'], min_size=sz.min(),
                     max_size=sz.max())
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

df = pd.DataFrame(rows); df.to_csv(f'{out}/state_baselines.csv', index=False, float_format='%.4f')
cols = ['rep', 'method', 'K', 'ev_tmin', 'ev_tmax', 'ev_tp', 'bss_hot', 'bss_cold', 'bss_wet', 'seed_ari',
        'split_ari', 'mean_run', 'p_stay', 'oni_r2', 'n_oni', 'eta2', 'coh', 'min_size', 'max_size']
L = ['# Step 2 baselines (docs/PLAN_BEYOND_PCA.md): clustering representation vs surface impact skill', '',
     'rep = what the clustering sees (surf: 60 EOFs of the surface z~ field; circ: z/u/v 200-500-850 + msl; state: '
     'all state channels; state+surf: both). All scores are on the surface field, as in step 1: ev_* / bss_* out of '
     'sample over 5 blocks of consecutive years; seed / split ARI; mean_run (days), p_stay; ONI R2, n ONI; eta2 and '
     'coh of the surface field (in sample).', '',
     '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
for _, x in df.iterrows():
    L.append('| ' + ' | '.join(str(x[c]) if c in ('rep', 'method', 'K') else f'{x[c]:.3f}' for c in cols) + ' |')
open(f'{out}/state_baselines.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
