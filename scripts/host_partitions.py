import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C
M = ['RF', 'LGBM', 'XGB_all', 'XGB_MI', 'CNN', 'H_insample', 'H_stack_MI', 'H_stack']
df = C.data_for_protocol('P4')
def mcc(c):
    tn, fp, fn, tp = c; d = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)); return (tp*tn - fp*fn)/d if d > 0 else 0.0
out = {}
for m_ in [0, 1, 2, 3]:
    os.environ['P4_MAP_SEED'] = str(m_)
    rdir = 'results' if m_ == 0 else f'results_map{m_}'
    pdir = 'results_pred' if m_ == 0 else rdir
    fold = {k: [] for k in M}; Y, H, P = [], [], {k: [] for k in M}
    for f in range(5):
        r = json.load(open(f'{rdir}/P4_bin_{f}.json'))['models']
        for k in M: fold[k].append(r[k]['mcc'])
        tr, te = C.split_protocol(df, 'P4', f); z = np.load(f'{pdir}/P4_bin_{f}_pred.npz')
        Y.append(z['y']); H.append(df['src_ip'].values[te])
        for k in M: a = z[k]; P[k].append(a[:, 1] if a.ndim == 2 else a)
    y = np.concatenate(Y); h = np.concatenate(H); hosts, inv = np.unique(h, return_inverse=True)
    Cn = {}
    for k in M:
        p = (np.concatenate(P[k]) >= 0.5).astype(int); c = np.zeros((len(hosts), 4))
        for j, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]): np.add.at(c[:, j], inv, ((y == a) & (p == b)).astype(float))
        Cn[k] = c
    att = np.where(Cn['XGB_all'][:, 2] + Cn['XGB_all'][:, 3] > 0)[0]; ben = np.setdiff1d(np.arange(len(hosts)), att)
    rng = np.random.default_rng(0); W = np.zeros((2000, len(hosts)))
    for b in range(2000): np.add.at(W[b], rng.choice(ben, len(ben)), 1); np.add.at(W[b], rng.choice(att, len(att)), 1)
    res = dict(mean={k: float(np.mean(fold[k])) for k in M}, pooled={k: mcc(Cn[k].sum(0)) for k in M}, folds=fold, comp={})
    i195 = int(np.where(hosts == '192.168.1.195')[0][0])
    for c_, o in [('H_stack', 'XGB_all'), ('H_stack_MI', 'XGB_all'), ('H_stack', 'LGBM'), ('H_stack', 'H_insample'), ('H_stack_MI', 'H_insample')]:
        d = np.array([mcc(W[b] @ Cn[c_]) - mcc(W[b] @ Cn[o]) for b in range(2000)])
        res['comp'][f'{c_}_vs_{o}'] = dict(diff=mcc(Cn[c_].sum(0)) - mcc(Cn[o].sum(0)), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), wins=int(sum(fold[c_][f] > fold[o][f] for f in range(5))),
            drop195=mcc(Cn[c_].sum(0) - Cn[c_][i195]) - mcc(Cn[o].sum(0) - Cn[o][i195]))
    out[m_] = res
    print('map', m_, 'mean', {k: round(v, 3) for k, v in res['mean'].items()})
    print('      pooled', {k: round(v, 3) for k, v in res['pooled'].items()})
    for k, v in res['comp'].items(): print('     ', k, f"{v['diff']:+.3f}", np.round(v['ci'], 3), 'p', round(v['p'], 3), 'wins', v['wins'], 'drop195', f"{v['drop195']:+.3f}")
json.dump(out, open('host_maps.json', 'w'), indent=1)
