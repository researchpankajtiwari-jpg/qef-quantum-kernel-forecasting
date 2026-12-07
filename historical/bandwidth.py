"""Evaluate every fixed angle scale on the original evaluation dates.
Called with historical.csv and output directory, as for qef_first_pass.py.
"""
from pathlib import Path
base = Path(__file__).with_name('qef_first_pass.py').read_text()
exec(base.split('orig_out=')[0])
rows, geometry = [], []
for left in range(520, N, 24):
    train = np.arange(left-1)
    test = np.arange(left, min(left+24, N))
    for label, (q, entangle) in zip('ABC', cfgs):
        angles, heldout, _ = transform(X[train], X[test], q)
        for scale in (.125, .25, .5, 1., 2.):
            u = zstates(angles*scale, q, entangle)
            v = zstates(heldout*scale, q, entangle)
            K = gram(u, u)
            scores = SVC(kernel='precomputed').fit(K, y[train]).decision_function(gram(v, u))
            for i, s in zip(test, scores):
                rows.append(dict(block=str(dates[left]), origin=str(dates[i]), y=y[i], circuit=label, scale=scale, score=s))
            centered = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
            labels = y[train] - y[train].mean()
            alignment = (labels @ centered @ labels)/(np.linalg.norm(centered)*(labels @ labels))
            ev = np.maximum(0, np.linalg.eigvalsh(K))
            off = K[np.triu_indices(len(K),1)]
            geometry.append(dict(block=str(dates[left]), circuit=label, scale=scale, off_sd=off.std(), off_mean=off.mean(), effective_rank=ev.sum()**2/(ev@ev), leading_share=ev[-1]/ev.sum(), centered_alignment=alignment))
p = pd.DataFrame(rows)
p.to_csv(O/'fixed_bandwidth_predictions.csv', index=False)
pd.DataFrame(geometry).to_csv(O/'fixed_bandwidth_geometry.csv', index=False)
summary_rows = []
for (circuit, scale), group in p.groupby(['circuit','scale']):
    scores, weights = [], []
    for _, block in group.groupby('block'):
        if block.y.nunique() < 2: continue
        scores.append(roc_auc_score(block.y,block.score))
        weights.append(block.y.sum()*(len(block)-block.y.sum()))
    summary_rows.append(dict(circuit=circuit, scale=scale, auc=roc_auc_score(group.y,group.score), within_block=np.average(scores,weights=weights)))
pd.DataFrame(summary_rows).to_csv(O/'fixed_bandwidth.csv',index=False)
