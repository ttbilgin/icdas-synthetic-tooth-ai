"""02_analysis.py  Main statistical analysis (runs on the anonymised tables only).
Usage: python 02_analysis.py --data DATA_DIR --tables TABLE_DIR --logs LOG_DIR
Inputs : 02_ANALIZ/veri/{participants,responses_long,images}.csv
Outputs: 02_ANALIZ/tablolar/*.csv, 02_ANALIZ/loglar/02_results.json
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
import statsmodels.formula.api as smf
import statsmodels.api as sm
warnings.filterwarnings('ignore')

import argparse
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=ROOT/'veri'); ap.add_argument('--tables', default=ROOT/'tablolar'); ap.add_argument('--logs', default=ROOT/'loglar')
a = ap.parse_args(); D, T, L = Path(a.data), Path(a.tables), Path(a.logs)
T.mkdir(parents=True, exist_ok=True); L.mkdir(parents=True, exist_ok=True)
B, SEED, K = 2000, 42, 7
GROUPS = ['specialist', 'general_dentist', 'student']

# ---------- metrics from confusion matrix (fast, used inside bootstrap) ----------
def cmat(y, p): return np.bincount(K*np.asarray(y, int)+np.asarray(p, int), minlength=K*K).reshape(K, K)
def acc(cm): return np.trace(cm)/cm.sum()
def macro_f1(cm):
    tp = np.diag(cm); pp = cm.sum(0); ap = cm.sum(1)
    f = np.divide(2*tp, pp+ap, out=np.zeros(K), where=(pp+ap) > 0); return f[ap > 0].mean()
W = (np.subtract.outer(np.arange(K), np.arange(K))**2)/(K-1)**2
def qwk(cm):
    n = cm.sum(); e = np.outer(cm.sum(1), cm.sum(0))/n; return 1-(W*cm).sum()/(W*e).sum()
def within1(y, p): return np.mean(np.abs(np.asarray(y)-np.asarray(p)) <= 1)
MET = {'accuracy': acc, 'macro_f1': macro_f1, 'qwk': qwk}
def all_metrics(y, p):
    cm = cmat(y, p); return {m: f(cm) for m, f in MET.items()} | {'within1': within1(y, p), 'mae': np.mean(np.abs(np.asarray(y)-np.asarray(p)))}
def per_class(y, p):
    cm = cmat(y, p); tp = np.diag(cm); fn = cm.sum(1)-tp; fp = cm.sum(0)-tp; tn = cm.sum()-tp-fn-fp
    return pd.DataFrame({'icdas': range(K), 'n': cm.sum(1), 'sensitivity': tp/(tp+fn), 'specificity': tn/(tn+fp),
                         'ppv': np.divide(tp, tp+fp, out=np.full(K, np.nan), where=(tp+fp) > 0)})
def ci(a): return np.percentile(a, [2.5, 97.5])
def fmt(v, lo, hi): return f'{v:.3f} ({lo:.3f}-{hi:.3f})'

# ---------- data ----------
img = pd.read_csv(D/'images.csv'); part = pd.read_csv(D/'participants.csv'); resp = pd.read_csv(D/'responses_long.csv')
ev = img[img.reader_evaluated].sort_values('item').reset_index(drop=True)
R = resp.pivot(index='participant', columns='item', values='reader_icdas')[ev.item]       # 15 x 127
pid = list(R.index); grp = part.set_index('participant').loc[pid, 'group'].values
y = ev.true_icdas.values; m = ev.cv_pred.values
out = {}

def model_block(df, pred, probs, name, rng):
    yy, pp = df.true_icdas.values.astype(int), df[pred].values.astype(int); P = df[probs].values
    point = all_metrics(yy, pp); point['macro_auc'] = roc_auc_score(yy, P, multi_class='ovr', average='macro')
    bs = {k: [] for k in point}
    for _ in range(B):
        i = rng.integers(0, len(yy), len(yy)); cm = cmat(yy[i], pp[i])
        for k, f in MET.items(): bs[k].append(f(cm))
        bs['within1'].append(within1(yy[i], pp[i])); bs['mae'].append(np.mean(np.abs(yy[i]-pp[i])))
        bs['macro_auc'].append(roc_auc_score(yy[i], P[i], multi_class='ovr', average='macro') if len(set(yy[i])) == K else np.nan)
    return {'set': name, 'n': len(yy)} | {k: fmt(v, *ci(np.array(bs[k])[~np.isnan(bs[k])])) for k, v in point.items()}, point

# ---------- A3 model performance ----------
rng = np.random.default_rng(SEED)
cvp = [f'cv_p{k}' for k in range(K)]; stp = [f'std_p{k}' for k in range(K)]
rows = []
for df, pr, pb, nm in [(img, 'cv_pred', cvp, 'CV out-of-fold, all images'), (ev, 'cv_pred', cvp, 'CV out-of-fold, reader evaluation set'),
                       (img[img.std_test], 'std_pred', stp, 'Hold-out test split (standard model)')]:
    r, pt = model_block(df.reset_index(drop=True), pr, pb, nm, rng); rows.append(r); out[f'model_{nm}'] = pt
pd.DataFrame(rows).to_csv(T/'T_model_performance.csv', index=False)
fold = img.groupby('cv_fold').apply(lambda d: pd.Series(all_metrics(d.true_icdas, d.cv_pred) | {'n': len(d)}))
fold.to_csv(T/'T_model_cv_folds.csv')
auc_cls = pd.DataFrame({'icdas': range(K), 'auc_cv_all': [roc_auc_score(img.true_icdas == k, img[f'cv_p{k}']) for k in range(K)],
                        'auc_std_test': [roc_auc_score(img[img.std_test].true_icdas == k, img[img.std_test][f'std_p{k}']) for k in range(K)]})
auc_cls.to_csv(T/'T_model_auc_per_class.csv', index=False)

# ---------- A4 readers vs model on the 127-image evaluation set ----------
rng = np.random.default_rng(SEED)
Rv = R.values; n = len(y)
def rmet(i, ridx, f): return np.array([f(cmat(y[i], Rv[r, i])) for r in ridx])
indiv = []
for r, p in enumerate(pid):
    pt = all_metrics(y, Rv[r]); bs = np.array([[f(cmat(y[i], Rv[r, i])) for f in MET.values()] for i in [rng.integers(0, n, n) for _ in range(B)]])
    mc = (y == m); rc = (y == Rv[r]); tab = [[np.sum(mc & rc), np.sum(mc & ~rc)], [np.sum(~mc & rc), np.sum(~mc & ~rc)]]
    indiv.append({'participant': p, 'group': grp[r]} | {k: fmt(pt[k], *ci(bs[:, j])) for j, k in enumerate(MET)} |
                 {'within1': round(pt['within1'], 3), 'model_only_correct': tab[0][1], 'reader_only_correct': tab[1][0],
                  'mcnemar_p': mcnemar(tab, exact=True).pvalue})
ind = pd.DataFrame(indiv); ind['mcnemar_p_holm'] = multipletests(ind.mcnemar_p, method='holm')[1]
ind.to_csv(T/'T_readers_individual.csv', index=False)

# group means with two-way (images x readers) bootstrap, and model-minus-group differences
rng = np.random.default_rng(SEED)
gidx = {g: np.where(grp == g)[0] for g in GROUPS}; gidx['all_readers'] = np.arange(len(pid))
grows = []
for g, ix in gidx.items():
    pt = {k: np.mean([f(cmat(y, Rv[r])) for r in ix]) for k, f in MET.items()}
    mp = {k: f(cmat(y, m)) for k, f in MET.items()}
    bs, bd = [], []
    for _ in range(B):
        i = rng.integers(0, n, n); rr = rng.choice(ix, len(ix), replace=True)
        gv = [rmet(i, rr, f).mean() for f in MET.values()]; mv = [f(cmat(y[i], m[i])) for f in MET.values()]
        bs.append(gv); bd.append(np.subtract(mv, gv))
    bs, bd = np.array(bs), np.array(bd)
    grows.append({'group': g, 'n_readers': len(ix)} | {k: fmt(pt[k], *ci(bs[:, j])) for j, k in enumerate(MET)} |
                 {f'model_minus_group_{k}': fmt(mp[k]-pt[k], *ci(bd[:, j])) for j, k in enumerate(MET)} |
                 {'reader_accuracy_range': f'{min(acc(cmat(y, Rv[r])) for r in ix):.3f}-{max(acc(cmat(y, Rv[r])) for r in ix):.3f}'})
    out[f'group_{g}'] = pt
pd.DataFrame(grows).to_csv(T/'T_groups_vs_model.csv', index=False)

# per-class sensitivity/specificity: model and pooled groups
pc = [per_class(y, m).assign(rater='model')]
for g in GROUPS:
    ix = gidx[g]; pc.append(per_class(np.tile(y, len(ix)), Rv[ix].ravel()).assign(rater=g))
pd.concat(pc).to_csv(T/'T_per_class.csv', index=False)
for nm, yy, pp in [('model', y, m)] + [(g, np.tile(y, len(gidx[g])), Rv[gidx[g]].ravel()) for g in GROUPS]:
    pd.DataFrame(cmat(yy, pp), index=[f'true_{k}' for k in range(K)], columns=[f'pred_{k}' for k in range(K)]).to_csv(T/f'CM_{nm}.csv')

# ---------- A5 regression models ----------
long = pd.DataFrame({'item': np.tile(ev.item, len(pid)), 'rater': np.repeat(grp, n), 'participant': np.repeat(pid, n), 'correct': (Rv == y).ravel().astype(int)})
long = pd.concat([long, pd.DataFrame({'item': ev.item, 'rater': 'model', 'participant': 'model', 'correct': (m == y).astype(int)})])
gee = smf.gee("correct ~ C(rater, Treatment('model'))", 'item', long, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
g2 = smf.gee("correct ~ C(rater, Treatment('specialist'))", 'item', long[long.rater != 'model'], family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
def ortab(res, name):
    c = res.conf_int(); return pd.DataFrame({'model': name, 'term': res.params.index, 'OR': np.exp(res.params), 'OR_low': np.exp(c[0]), 'OR_high': np.exp(c[1]), 'p': res.pvalues})
hum = long[long.rater != 'model']
glmm = sm.BinomialBayesMixedGLM.from_formula("correct ~ C(rater, Treatment('specialist'))", {'item': '0 + C(item)', 'reader': '0 + C(participant)'}, hum).fit_vb()
gl = pd.DataFrame({'model': 'GLMM (VB), random item + reader', 'term': glmm.model.exog_names, 'OR': np.exp(glmm.fe_mean),
                   'OR_low': np.exp(glmm.fe_mean-1.96*glmm.fe_sd), 'OR_high': np.exp(glmm.fe_mean+1.96*glmm.fe_sd), 'p': np.nan})
pd.concat([ortab(gee, 'GEE vs model'), ortab(g2, 'GEE humans vs specialist'), gl]).round(4).to_csv(T/'T_regression.csv', index=False)
kw = stats.kruskal(*[[acc(cmat(y, Rv[r])) for r in gidx[g]] for g in GROUPS]); out['kruskal_wallis_reader_accuracy'] = {'H': kw.statistic, 'p': kw.pvalue}

# ---------- A6 agreement ----------
ag = []
for g, ix in gidx.items():
    tab, _ = aggregate_raters(Rv[ix].T, n_cat=K)
    pw = [qwk(cmat(Rv[a], Rv[b])) for k, a in enumerate(ix) for b in ix[k+1:]]
    ag.append({'group': g, 'fleiss_kappa': fleiss_kappa(tab), 'mean_pairwise_qwk': np.mean(pw), 'pairwise_qwk_range': f'{min(pw):.3f}-{max(pw):.3f}'})
pd.DataFrame(ag).to_csv(T/'T_agreement.csv', index=False)

# ---------- A7 sensitivity analyses (accuracy) ----------
def scen(mask_items, mask_readers, name):
    yy, mm = y[mask_items], m[mask_items]; r = {'scenario': name, 'n_items': int(mask_items.sum()), 'n_readers': int(mask_readers.sum()), 'model': acc(cmat(yy, mm))}
    for g in GROUPS:
        ix = [i for i in gidx[g] if mask_readers[i]]; r[g] = np.mean([acc(cmat(yy, Rv[i][mask_items])) for i in ix])
    return r
allI = np.ones(n, bool); allR = np.ones(len(pid), bool)
sess = ev.reader_section.values; regen = ev.regenerated_oct2026.values; masked = ev.text_label_masked.values
rep = part.set_index('participant').loc[pid, 'session1_repeated'].values
sc = [scen(allI, allR, 'primary (all)'), scen(~regen, allR, 'excluding 8 regenerated ICDAS 3 images'),
      scen(allI, ~rep, 'excluding 3 readers who repeated session 1'), scen(sess == 'session1', allR, 'session 1 only'),
      scen(sess == 'session2', allR, 'session 2 only'), scen(masked, allR, 'text-label masked images'),
      scen(~masked, allR, 'unmasked images'),
      scen(ev.std_test.values, allR, 'items in standard hold-out test split')]
sc_std = scen(ev.std_test.values, allR, 'standard model on its hold-out test items'); sc_std['model'] = acc(cmat(y[ev.std_test.values], ev.std_pred.values[ev.std_test.values].astype(int)))
pd.DataFrame(sc + [sc_std]).to_csv(T/'T_sensitivity.csv', index=False)
icd3 = ev.true_icdas.values == 3
out['icdas3_regenerated_model_correct'] = f'{int((m[icd3 & regen] == 3).sum())}/{int((icd3 & regen).sum())}'
out['icdas3_original_model_correct'] = f'{int((m[icd3 & ~regen] == 3).sum())}/{int((icd3 & ~regen).sum())}'
out['icdas3_regenerated_readers_acc'] = float((Rv[:, icd3 & regen] == 3).mean()); out['icdas3_original_readers_acc'] = float((Rv[:, icd3 & ~regen] == 3).mean())

# ---------- A7b shortcut check: text-label masks are class-dependent -> compare model vs groups within masked / unmasked items ----------
pd.crosstab(img.true_icdas, img.text_label_masked).rename(columns={False: 'unmasked', True: 'masked'}).assign(
    model_acc_masked=img[img.text_label_masked].groupby('true_icdas').apply(lambda d: (d.cv_pred == d.true_icdas).mean()),
    model_acc_unmasked=img[~img.text_label_masked].groupby('true_icdas').apply(lambda d: (d.cv_pred == d.true_icdas).mean())).to_csv(T/'T_mask_by_class.csv')
rng = np.random.default_rng(SEED); sub = []
for nm, mk in [('all items', allI), ('unmasked items', ~masked), ('masked items', masked)]:
    yy, mm, RR = y[mk], m[mk], Rv[:, mk]; nn = len(yy); ma = acc(cmat(yy, mm)); r = {'subset': nm, 'n_items': nn, 'model_accuracy': ma}
    for g in GROUPS + ['all_readers']:
        ix = gidx[g]; ga = np.mean([acc(cmat(yy, RR[i])) for i in ix]); bd = []
        for _ in range(B):
            i = rng.integers(0, nn, nn); rr = rng.choice(ix, len(ix), replace=True)
            bd.append(acc(cmat(yy[i], mm[i])) - np.mean([acc(cmat(yy[i], RR[q, i])) for q in rr]))
        r[f'{g}_accuracy'] = ga; r[f'model_minus_{g}'] = fmt(ma-ga, *ci(bd))
    sub.append(r)
pd.DataFrame(sub).to_csv(T/'T_subset_masked.csv', index=False)
out['subset_masked'] = sub

# ---------- perceived category alignment: majority vote of the 15 readers; ICDAS 1/2 confusion ----------
mv = []
for j in range(n):
    cnt = np.bincount(Rv[:, j], minlength=K); top = np.flatnonzero(cnt == cnt.max())
    mv.append({'item': ev.item[j], 'true_icdas': y[j], 'majority': top[0] if len(top) == 1 else -1, 'tie': len(top) > 1, 'share_correct': cnt[y[j]]/len(pid)})
mv = pd.DataFrame(mv); mv['majority_correct'] = mv.majority == mv.true_icdas
mvt = mv.groupby('true_icdas').agg(n=('item', 'size'), majority_correct=('majority_correct', 'sum'), ties=('tie', 'sum'), mean_share_correct=('share_correct', 'mean'))
mvt.loc['all'] = [len(mv), mv.majority_correct.sum(), mv.tie.sum(), mv.share_correct.mean()]
mvt.to_csv(T/'T_majority_vote.csv')
c12 = []
for nm, yy, pp in [('model', y, m)] + [(g, np.tile(y, len(gidx[g])), Rv[gidx[g]].ravel()) for g in GROUPS]:
    c12.append({'rater': nm, 'icdas1_called_2': np.mean(pp[yy == 1] == 2), 'icdas2_called_1': np.mean(pp[yy == 2] == 1),
                'icdas1_2_any_confusion': (np.sum((yy == 1) & (pp == 2)) + np.sum((yy == 2) & (pp == 1)))/np.sum((yy == 1) | (yy == 2))})
pd.DataFrame(c12).round(4).to_csv(T/'T_icdas1_2.csv', index=False)
out['majority_vote_correct'] = f"{int(mv.majority_correct.sum())}/{len(mv)}"; out['majority_vote_ties'] = int(mv.tie.sum())
json.dump(out, open(L/'02_results.json', 'w'), indent=1, default=str)
print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(grows).iloc[:, :6].to_string()); print(ind[['participant', 'group', 'accuracy', 'mcnemar_p', 'mcnemar_p_holm']].to_string())
print(pd.DataFrame(ag).round(3).to_string()); print(pd.DataFrame(sc + [sc_std]).round(3).to_string()); print({k: out[k] for k in out if k.startswith(('icdas3', 'kruskal'))}); print(pd.DataFrame(sub).round(3).T.to_string())
print(pd.concat([ortab(gee, 'GEE vs model'), ortab(g2, 'GEE humans'), gl]).round(3).to_string())
