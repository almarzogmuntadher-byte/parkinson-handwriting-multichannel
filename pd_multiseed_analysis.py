# pd_multiseed_analysis.py
# ==============================================================================
# تحلیل آماری و نمودارهای نهایی بر اساس خروجی pd_multiseed_train.py
# (به torch نیاز ندارد؛ فقط numpy/pandas/scipy/sklearn/matplotlib/Pillow)
#
# خروجی‌ها در  <ROOT>/analysis/ :
#   tables/per_seed_metrics.csv       معیارهای هر (مدل، seed)
#   tables/summary_by_model.csv       میانگین±SD، CI95 (t) و CI بوت‌استرپ، معیارهای ensemble
#   tables/comparisons.csv            آزمون‌های جفتی (نوآوری در برابر baseline، ترکیب در برابر اجزا، synergy)
#   tables/friedman_ranks.csv         رتبه‌ی میانگین سناریوها + Friedman + CD نِمنی
#   tables/confusion_mean_counts.csv  ماتریس درهم‌ریختگی میانگین
#   figures/*.png                     نمودارها
#   report.txt                        خلاصه‌ی متنی
#
# اجرا:  python pd_multiseed_analysis.py [--root pd_multiseed_outputs] [--boot 2000]
# ==============================================================================

import os
import re
import glob
import json
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (average_precision_score, roc_curve, precision_recall_curve)

warnings.filterwarnings('ignore')

# ------------------------------ تنظیمات --------------------------------------
ROOT         = 'pd_multiseed_outputs'
N_BOOT       = 2000
ALPHA        = 0.05
THR          = 0.5
PRIMARY      = 'auc'      # معیار اصلی (مستقل از threshold؛ برای مدل‌های degenerate هم گمراه‌کننده نیست)
N_CORRECT    = 1          # تعداد نمونه‌ی درست در تصویر نمونه‌ها
N_WRONG      = 8          # تعداد نمونه‌ی غلط
SAMPLE_MODE  = 'confident'  # 'confident' = غلط‌هایی که مدل با اطمینان بالا انجام داده | 'random'
PATH_REMAP   = None       # مثلاً ('/home/user20/Parki', '/data/Parki') اگر تحلیل را روی ماشین دیگر اجرا می‌کنید
RNG_SEED     = 12345

CORE = ['acc', 'bal_acc', 'sens', 'spec', 'prec', 'f1', 'mcc', 'auc']
SUFFIX2SCEN = {'': 'Baseline', 'MultiScaleAttention': 'MSA', 'MorphChannels': 'Morph',
               'MorphChannelsMultiScaleAttention': 'Morph+MSA', 'GradientChannels': 'Gradient',
               'GradientChannelsMultiScaleAttention': 'Gradient+MSA'}
SCEN_ORDER = list(SUFFIX2SCEN.values())
SCEN_COLORS = dict(zip(SCEN_ORDER, ['#7f7f7f', '#bcbd22', '#1f77b4', '#17becf', '#d62728', '#ff7f0e']))


def parse_name(name):
    m = re.match(r'^ResNet(\d+)(?:_(.+))?$', name)
    if not m:
        return None, name
    return int(m.group(1)), SUFFIX2SCEN.get(m.group(2) or '', m.group(2))


# ============================ معیارها ==========================================
def auc_fast(y, p):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def counts(y, pred):
    return (int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum()),
            int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum()))


def core_metrics(y, p, thr=THR):
    pred = (p >= thr).astype(int)
    tp, tn, fp, fn = counts(y, pred)
    n = len(y)
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return dict(acc=(tp + tn) / n, bal_acc=np.nanmean([sens, spec]), sens=sens, spec=spec,
                prec=prec, f1=f1, mcc=mcc, auc=auc_fast(y, p))


def ece_score(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def full_metrics(y, p, thr=THR):
    d = core_metrics(y, p, thr)
    pred = (p >= thr).astype(int)
    tp, tn, fp, fn = counts(y, pred)
    n = len(y)
    d['npv'] = tn / (tn + fn) if tn + fn else 0.0
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    d['kappa'] = (d['acc'] - pe) / (1 - pe) if pe < 1 else 0.0
    d['ap'] = average_precision_score(y, p) if len(np.unique(y)) > 1 else np.nan
    d['brier'] = float(np.mean((p - y) ** 2))
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    d['logloss'] = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    d['ece'] = ece_score(y, p)
    d['pos_rate'] = float(pred.mean())
    return d


def t_ci(x, level=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return m - h, m + h


# ============================ آزمون‌های آماری ==================================
def delong_p(y, pa, pb):
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if m == 0 or n == 0:
        return np.nan

    def comps(p):
        X, Y = p[pos], p[~pos]
        tx, ty, tz = stats.rankdata(X), stats.rankdata(Y), stats.rankdata(np.concatenate([X, Y]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        return auc, (tz[:m] - tx) / n, 1 - (tz[m:] - ty) / m

    aA, v10A, v01A = comps(pa)
    aB, v10B, v01B = comps(pb)
    S = np.cov(np.vstack([v10A, v10B])) / m + np.cov(np.vstack([v01A, v01B])) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return np.nan
    return float(2 * stats.norm.sf(abs((aA - aB) / np.sqrt(var))))


def mcnemar_p(y, pa, pb, thr=THR):
    ca, cb = (pa >= thr).astype(int) == y, (pb >= thr).astype(int) == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def seeds_needed(d, power=0.8, alpha=ALPHA):
    d = np.asarray(d, float)
    if len(d) < 2 or d.std(ddof=1) == 0 or d.mean() == 0:
        return np.nan
    dz = abs(d.mean()) / d.std(ddof=1)
    for n in range(2, 300):
        df = n - 1
        tc = stats.t.ppf(1 - alpha / 2, df)
        nc = dz * np.sqrt(n)
        pw = 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        if pw >= power:
            return n
    return 300


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(order) - k) * p[i])
        out[i] = min(1.0, run)
    return out


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, run = len(order), 1.0
    for k in range(m - 1, -1, -1):
        i = order[k]
        run = min(run, p[i] * m / (k + 1))
        out[i] = min(1.0, run)
    return out


# ============================ بارگذاری داده ====================================
def load_runs(root):
    runs = {}
    for sd in sorted(glob.glob(os.path.join(root, 'seed_*'))):
        try:
            seed = int(os.path.basename(sd).split('_')[1])
        except ValueError:
            continue
        for f in glob.glob(os.path.join(sd, 'predictions', '*_external.csv')):
            name = os.path.basename(f)[:-len('_external.csv')]
            runs[(name, seed)] = pd.read_csv(f)
    if not runs:
        raise FileNotFoundError(f'هیچ پیش‌بینی‌ای در {root}/seed_*/predictions پیدا نشد.')
    return runs


def sort_key(name):
    d, s = parse_name(name)
    return (d if d is not None else 999, SCEN_ORDER.index(s) if s in SCEN_ORDER else 99, name)


# ============================ بوت‌استرپ ========================================
def make_boot_idx(n, B, rng, groups=None):
    if groups is None:
        return rng.integers(0, n, size=(B, n))
    uniq = np.unique(groups)
    members = [np.where(groups == g)[0] for g in uniq]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[i] for i in pick]))
    return out


def boot_model(y, plist, boots):
    """میانگینِ معیار روی seedها، برای هر نمونه‌ی بوت‌استرپ (نمونه‌گیری مجدد تصاویر)."""
    res = {k: np.zeros(len(boots)) for k in CORE}
    for b, idx in enumerate(boots):
        yb = y[idx]
        acc = {k: [] for k in CORE}
        for p in plist:
            m = core_metrics(yb, p[idx])
            for k in CORE:
                acc[k].append(m[k])
        for k in CORE:
            res[k][b] = np.nanmean(acc[k])
    return res


# ============================ مقایسه‌های جفتی ==================================
def build_comparisons(depth_map):
    specs = [
        ('MSA vs Baseline', {'MSA': 1, 'Baseline': -1}),
        ('Morph vs Baseline', {'Morph': 1, 'Baseline': -1}),
        ('Morph+MSA vs Baseline', {'Morph+MSA': 1, 'Baseline': -1}),
        ('Gradient vs Baseline', {'Gradient': 1, 'Baseline': -1}),
        ('Gradient+MSA vs Baseline', {'Gradient+MSA': 1, 'Baseline': -1}),
        ('Morph+MSA vs Morph', {'Morph+MSA': 1, 'Morph': -1}),
        ('Morph+MSA vs MSA', {'Morph+MSA': 1, 'MSA': -1}),
        ('Gradient+MSA vs Gradient', {'Gradient+MSA': 1, 'Gradient': -1}),
        ('Gradient+MSA vs MSA', {'Gradient+MSA': 1, 'MSA': -1}),
        ('Morph vs Gradient', {'Morph': 1, 'Gradient': -1}),
        ('Morph+MSA vs Gradient+MSA', {'Morph+MSA': 1, 'Gradient+MSA': -1}),
        ('Synergy Morph x MSA', {'Morph+MSA': 1, 'Morph': -1, 'MSA': -1, 'Baseline': 1}),
        ('Synergy Gradient x MSA', {'Gradient+MSA': 1, 'Gradient': -1, 'MSA': -1, 'Baseline': 1}),
    ]
    out = []
    for label, w in specs:
        units = {}
        for depth, sm in depth_map.items():
            if all(s in sm for s in w):
                units[depth] = {sm[s]: v for s, v in w.items()}
        if units:
            out.append((label, units))
    return out


def run_comparisons(y, PROB, V, BOOT, seeds, depth_map, metrics):
    rows = []
    ens = {m: np.mean([PROB[m][s] for s in seeds], axis=0) for m in PROB}
    for label, units in build_comparisons(depth_map):
        groups = [(str(d), [u]) for d, u in sorted(units.items())]
        if len(units) > 1:
            groups.append(('ALL', list(units.values())))
        for gname, ulist in groups:
            simple = (len(ulist) == 1 and len(ulist[0]) == 2 and not label.startswith('Synergy'))
            for metric in metrics:
                per_unit = [sum(w * V[m][metric] for m, w in u.items()) for u in ulist]
                d = np.mean(per_unit, axis=0)
                db = np.mean([sum(w * BOOT[m][metric] for m, w in u.items()) for u in ulist], axis=0)
                n = len(d)
                r = {'comparison': label, 'depth': gname, 'metric': metric, 'n_seeds': n,
                     'mean_diff': d.mean(), 'sd_diff': d.std(ddof=1) if n > 1 else np.nan}
                lo, hi = t_ci(d)
                r['t_ci_lo'], r['t_ci_hi'] = lo, hi
                if n > 1 and d.std(ddof=1) > 0:
                    r['p_t_seeds'] = float(stats.ttest_1samp(d, 0).pvalue)
                    r['cohen_dz'] = d.mean() / d.std(ddof=1)
                else:
                    r['p_t_seeds'], r['cohen_dz'] = np.nan, np.nan
                r['seeds_positive'] = f'{int((d > 0).sum())}/{n}'
                try:
                    r['p_wilcoxon'] = float(stats.wilcoxon(d).pvalue) if n >= 6 else np.nan
                except ValueError:
                    r['p_wilcoxon'] = np.nan
                if len(ulist) > 1 and n > 0:
                    blocks = np.concatenate(per_unit)
                    r['p_t_blocks'] = float(stats.ttest_1samp(blocks, 0).pvalue) if blocks.std(ddof=1) > 0 else np.nan
                else:
                    r['p_t_blocks'] = np.nan
                r['boot_ci_lo'], r['boot_ci_hi'] = np.percentile(db, [2.5, 97.5])
                r['p_boot'] = max(2 * min((db <= 0).mean(), (db >= 0).mean()), 1.0 / len(db))
                if simple and metric == PRIMARY:
                    (ma, wa), (mb, wb) = list(ulist[0].items())
                    pa, pb = (ens[ma], ens[mb]) if wa > 0 else (ens[mb], ens[ma])
                    r['p_delong_ens'] = delong_p(y, pa, pb)
                    r['p_mcnemar_ens'] = mcnemar_p(y, pa, pb)
                else:
                    r['p_delong_ens'], r['p_mcnemar_ens'] = np.nan, np.nan
                r['seeds_needed_80pct'] = seeds_needed(d)
                rows.append(r)
    df = pd.DataFrame(rows)
    # تصحیح چندمقایسه‌ای: درون هر metric و هر نوع آزمون، روی همه‌ی ردیف‌ها
    for col in ['p_t_seeds', 'p_boot', 'p_delong_ens', 'p_mcnemar_ens']:
        df[col + '_holm'] = np.nan
        df[col + '_bh'] = np.nan
        for metric in df['metric'].unique():
            for pooled in (True, False):   # خانواده‌ها: ردیف‌های pooled (ALL) و ردیف‌های هر عمق جدا
                m = ((df['metric'] == metric) & ((df['depth'] == 'ALL') == pooled)).values
                if m.any():
                    df.loc[m, col + '_holm'] = holm(df.loc[m, col].values)
                    df.loc[m, col + '_bh'] = bh(df.loc[m, col].values)

    def verdict(r):
        if np.isnan(r['boot_ci_lo']):
            return ''
        excl = r['boot_ci_lo'] > 0 or r['boot_ci_hi'] < 0
        seeds_ok = np.isnan(r['p_t_seeds']) or r['p_t_seeds'] < ALPHA
        if excl and r['p_boot_holm'] < ALPHA and seeds_ok:
            return 'better' if r['mean_diff'] > 0 else 'worse'
        return 'no clear difference'
    df['verdict'] = df.apply(verdict, axis=1)
    return df


def friedman_table(V, depth_map, seeds, metric):
    scens = [s for s in SCEN_ORDER if all(s in sm for sm in depth_map.values())]
    if len(scens) < 3:
        return None, None, None
    blocks = []
    for depth, sm in depth_map.items():
        for i in range(len(seeds)):
            blocks.append([V[sm[s]][metric][i] for s in scens])
    M = np.array(blocks)
    if len(M) < 2:
        return None, None, None
    ranks = np.array([stats.rankdata(-row) for row in M])
    avg = ranks.mean(axis=0)
    chi, p = stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
    k, N = len(scens), len(M)
    try:
        q = stats.studentized_range.ppf(1 - ALPHA, k, 1e6) / np.sqrt(2)
        cd = q * np.sqrt(k * (k + 1) / (6 * N))
    except Exception:
        cd = np.nan
    tab = pd.DataFrame({'scenario': scens, 'avg_rank': avg, 'metric': metric, 'n_blocks': N,
                        'friedman_chi2': chi, 'friedman_p': p, 'nemenyi_CD': cd})
    return tab.sort_values('avg_rank').reset_index(drop=True), cd, p


# ============================ نمودارها =========================================
def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_forest_models(summary, per_seed, fdir):
    for metric in ['auc', 'bal_acc', 'mcc']:
        df = summary.sort_values(f'{metric}_mean')
        fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(df))))
        for i, (_, r) in enumerate(df.iterrows()):
            _, scen = parse_name(r['model'])
            c = SCEN_COLORS.get(scen, 'k')
            ax.plot([r[f'{metric}_boot_lo'], r[f'{metric}_boot_hi']], [i, i], color=c, lw=3, alpha=.6)
            ax.plot(r[f'{metric}_mean'], i, 'o', color=c, ms=6)
            vals = per_seed.loc[per_seed.model == r['model'], metric]
            ax.plot(vals, [i] * len(vals), 'k.', ms=4, alpha=.6)
        ax.axvline(0.5 if metric != 'mcc' else 0.0, color='gray', ls='--', lw=1)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df['model'], fontsize=7)
        ax.set_xlabel(f'{metric} (external) - mean, bootstrap 95% CI; dots=seeds')
        ax.set_title(f'External test: {metric} per model')
        savefig(fig, os.path.join(fdir, f'forest_models_{metric}.png'))


def plot_scenario_by_depth(per_seed, fdir):
    ps = per_seed.copy()
    ps['depth'], ps['scenario'] = zip(*ps['model'].map(parse_name))
    ps = ps.dropna(subset=['depth'])
    if ps.empty:
        return
    for metric in ['auc', 'bal_acc', 'mcc']:
        depths = sorted(ps['depth'].unique())
        scens = [s for s in SCEN_ORDER if s in set(ps['scenario'])]
        fig, ax = plt.subplots(figsize=(1.8 * len(depths) + 4, 4.5))
        w = 0.8 / len(scens)
        for j, s in enumerate(scens):
            for i, d in enumerate(depths):
                v = ps[(ps.depth == d) & (ps.scenario == s)][metric].values
                if len(v) == 0:
                    continue
                x = i + (j - (len(scens) - 1) / 2) * w
                ax.bar(x, v.mean(), w * .9, color=SCEN_COLORS[s], yerr=v.std(ddof=1) if len(v) > 1 else 0,
                       capsize=2, label=s if i == 0 else None, alpha=.85)
                ax.plot([x] * len(v), v, 'k.', ms=3)
        ax.set_xticks(range(len(depths)))
        ax.set_xticklabels([f'ResNet{int(d)}' for d in depths])
        ax.axhline(0.5 if metric != 'mcc' else 0.0, color='gray', ls='--', lw=1)
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} by scenario and depth (mean ± SD over seeds; dots=seeds)')
        ax.legend(fontsize=7, ncol=3)
        savefig(fig, os.path.join(fdir, f'scenario_by_depth_{metric}.png'))


def plot_roc_pr(y, PROB, seeds, depth_map, fdir):
    depths = sorted(depth_map)
    fig, axes = plt.subplots(2, len(depths), figsize=(4.2 * len(depths), 8), squeeze=False)
    grid = np.linspace(0, 1, 101)
    for ci, d in enumerate(depths):
        for s, m in depth_map[d].items():
            tprs, precs = [], []
            for sd in seeds:
                fpr, tpr, _ = roc_curve(y, PROB[m][sd])
                tprs.append(np.interp(grid, fpr, tpr))
                pr, rc, _ = precision_recall_curve(y, PROB[m][sd])
                precs.append(np.interp(grid, rc[::-1], pr[::-1]))
            for ax, arr in ((axes[0, ci], tprs), (axes[1, ci], precs)):
                mu, sd_ = np.mean(arr, 0), np.std(arr, 0)
                ax.plot(grid, mu, color=SCEN_COLORS.get(s, 'k'), label=s)
                ax.fill_between(grid, mu - sd_, mu + sd_, color=SCEN_COLORS.get(s, 'k'), alpha=.12)
        axes[0, ci].plot([0, 1], [0, 1], 'k--', lw=.8)
        axes[1, ci].axhline(y.mean(), color='k', ls='--', lw=.8)
        axes[0, ci].set_title(f'ResNet{d} ROC (mean±SD over seeds)')
        axes[1, ci].set_title(f'ResNet{d} PR')
        axes[0, ci].set_xlabel('FPR'); axes[0, ci].set_ylabel('TPR')
        axes[1, ci].set_xlabel('Recall'); axes[1, ci].set_ylabel('Precision')
        axes[0, ci].legend(fontsize=6)
    savefig(fig, os.path.join(fdir, 'roc_pr_by_depth.png'))


def plot_confusion_grid(y, PROB, seeds, depth_map, fdir, tdir):
    rows = []
    for m in PROB:
        cms = []
        for sd in seeds:
            tp, tn, fp, fn = counts(y, (PROB[m][sd] >= THR).astype(int))
            cms.append([tn, fp, fn, tp])
        a = np.mean(cms, 0)
        rows.append({'model': m, 'TN': a[0], 'FP': a[1], 'FN': a[2], 'TP': a[3]})
    pd.DataFrame(rows).to_csv(os.path.join(tdir, 'confusion_mean_counts.csv'), index=False)
    depths = sorted(depth_map)
    scens = [s for s in SCEN_ORDER if any(s in depth_map[d] for d in depths)]
    fig, axes = plt.subplots(len(depths), len(scens), figsize=(2.3 * len(scens), 2.3 * len(depths)), squeeze=False)
    cm_df = pd.DataFrame(rows).set_index('model')
    for i, d in enumerate(depths):
        for j, s in enumerate(scens):
            ax = axes[i, j]
            ax.axis('off')
            if s not in depth_map[d]:
                continue
            r = cm_df.loc[depth_map[d][s]]
            cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
            cmn = cm / cm.sum(1, keepdims=True)
            ax.axis('on')
            ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f'{cmn[a, b]:.2f}\n({cm[a, b]:.0f})', ha='center', va='center', fontsize=7,
                            color='white' if cmn[a, b] > .6 else 'black')
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(['H', 'P'], fontsize=7); ax.set_yticklabels(['H', 'P'], fontsize=7)
            ax.set_title(f'R{d} {s}', fontsize=8)
    fig.suptitle('Mean confusion matrix over seeds (row-normalised; counts in brackets)', fontsize=9)
    savefig(fig, os.path.join(fdir, 'confusion_grid.png'))


def plot_forest_diff(comp, fdir):
    for metric in ['auc', 'mcc']:
        c = comp[comp.metric == metric]
        labels = list(dict.fromkeys(c['comparison']))
        if not labels:
            continue
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(labels) + 2))
        depths = list(dict.fromkeys(c['depth']))
        cols = plt.cm.tab10(np.linspace(0, 1, 10))
        for i, lab in enumerate(labels):
            for k, d in enumerate(depths):
                r = c[(c.comparison == lab) & (c.depth == d)]
                if r.empty:
                    continue
                r = r.iloc[0]
                yy = i + (k - (len(depths) - 1) / 2) * 0.13
                col = 'k' if d == 'ALL' else cols[k % 10]
                ax.plot([r.boot_ci_lo, r.boot_ci_hi], [yy, yy], color=col, lw=2.2 if d == 'ALL' else 1.2)
                ax.plot(r.mean_diff, yy, 'o', color=col, ms=5 if d == 'ALL' else 3.5,
                        label=(f'ResNet{d}' if d != 'ALL' else 'pooled over depths') if i == 0 else None)
        ax.axvline(0, color='gray', ls='--')
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(f'Δ{metric} (A − B), bootstrap 95% CI')
        ax.set_title(f'Paired differences in {metric}')
        ax.legend(fontsize=7, loc='best')
        savefig(fig, os.path.join(fdir, f'forest_differences_{metric}.png'))


def plot_rank_cd(tab, fdir):
    if tab is None:
        return
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(tab['scenario'], tab['avg_rank'], color=[SCEN_COLORS.get(s, 'gray') for s in tab['scenario']])
    ax.invert_yaxis()
    cd = tab['nemenyi_CD'].iloc[0]
    if not np.isnan(cd):
        ax.plot([tab['avg_rank'].min(), tab['avg_rank'].min() + cd], [-0.6, -0.6], 'k-', lw=3)
        ax.text(tab['avg_rank'].min() + cd / 2, -0.85, f'CD={cd:.2f}', ha='center', fontsize=8)
    ax.set_xlabel('average rank (1 = best)')
    ax.set_title(f'Friedman p={tab["friedman_p"].iloc[0]:.3g}  ({tab["metric"].iloc[0]}, blocks=depth×seed)')
    savefig(fig, os.path.join(fdir, 'friedman_ranks.png'))


def plot_calibration(y, PROB, seeds, fdir):
    fig, ax = plt.subplots(figsize=(5, 5))
    edges = np.linspace(0, 1, 11)
    groups = {}
    for m in PROB:
        _, s = parse_name(m)
        groups.setdefault(s, []).extend([PROB[m][sd] for sd in seeds])
    for s, plist in groups.items():
        p = np.concatenate(plist)
        yy = np.tile(y, len(plist))
        idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).any()]
        ys = [yy[idx == b].mean() for b in range(10) if (idx == b).any()]
        ax.plot(xs, ys, 'o-', ms=3, label=s, color=SCEN_COLORS.get(s, None))
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel('predicted P(Patient)'); ax.set_ylabel('observed fraction Patient')
    ax.set_title('Calibration by scenario (external)')
    ax.legend(fontsize=7)
    savefig(fig, os.path.join(fdir, 'calibration.png'))


def plot_learning_curves_mean(root, models, fdir):
    out = os.path.join(fdir, 'learning_curves_mean')
    os.makedirs(out, exist_ok=True)
    for m in models:
        hs = []
        for f in glob.glob(os.path.join(root, 'seed_*', 'history', f'{m}.json')):
            with open(f) as fh:
                hs.append(json.load(fh))
        if not hs:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, (k1, k2, t) in zip(ax, [('train_loss', 'val_loss', 'Loss'), ('train_acc', 'val_acc', 'Accuracy')]):
            for k, c in ((k1, 'C0'), (k2, 'C1')):
                arr = np.array([h[k] for h in hs])
                mu, sd = arr.mean(0), arr.std(0)
                a.plot(mu, color=c, label=k.replace('_', ' '))
                a.fill_between(range(len(mu)), mu - sd, mu + sd, color=c, alpha=.2)
            a.set_title(f'{m} - {t} (mean±SD, {len(hs)} seeds)'); a.set_xlabel('Epoch'); a.legend()
        savefig(fig, os.path.join(out, f'{m}.png'))


def _load_img(path):
    from PIL import Image
    if PATH_REMAP:
        path = path.replace(PATH_REMAP[0], PATH_REMAP[1])
    try:
        return np.asarray(Image.open(path).convert('RGB'))
    except Exception:
        return None


def pick_samples(y, p, n_correct, n_wrong, rng):
    pred = (p >= THR).astype(int)
    conf = np.abs(p - 0.5)
    ok = np.where(pred == y)[0]
    fn = np.where((pred == 0) & (y == 1))[0]
    fp = np.where((pred == 1) & (y == 0))[0]
    key = (lambda a: a[np.argsort(-conf[a])]) if SAMPLE_MODE == 'confident' else (lambda a: rng.permutation(a))
    ok, fn, fp = key(ok), key(fn), key(fp)
    wrong = []
    for i in range(max(len(fn), len(fp))):
        if i < len(fn): wrong.append(fn[i])
        if i < len(fp): wrong.append(fp[i])
    return list(ok[:n_correct]), wrong[:n_wrong]


def plot_samples(name, y, p, paths, fdir):
    rng = np.random.default_rng(RNG_SEED)
    good, bad = pick_samples(y, p, N_CORRECT, N_WRONG, rng)
    idxs = [(i, True) for i in good] + [(i, False) for i in bad]
    if not idxs:
        return
    ncol = int(np.ceil(np.sqrt(len(idxs))))
    nrow = int(np.ceil(len(idxs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.4 * nrow), squeeze=False)
    names = {0: 'Healthy', 1: 'Patient'}
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (i, ok) in zip(axes.ravel(), idxs):
        img = _load_img(paths[i])
        if img is not None:
            ax.imshow(img)
        ax.set_title(f'True: {names[int(y[i])]} | Pred: {names[int(p[i] >= THR)]}\nP(Patient)={p[i]:.2f}',
                     fontsize=8, color='green' if ok else 'red')
        ax.axis('on'); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor('green' if ok else 'red'); sp.set_linewidth(3)
    acc = ((p >= THR).astype(int) == y).mean()
    fig.suptitle(f'{name} (seed-ensemble) - green=correct, red=wrong | external acc={acc:.3f}', fontsize=10)
    savefig(fig, os.path.join(fdir, f'{name}.png'))


def plot_hard_samples(y, PROB, seeds, paths, fdir):
    err = np.mean([[(PROB[m][s] >= THR).astype(int) != y for s in seeds] for m in PROB], axis=(0, 1))
    order = np.argsort(-err)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    names = {0: 'Healthy', 1: 'Patient'}
    for ax, i in zip(axes.ravel(), order[:9]):
        img = _load_img(paths[i])
        if img is not None:
            ax.imshow(img)
        ax.set_title(f'True: {names[int(y[i])]} | wrong in {100 * err[i]:.0f}% of runs', fontsize=8, color='red')
        ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, os.path.join(fdir, 'hardest_samples.png'))


# ============================ main =============================================
def main():
    global ROOT, N_BOOT, N_CORRECT, N_WRONG
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--boot', type=int, default=N_BOOT)
    ap.add_argument('--n-correct', type=int, default=N_CORRECT)
    ap.add_argument('--n-wrong', type=int, default=N_WRONG)
    ap.add_argument('--no-samples', action='store_true')
    args = ap.parse_args()
    ROOT, N_BOOT, N_CORRECT, N_WRONG = args.root, args.boot, args.n_correct, args.n_wrong

    adir = os.path.join(ROOT, 'analysis')
    fdir, tdir = os.path.join(adir, 'figures'), os.path.join(adir, 'tables')
    for d in (adir, fdir, tdir, os.path.join(fdir, 'samples')):
        os.makedirs(d, exist_ok=True)

    runs = load_runs(ROOT)
    ref = next(iter(runs.values()))
    y = ref['label'].values.astype(int)
    paths = ref['path'].values
    groups = ref['subject'].values if 'subject' in ref.columns and ref['subject'].notna().all() else None
    PROB = {}
    for (m, s), d in runs.items():
        assert len(d) == len(y) and (d['label'].values == y).all(), f'ناسازگاری برچسب/ترتیب در {m} seed={s}'
        PROB.setdefault(m, {})[s] = d['prob'].values
    models = sorted(PROB, key=sort_key)
    seeds = sorted(set.intersection(*[set(PROB[m]) for m in models]))
    all_seeds = sorted({s for m in models for s in PROB[m]})
    if len(seeds) < len(all_seeds):
        print(f'⚠️ همه‌ی مدل‌ها همه‌ی seedها را ندارند؛ تحلیل جفتی فقط روی seedهای مشترک {seeds}')
    if len(seeds) < 2:
        print('⚠️ با کمتر از ۲ seed آزمون‌های بین‌seed‌ای تعریف نمی‌شوند.')
    print(f'{len(models)} مدل | seedها: {seeds} | {len(y)} نمونه‌ی خارجی '
          f'(Patient={int(y.sum())}, Healthy={int((1 - y).sum())}) | بوت‌استرپ {"خوشه‌ای (subject)" if groups is not None else "سطح تصویر"}')

    depth_map = {}
    for m in models:
        d, s = parse_name(m)
        if d is not None:
            depth_map.setdefault(d, {})[s] = m

    # --- معیارهای هر (مدل، seed) ---
    rows = []
    for m in models:
        for s in PROB[m]:
            rows.append({'model': m, 'seed': s, **full_metrics(y, PROB[m][s])})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(tdir, 'per_seed_metrics.csv'), index=False)

    # --- بوت‌استرپ ---
    rng = np.random.default_rng(RNG_SEED)
    boots = make_boot_idx(len(y), N_BOOT, rng, groups)
    print(f'بوت‌استرپ ({N_BOOT} نمونه) ...')
    BOOT = {m: boot_model(y, [PROB[m][s] for s in seeds], boots) for m in models}
    V = {m: {k: per_seed[(per_seed.model == m) & per_seed.seed.isin(seeds)]
             .sort_values('seed')[k].values for k in CORE} for m in models}

    # --- خلاصه‌ی هر مدل ---
    prev = max(y.mean(), 1 - y.mean())
    srows = []
    for m in models:
        d, s = parse_name(m)
        sub = per_seed[per_seed.model == m]
        r = {'model': m, 'depth': d, 'scenario': s, 'n_seeds': len(sub)}
        for k in CORE + ['kappa', 'ap', 'brier', 'logloss', 'ece', 'pos_rate']:
            r[f'{k}_mean'] = sub[k].mean()
            r[f'{k}_sd'] = sub[k].std(ddof=1) if len(sub) > 1 else np.nan
            r[f'{k}_t_lo'], r[f'{k}_t_hi'] = t_ci(sub[k])
        for k in CORE:
            r[f'{k}_boot_lo'], r[f'{k}_boot_hi'] = np.percentile(BOOT[m][k], [2.5, 97.5])
        ens = np.mean([PROB[m][s_] for s_ in seeds], axis=0)
        for k, v in full_metrics(y, ens).items():
            r[f'ens_{k}'] = v
        r['degenerate'] = bool(r['pos_rate_mean'] > 0.95 or r['pos_rate_mean'] < 0.05)
        r['p_auc_gt_0.5_boot'] = float((BOOT[m]['auc'] <= 0.5).mean())
        k_ok = int(round(r['ens_acc'] * len(y)))
        r['p_ens_acc_vs_majority'] = float(stats.binomtest(k_ok, len(y), prev, alternative='greater').pvalue)
        ipath = [os.path.join(ROOT, f'seed_{s_}', 'predictions', f'{m}_internal.csv') for s_ in PROB[m]]
        ia = [((pd.read_csv(p_)['prob'] >= THR).astype(int) == pd.read_csv(p_)['label']).mean()
              for p_ in ipath if os.path.exists(p_)]
        r['internal_acc_mean'] = float(np.mean(ia)) if ia else np.nan
        r['gap_internal_minus_external_acc'] = r['internal_acc_mean'] - r['acc_mean'] if ia else np.nan
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(os.path.join(tdir, 'summary_by_model.csv'), index=False)

    # --- مقایسه‌ها ---
    comp = run_comparisons(y, PROB, V, BOOT, seeds, depth_map, CORE) if len(seeds) >= 2 else pd.DataFrame()
    comp.to_csv(os.path.join(tdir, 'comparisons.csv'), index=False)
    fr_tabs = []
    for metric in ['auc', 'mcc']:
        t, cd, p = friedman_table(V, depth_map, seeds, metric) if len(seeds) >= 2 else (None, None, None)
        if t is not None:
            fr_tabs.append(t)
            if metric == PRIMARY:
                plot_rank_cd(t, fdir)
    if fr_tabs:
        pd.concat(fr_tabs).to_csv(os.path.join(tdir, 'friedman_ranks.csv'), index=False)

    # --- نمودارها ---
    print('نمودارها ...')
    plot_forest_models(summary, per_seed, fdir)
    plot_scenario_by_depth(per_seed, fdir)
    plot_roc_pr(y, PROB, seeds, depth_map, fdir)
    plot_confusion_grid(y, PROB, seeds, depth_map, fdir, tdir)
    if len(comp):
        plot_forest_diff(comp, fdir)
    plot_calibration(y, PROB, seeds, fdir)
    plot_learning_curves_mean(ROOT, models, fdir)
    if not args.no_samples:
        for m in models:
            plot_samples(m, y, np.mean([PROB[m][s] for s in seeds], axis=0), paths,
                         os.path.join(fdir, 'samples'))
        plot_hard_samples(y, PROB, seeds, paths, fdir)

    # --- گزارش متنی ---
    pd.set_option('display.width', 220, 'display.max_columns', 50, 'display.float_format', lambda v: f'{v:.4f}')
    lines = [f'External test: n={len(y)} (Patient={int(y.sum())}, Healthy={int((1 - y).sum())}); '
             f'majority-class accuracy = {prev:.3f}; seeds={seeds}', '']
    tab = summary.sort_values('auc_mean', ascending=False)
    show = pd.DataFrame({
        'model': tab['model'],
        'AUC mean±sd': [f'{a:.3f}±{b:.3f}' for a, b in zip(tab.auc_mean, tab.auc_sd.fillna(0))],
        'AUC boot95': [f'[{a:.3f},{b:.3f}]' for a, b in zip(tab.auc_boot_lo, tab.auc_boot_hi)],
        'BalAcc': tab.bal_acc_mean, 'MCC': tab.mcc_mean, 'F1': tab.f1_mean,
        'Sens': tab.sens_mean, 'Spec': tab.spec_mean, 'PosRate': tab.pos_rate_mean,
        'degenerate': tab.degenerate, 'p(AUC>.5)': tab['p_auc_gt_0.5_boot'], 'IntAcc': tab.internal_acc_mean})
    lines += ['=== مدل‌ها (مرتب بر اساس AUC خارجی) ===', show.to_string(index=False), '']
    if len(comp):
        key = comp[(comp.depth == 'ALL') & comp.metric.isin(['auc', 'mcc'])]
        if key.empty:
            key = comp[comp.metric.isin(['auc', 'mcc'])]
        cols = ['comparison', 'depth', 'metric', 'mean_diff', 'boot_ci_lo', 'boot_ci_hi', 'p_t_seeds',
                'p_boot_holm', 'seeds_positive', 'seeds_needed_80pct', 'verdict']
        lines += ['=== مقایسه‌های کلیدی (pooled روی عمق‌ها؛ Δ = A − B) ===', key[cols].to_string(index=False), '']
    for t in fr_tabs:
        lines += [f'=== Friedman ({t.metric.iloc[0]}) ===', t.to_string(index=False), '']
    lines += ['راهنما: CI بوت‌استرپ = عدم‌قطعیت ناشی از تعداد نمونه‌ی تست؛ SD/CI-t بین seedها = ناپایداری آموزش.',
              'verdict فقط وقتی better/worse است که CI بوت‌استرپ صفر را نپوشاند، p_boot پس از Holm < 0.05 و t-test بین seedها (خام) < 0.05 باشد.']
    report = '\n'.join(lines)
    with open(os.path.join(adir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    print(report)
    print(f'\n✅ خروجی‌ها در {adir}')


if __name__ == '__main__':
    main()
