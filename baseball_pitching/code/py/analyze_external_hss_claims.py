"""Test external claims about pelvis rotation / hip-shoulder separation (HSS) / counter-rotation.

Outputs: code/py/external_hss_claims_outputs/*.csv (one set per item + checks.csv).

GENERAL DEFINITIONS
- Foot plant = fp_poi_time only (fp_10_time / fp_100_time never used for analysis;
  fp_100_time is read ONLY in item 2 to replicate the legacy diminishing_returns_analysis.py
  method as a debug-only comparison, labelled "debug").
- Unit of analysis = athlete means (mean of pitches within `session`). Speed = pitch_speed_mph.
- Short = session_height_m < 1.8288 m; tall = the rest.
- BODY controls = session_mass_kg + session_height_m (from metadata.csv).
- r_between: Pearson r of athlete means; 95% CI percentile bootstrap over athletes
  (2000 resamples, np.random.default_rng(0)).
- partial r: residualise x and y on [1, controls] (athlete means), correlate. CI by same bootstrap.
- r_within: athlete-centred pitch values vs athlete-centred y.
- pitch-level r / r^2: all valid pitches pooled (descriptive only).
- Nonlinear check: OLS y ~ controls + (x-mean) + (x-mean)^2 on athlete means; quadratic coef + t-test p;
  if coef<0 vertex = mean - b/(2a); bootstrap vertex CI from resamples with coef<0 only; share of
  resamples with coef<0 reported.
- Band check: residual of speed ~ mass + height (athlete means; refit in each resample); band mean of
  residual; difference vs reference band with bootstrap CI (bands fixed by thresholds; quartile bands
  by athlete-level quartiles of x, reference = Q1).
- Hinge model (item 2): y ~ mass + height + x + max(x-k,0); slope below = b_x, slope above = b_x + b_hinge.
  Best hinge searched k = 25..50 deg (1-deg grid; min SSE; resamples need >=3 athletes strictly each side).

ITEM 3 definitions (per pitch, full signal, window [fp_poi_time, BR_time] inclusive, nearest 360 Hz samples)
- sep = torso_pelvis_angle_z; check value at fp_poi_time equals POI rotation_hip_shoulder_separation_fp.
- t_max = time of max sep in window (checked vs POI max_rotation_hip_shoulder_separation; if poor, also
  window [pkh_time, BR_time]; the matching window is used and recorded).
- avg_close = (sep(t_max) - sep(BR)) / (BR_time - t_max)  [deg/s]; peak_close = -min(torso_pelvis_velo_z) in window.
- Sanity: sep(t_max)-sep(BR) vs -trapz(torso_pelvis_velo_z) over [t_max, BR].
ITEM 4: sign of "closed" determined from median torso_angle_z at pkh vs BR; counter_rot = most closed torso
  rotation as POI torso_rotation_min (checked against min/max of torso_angle_z in [pkh_time, fp_poi_time]),
  transformed so larger = more closed. Lead GRFs / (mass*9.81). GRF-nonlinear check has no body controls
  (already body-weight normalised). Partial r controls pelvis_rotation_fp (and also + body).
ITEM 6: energy_flow pelvis_thorax_seg_pwr integrated (trapezoid) over [fp_poi_time, BR_time]; positive part
  = integral of max(p,0), negative part = integral of min(p,0) (so negative J); J and J/kg.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as sps

trapz = getattr(np, 'trapezoid', None) or np.trapz
ROOT = Path(r'D:\baseball\pitching\obp\baseball_pitching')
OUT = ROOT / 'code' / 'py' / 'external_hss_claims_outputs'
OUT.mkdir(exist_ok=True)
B = 2000
SHORT_H = 1.8288
BODY = ['session_mass_kg', 'session_height_m']
SPEED = 'pitch_speed_mph'
CHECKS = []


def chk(item, name, value, ok):
    CHECKS.append(dict(item=item, check=name, value=value, status='PASS' if ok else 'FAIL'))
    print(f'  [check {item}] {name}: {value} -> {"PASS" if ok else "FAIL"}')
    return ok


def need(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise SystemExit(f'STOP: missing columns in {name}: {miss}')


# ---------------- stats helpers ----------------
def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return (a * b).sum() / d if d > 0 else np.nan


def resid(y, Z):
    X = np.column_stack([np.ones(len(y))] + ([Z] if Z is not None and Z.shape[1] > 0 else []))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ beta


def pcorr(x, y, Z):
    return corr(resid(x, Z), resid(y, Z))


def boot(fn, n):
    rng = np.random.default_rng(0)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], dtype=float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 20 else (np.nan, np.nan)


def ols(X, y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    dfree = len(y) - X.shape[1]
    s2 = (r @ r) / dfree if dfree > 0 else np.nan
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), dfree, r @ r


def athlete(d, cols):
    cols = list(dict.fromkeys(cols))
    a = d.groupby('session')[cols].mean()
    a['short'] = a['session_height_m'] < SHORT_H
    return a


def rci(a, x, y):
    xv, yv = a[x].values, a[y].values
    r = corr(xv, yv)
    lo, hi = boot(lambda i: corr(xv[i], yv[i]), len(a))
    return r, lo, hi


def common(df, x, y=SPEED, ctrl=BODY, extra=None, label=None):
    ctrl = list(ctrl or [])
    extra = extra or {}
    cols = [x, y] + ctrl + [c for v in extra.values() for c in v]
    d = df.dropna(subset=list(dict.fromkeys(cols))).copy()
    a = athlete(d, cols + BODY)
    res = dict(metric=label or x, y=y, n_ath=len(a), n_pitch=len(d))
    res['r_between'], res['r_lo'], res['r_hi'] = rci(a, x, y)
    xv, yv = a[x].values, a[y].values
    if ctrl:
        Z = a[ctrl].values
        res['partial_ctrl'] = '+'.join(ctrl)
        res['partial_r'] = pcorr(xv, yv, Z)
        res['partial_lo'], res['partial_hi'] = boot(lambda i: pcorr(xv[i], yv[i], Z[i]), len(a))
    for nm, cl in extra.items():
        Z = a[cl].values
        res[f'partial_{nm}'] = pcorr(xv, yv, Z)
        res[f'partial_{nm}_lo'], res[f'partial_{nm}_hi'] = boot(lambda i: pcorr(xv[i], yv[i], Z[i]), len(a))
    xc = d[x] - d.groupby('session')[x].transform('mean')
    yc = d[y] - d.groupby('session')[y].transform('mean')
    res['r_within'] = corr(xc.values, yc.values)
    for nm, m in (('short', a['short']), ('tall', ~a['short'])):
        s = a[m]
        res[f'n_{nm}'] = len(s)
        if len(s) >= 5:
            res[f'r_{nm}'], res[f'r_{nm}_lo'], res[f'r_{nm}_hi'] = rci(s, x, y)
    res['pitch_r'] = corr(d[x].values, d[y].values)
    res['pitch_r2'] = res['pitch_r'] ** 2
    return res


def quad(a, x, y=SPEED, ctrl=BODY, label=None):
    ctrl = list(ctrl or [])
    xv, yv = a[x].values, a[y].values
    m = xv.mean()
    Zc = a[ctrl].values if ctrl else np.zeros((len(a), 0))

    def design(i):
        xc = xv[i] - m
        return np.column_stack([np.ones(len(i)), Zc[i], xc, xc ** 2])
    beta, se, dfree, _ = ols(design(np.arange(len(a))), yv)
    k = 1 + len(ctrl)
    bl, qa = beta[k], beta[k + 1]
    p = 2 * sps.t.sf(abs(qa / se[k + 1]), dfree)
    res = dict(metric=label or x, y=y, n_ath=len(a), x_mean=m, quad_coef=qa, quad_p=p, lin_coef_at_mean=bl)
    res['vertex'] = m - bl / (2 * qa) if qa < 0 else np.nan
    rng = np.random.default_rng(0)
    vs, neg = [], 0
    for _ in range(B):
        i = rng.integers(0, len(a), len(a))
        bb = np.linalg.lstsq(design(i), yv[i], rcond=None)[0]
        if bb[k + 1] < 0:
            neg += 1
            vs.append(m - bb[k] / (2 * bb[k + 1]))
    res['share_coef_neg'] = neg / B
    if len(vs) > 20:
        res['vertex_lo'], res['vertex_hi'] = np.percentile(vs, [2.5, 97.5])
    return res


def bands(a, x, edges, labels, ref, label):
    xv = a[x].values
    Z = a[BODY].values
    yv = a[SPEED].values

    def stat(i):
        r = resid(yv[i], Z[i])
        out = []
        for lo, hi in edges:
            mk = (xv[i] >= lo) & (xv[i] < hi)
            out.append(r[mk].mean() if mk.sum() > 0 else np.nan)
        return np.array(out)
    base = stat(np.arange(len(a)))
    rng = np.random.default_rng(0)
    bs = np.array([stat(rng.integers(0, len(a), len(a))) for _ in range(B)])
    ri = labels.index(ref)
    rows = []
    for j, lb in enumerate(labels):
        mk = (xv >= edges[j][0]) & (xv < edges[j][1])
        row = dict(metric=label, band=lb, n_ath=int(mk.sum()), mean_resid_mph=base[j])
        if j != ri:
            dd = bs[:, j] - bs[:, ri]
            dd = dd[np.isfinite(dd)]
            row['diff_vs_ref'] = base[j] - base[ri]
            row['ref'] = ref
            if len(dd) > 20:
                row['diff_lo'], row['diff_hi'] = np.percentile(dd, [2.5, 97.5])
        rows.append(row)
    return rows


def hinge_fit(a, x, k, idx):
    xv = a[x].values[idx]
    X = np.column_stack([np.ones(len(idx)), a[BODY].values[idx], xv, np.maximum(xv - k, 0)])
    return X, a[SPEED].values[idx], xv


def hinge(a, x, label, kfix=37.0):
    rows = []
    all_i = np.arange(len(a))
    X, y, xv = hinge_fit(a, x, kfix, all_i)
    beta, se, dfree, _ = ols(X, y)
    below, above = beta[3], beta[3] + beta[4]
    p_h = 2 * sps.t.sf(abs(beta[4] / se[4]), dfree) if np.isfinite(se[4]) else np.nan

    def sl(i):
        X, y, xv = hinge_fit(a, x, kfix, i)
        if (xv > kfix).sum() < 3 or (xv <= kfix).sum() < 3:
            return np.array([np.nan, np.nan])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return np.array([b[3], b[3] + b[4]])
    rng = np.random.default_rng(0)
    bs = np.array([sl(rng.integers(0, len(a), len(a))) for _ in range(B)])

    def pc(c):
        c = c[np.isfinite(c)]
        return np.percentile(c, [2.5, 97.5]) if len(c) > 20 else (np.nan, np.nan)
    rows.append(dict(metric=label, model='hinge_fixed', k=kfix, n_ath=len(a), n_above=int((xv > kfix).sum()),
                     slope_below=below, below_lo=pc(bs[:, 0])[0], below_hi=pc(bs[:, 0])[1],
                     slope_above=above, above_lo=pc(bs[:, 1])[0], above_hi=pc(bs[:, 1])[1],
                     hinge_term_p=p_h, n_valid_boot=int(np.isfinite(bs[:, 0]).sum())))
    grid = np.arange(25, 51)

    def best(i):
        xs = a[x].values[i]
        bestk, bsse = np.nan, np.inf
        for k in grid:
            if (xs > k).sum() < 3 or (xs <= k).sum() < 3:
                continue
            X, y, _ = hinge_fit(a, x, k, i)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            r = y - X @ b
            if r @ r < bsse:
                bsse, bestk = r @ r, k
        return bestk, bsse
    k0, sse0 = best(all_i)
    if not np.isfinite(k0):
        return rows
    X, y, _ = hinge_fit(a, x, k0, all_i)
    beta0 = ols(X, y)[0]
    X1 = np.column_stack([np.ones(len(a)), a[BODY].values, a[x].values])
    sse_lin = ols(X1, y)[3]
    rng = np.random.default_rng(0)
    ks = np.array([best(rng.integers(0, len(a), len(a)))[0] for _ in range(B)], dtype=float)
    ks = ks[np.isfinite(ks)]
    rows.append(dict(metric=label, model='hinge_best', k=k0, n_ath=len(a), slope_below=beta0[3],
                     slope_above=beta0[3] + beta0[4], k_lo=np.percentile(ks, 2.5), k_hi=np.percentile(ks, 97.5),
                     sse_reduction_vs_linear_pct=100 * (sse_lin - sse0) / sse_lin))
    return rows


def fmt(r):
    g = lambda s: r.get(s, np.nan)
    return (f"{r['metric']}: n={r['n_ath']} r={g('r_between'):.3f} [{g('r_lo'):.3f},{g('r_hi'):.3f}] "
            f"partial={g('partial_r'):.3f} within={g('r_within'):.3f} short={g('r_short'):.3f} "
            f"tall={g('r_tall'):.3f} pitch_r2={g('pitch_r2'):.3f}")


def fq(q):
    return (f"  quad {q['metric']}: coef={q['quad_coef']:.4f} p={q['quad_p']:.3f} vertex={q['vertex']:.1f} "
            f"[{q.get('vertex_lo', np.nan):.1f},{q.get('vertex_hi', np.nan):.1f}] share_neg={q['share_coef_neg']:.2f}")


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig')


# ---------------- load ----------------
poi_cols = ['session_pitch', 'session', 'p_throws', SPEED, 'max_torso_rotational_velo',
            'max_rotation_hip_shoulder_separation', 'rotation_hip_shoulder_separation_fp', 'torso_rotation_fp',
            'pelvis_rotation_fp', 'torso_rotation_min', 'glove_shoulder_abduction_fp',
            'glove_shoulder_abduction_mer', 'pelvis_lumbar_transfer_fp_br', 'lead_grf_x_max', 'lead_grf_z_max',
            'lead_grf_mag_max', 'fp_poi_time']
poi = pd.read_csv(ROOT / 'data/poi/poi_metrics.csv', usecols=lambda c: c in poi_cols)
need(poi, poi_cols, 'poi_metrics')
meta = pd.read_csv(ROOT / 'data/metadata.csv', usecols=['session_pitch', 'session_mass_kg', 'session_height_m',
                                                        'pitch_speed_mph'])
df = poi.merge(meta.rename(columns={SPEED: 'speed_meta'}), on='session_pitch', how='left')
chk(0, 'n pitches in POI', len(df), len(df) == 411)
dsp = float(np.nanmax(np.abs(df[SPEED] - df['speed_meta'])))
chk(0, 'POI speed == metadata speed (max abs diff)', dsp, dsp < 1e-6)
chk(0, 'mass/height null count', int(df[BODY].isna().sum().sum()), df[BODY].isna().sum().sum() == 0)
ath_all = athlete(df, [SPEED] + BODY)
chk(0, 'n athletes / n short', f"{len(ath_all)} / {int(ath_all['short'].sum())}",
    len(ath_all) == 100 and ath_all['short'].sum() == 29)

# ================= ITEM 1 =================
print('ITEM 1: pelvis_rotation_fp')
X1 = 'pelvis_rotation_fp'
rows = [common(df, X1)]
print(' ', fmt(rows[0]))
save(rows, 'item1_common.csv')
d1 = df.dropna(subset=[X1, SPEED] + BODY)
a1 = athlete(d1, [X1, SPEED] + BODY)
q = quad(a1, X1)
print(fq(q))
save([q], 'item1_nonlinear.csv')
b = bands(a1, X1, [(-np.inf, 30), (30, 40), (40, np.inf)], ['<30', '30-40', '>40'], '30-40', 'pelvis_rotation_fp')
qs = np.percentile(a1[X1], [25, 50, 75])
ql = [f'Q1(<{qs[0]:.1f})', f'Q2(<{qs[1]:.1f})', f'Q3(<{qs[2]:.1f})', f'Q4(>={qs[2]:.1f})']
b += bands(a1, X1, [(-np.inf, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], np.inf)], ql, ql[0],
           'pelvis_rotation_fp_quartiles')
save(b, 'item1_bands.csv')
for r in b:
    print(f"  band {r['band']}: n={r['n_ath']} resid={r['mean_resid_mph']:.2f} diff={r.get('diff_vs_ref', np.nan):.2f} "
          f"[{r.get('diff_lo', np.nan):.2f},{r.get('diff_hi', np.nan):.2f}]")

# ================= ITEM 2 =================
print('ITEM 2: HSS')
ang_cols = ['session_pitch', 'time', 'torso_pelvis_angle_z', 'torso_angle_z', 'pkh_time', 'fp_poi_time', 'fp_100_time',
            'MER_time', 'BR_time']
ang = pd.read_csv(ROOT / 'data/full_sig/joint_angles.csv', usecols=ang_cols)
need(ang, ang_cols, 'joint_angles')
ang = ang.sort_values(['session_pitch', 'time']).reset_index(drop=True)
grp = {k: g for k, g in ang.groupby('session_pitch', sort=False)}
chk(2, 'n pitches in joint_angles', len(grp), len(grp) == 411)

c2, q2, h2 = [], [], []
for xcol in ['max_rotation_hip_shoulder_separation', 'rotation_hip_shoulder_separation_fp']:
    for sub in ('all', 'short'):
        dd = df.dropna(subset=[xcol, SPEED] + BODY)
        if sub == 'short':
            dd = dd[dd['session_height_m'] < SHORT_H]
        a = athlete(dd, [xcol, SPEED] + BODY)
        r = common(dd, xcol, label=xcol + (' [short only]' if sub == 'short' else ''))
        r['subset'] = sub
        c2.append(r)
        print(' ', fmt(r))
        qq = quad(a, xcol, label=xcol)
        qq['subset'] = sub
        q2.append(qq)
        print(fq(qq) + f' ({sub})')
        for hr in hinge(a, xcol, xcol):
            hr['subset'] = sub
            h2.append(hr)
            if hr['model'] == 'hinge_fixed':
                print(f"  hinge37 ({sub}) below={hr['slope_below']:.3f}[{hr['below_lo']:.3f},{hr['below_hi']:.3f}] "
                      f"above={hr['slope_above']:.3f}[{hr['above_lo']:.3f},{hr['above_hi']:.3f}] n_above={hr['n_above']}")
            else:
                print(f"  hinge best ({sub}) k={hr['k']:.0f} [{hr['k_lo']:.0f},{hr['k_hi']:.0f}] "
                      f"SSE red={hr['sse_reduction_vs_linear_pct']:.1f}%")
save(c2, 'item2_common.csv'); save(q2, 'item2_nonlinear.csv'); save(h2, 'item2_hinge.csv')


def near(t, v):
    return int(np.argmin(np.abs(t - v)))


# legacy-style pitch-level quadratic (np.polyfit deg 2, vertex -b/2a) for comparison with old script
leg_rows = []
for pid, g in grp.items():
    sep = g['torso_pelvis_angle_z'].values
    t = g['time'].values
    row = dict(session_pitch=pid, legacy_max_abs_sep=np.max(np.abs(sep)),
               sep_fp_poi=abs(sep[near(t, g['fp_poi_time'].iloc[0])]))
    fp100 = g['fp_100_time'].iloc[0]
    if pd.notna(fp100):
        row['sep_fp100_debug'] = abs(sep[near(t, fp100)])
    leg_rows.append(row)
leg = pd.DataFrame(leg_rows).merge(df[['session_pitch', SPEED]], on='session_pitch')
lr = []
for col in ['legacy_max_abs_sep', 'sep_fp_poi', 'sep_fp100_debug']:
    z = leg.dropna(subset=[col, SPEED])
    a_, b_, c_ = np.polyfit(z[col], z[SPEED], 2)
    lr.append(dict(variable=col, n_pitch=len(z), quad_coef=a_, vertex=(-b_ / (2 * a_) if a_ < 0 else np.nan),
                   note='pitch-level np.polyfit deg2 (legacy method); sep_fp100_debug uses fp_100_time = debug only'))
save(lr, 'item2_legacy_style_pitchlevel_quadratic.csv')
print('  legacy-style pitch-level quad vertex:', [(r['variable'], round(r['vertex'], 1) if np.isfinite(r['vertex']) else None) for r in lr])

# ================= ITEM 3 =================
print('ITEM 3: closing speed')
vel = pd.read_csv(ROOT / 'data/full_sig/joint_velos.csv',
                  usecols=['session_pitch', 'time', 'torso_pelvis_velo_z', 'fp_poi_time', 'BR_time'])
vel = vel.sort_values(['session_pitch', 'time'])
vgrp = {k: g for k, g in vel.groupby('session_pitch', sort=False)}


def item3(window):
    out = []
    for pid, g in grp.items():
        t = g['time'].values
        sep = g['torso_pelvis_angle_z'].values
        fp, br, pk = g['fp_poi_time'].iloc[0], g['BR_time'].iloc[0], g['pkh_time'].iloc[0]
        s0 = near(t, fp) if window == 'fp' else near(t, pk)
        e = near(t, br)
        seg = np.arange(s0, e + 1)
        j = seg[np.argmax(sep[seg])]
        gv = vgrp[pid]
        tv, vz = gv['time'].values, gv['torso_pelvis_velo_z'].values
        fpv, ev, jv = near(tv, fp), near(tv, br), near(tv, t[j])
        dt = t[e] - t[j]
        integ = trapz(vz[jv:ev + 1], tv[jv:ev + 1]) if ev > jv else np.nan
        out.append(dict(session_pitch=pid, sep_max=sep[j], t_max=t[j], sep_br=sep[e], dt=dt,
                        avg_close=(sep[j] - sep[e]) / dt if dt > 0 else np.nan,
                        peak_close=-np.min(vz[fpv:ev + 1]),
                        sep_fp=sep[near(t, fp)], fp_dt=abs(t[near(t, fp)] - fp),
                        integ_diff=(sep[j] - sep[e]) + integ, fp_t=fp, br_t=br))
    return pd.DataFrame(out)


POIC = ['session_pitch', 'rotation_hip_shoulder_separation_fp', 'max_rotation_hip_shoulder_separation']
i3 = item3('fp')
m3 = i3.merge(df[POIC], on='session_pitch')
dfp = float(np.nanmax(np.abs(m3['sep_fp'] - m3['rotation_hip_shoulder_separation_fp'])))
chk(3, 'sep at fp_poi_time vs POI sep_fp max abs diff (deg)', dfp, dfp < 0.5)
chk(3, 'max fp_poi_time distance to nearest sample (s)', float(m3['fp_dt'].max()), m3['fp_dt'].max() < 1 / 360)
rr = corr(m3['sep_max'].values, m3['max_rotation_hip_shoulder_separation'].values)
md = float(np.median(m3['sep_max'] - m3['max_rotation_hip_shoulder_separation']))
ok_fp = rr > 0.95 and abs(md) < 1.0
chk(3, 'window [fp,BR] max sep vs POI max: r / median diff', f'{rr:.3f} / {md:.2f}', ok_fp)
win = 'fp'
if not ok_fp:
    i3b = item3('pkh')
    m3b = i3b.merge(df[POIC], on='session_pitch')
    rb = corr(m3b['sep_max'].values, m3b['max_rotation_hip_shoulder_separation'].values)
    mdb = float(np.median(m3b['sep_max'] - m3b['max_rotation_hip_shoulder_separation']))
    chk(3, 'window [pkh,BR] max sep vs POI max: r / median diff', f'{rb:.3f} / {mdb:.2f}', rb > 0.95 and abs(mdb) < 1.0)
    if rb > rr:
        i3, win = i3b, 'pkh'
print(f'  window used: {win}; median BR-t_max = {i3["dt"].median():.3f} s; median fp->BR = {(i3["br_t"]-i3["fp_t"]).median():.3f} s')
ratio = float((-(i3['integ_diff'] - (i3['sep_max'] - i3['sep_br'])) / (i3['sep_max'] - i3['sep_br'])).median())
chk(3, 'units sanity: median -trapz(torso_pelvis_velo_z over [t_max,BR]) / (sep(t_max)-sep(BR)) (not exactly 1: velo is not the Euler-angle derivative)', f'{ratio:.2f}', 0.5 < ratio < 2.0)
chk(3, 'pitches with dt<=0', int((i3['dt'] <= 0).sum()), (i3['dt'] <= 0).sum() == 0)
i3.to_csv(OUT / 'item3_per_pitch.csv', index=False)
d3 = df.merge(i3[['session_pitch', 'avg_close', 'peak_close']], on='session_pitch')
EX3 = {'body_maxsep': BODY + ['max_rotation_hip_shoulder_separation'],
       'body_torsoVelo': BODY + ['max_torso_rotational_velo']}
r3 = []
for xc in ['avg_close', 'peak_close', 'max_torso_rotational_velo']:
    r = common(d3, xc, extra=EX3 if xc == 'avg_close' else None)
    r3.append(r)
    print(' ', fmt(r))
    if xc == 'avg_close':
        print(f"    partial|body+maxSep={r['partial_body_maxsep']:.3f} [{r['partial_body_maxsep_lo']:.3f},{r['partial_body_maxsep_hi']:.3f}] "
              f"partial|body+torsoVelo={r['partial_body_torsoVelo']:.3f} [{r['partial_body_torsoVelo_lo']:.3f},{r['partial_body_torsoVelo_hi']:.3f}]")
dsh = d3[d3['session_height_m'] < SHORT_H]
rs = common(dsh, 'avg_close', extra=EX3, label='avg_close [short only]')
r3.append(rs)
print(f"  short only avg_close: n={rs['n_ath']} r={rs['r_between']:.3f} [{rs['r_lo']:.3f},{rs['r_hi']:.3f}] "
      f"partial|body+maxSep={rs['partial_body_maxsep']:.3f} partial|body+torsoVelo={rs['partial_body_torsoVelo']:.3f}")
save(r3, 'item3_common.csv')

# ================= ITEM 4 =================
print('ITEM 4: counter-rotation and lead GRF')
rows4 = []
for pid, g in grp.items():
    t = g['time'].values
    z = g['torso_angle_z'].values
    ip, ifp, ib = near(t, g['pkh_time'].iloc[0]), near(t, g['fp_poi_time'].iloc[0]), near(t, g['BR_time'].iloc[0])
    seg = z[ip:ifp + 1]
    rows4.append(dict(session_pitch=pid, z_pkh=z[ip], z_br=z[ib], win_min=seg.min(), win_max=seg.max()))
t4 = pd.DataFrame(rows4).merge(df[['session_pitch', 'torso_rotation_min']], on='session_pitch')
mp, mb = t4['z_pkh'].median(), t4['z_br'].median()
print(f'  median torso_angle_z at pkh={mp:.1f}, at BR={mb:.1f}')
dmin = float((t4['win_min'] - t4['torso_rotation_min']).abs().median())
dmax = float((t4['win_max'] - t4['torso_rotation_min']).abs().median())
print(f'  POI torso_rotation_min vs window min: median|diff|={dmin:.2f}; vs window max: {dmax:.2f}')
closed_neg = mb > mp
chk(4, 'closed = negative torso_angle_z (BR median > pkh median)', f'pkh {mp:.1f} / BR {mb:.1f}', closed_neg)
match_min = dmin < dmax
ok4 = (match_min == closed_neg) and min(dmin, dmax) < 1.0
chk(4, 'POI torso_rotation_min matches the closed extreme of torso_angle_z in [pkh,fp]', f'min {dmin:.2f} vs max {dmax:.2f}', ok4)
if not ok4:
    print('STOP item 4: POI torso_rotation_min does not match the closed extremum of torso_angle_z')
else:
    sgn = -1.0 if closed_neg else 1.0
    print(f'  counter_rot = {"-" if closed_neg else "+"}torso_rotation_min (larger = more closed)')
    d4 = df.copy()
    d4['counter_rot'] = sgn * d4['torso_rotation_min']
    bw = d4['session_mass_kg'] * 9.81
    for g_ in ['lead_grf_mag_max', 'lead_grf_z_max', 'lead_grf_x_max']:
        d4[g_ + '_bw'] = d4[g_] / bw
    n_grf = int(d4['lead_grf_mag_max'].notna().sum())
    chk(4, 'pitches with lead GRF (of 411)', n_grf, n_grf > 300)
    c4, q4 = [], []
    for xcol in ['counter_rot', 'torso_rotation_fp']:
        for g_ in ['lead_grf_mag_max_bw', 'lead_grf_z_max_bw', 'lead_grf_x_max_bw']:
            r = common(d4, xcol, y=g_, ctrl=[], extra={'pelvRotFP': ['pelvis_rotation_fp'],
                                                        'pelvRotFP_body': ['pelvis_rotation_fp'] + BODY},
                       label=f'{xcol} -> {g_}')
            c4.append(r)
            dd = d4.dropna(subset=[xcol, g_])
            qq = quad(athlete(dd, [xcol, g_] + BODY), xcol, y=g_, ctrl=[], label=f'{xcol} -> {g_}')
            q4.append(qq)
            print(f"  {r['metric']}: n={r['n_ath']}/{r['n_pitch']}p r={r['r_between']:.3f}[{r['r_lo']:.3f},{r['r_hi']:.3f}] "
                  f"pelvRot-partial={r['partial_pelvRotFP']:.3f}[{r['partial_pelvRotFP_lo']:.3f},{r['partial_pelvRotFP_hi']:.3f}] "
                  f"quad p={qq['quad_p']:.3f} coef={qq['quad_coef']:.5f}")
        r = common(d4, xcol, label=f'{xcol} -> speed')
        c4.append(r)
        print(' ', fmt(r))
        qq = quad(athlete(d4.dropna(subset=[xcol, SPEED]), [xcol, SPEED] + BODY), xcol, label=f'{xcol} -> speed')
        q4.append(qq)
        print(fq(qq))
    save(c4, 'item4_common.csv'); save(q4, 'item4_nonlinear.csv')
    d4[['session_pitch', 'session', 'counter_rot', 'torso_rotation_fp'] + [c for c in d4 if c.endswith('_bw')]].to_csv(
        OUT / 'item4_per_pitch.csv', index=False)

# ================= ITEM 5 =================
print('ITEM 5: flying open')
d5 = df.copy()
d5['glove_abd_fp_to_mer'] = d5['glove_shoulder_abduction_mer'] - d5['glove_shoulder_abduction_fp']
r5 = [common(d5, c) for c in ['glove_abd_fp_to_mer', 'glove_shoulder_abduction_fp', 'glove_shoulder_abduction_mer']]
for r in r5:
    print(' ', fmt(r))
save(r5, 'item5_common.csv')

# ================= ITEM 6 =================
print('ITEM 6: energy stuck in lumbar')
ef = pd.read_csv(ROOT / 'data/full_sig/energy_flow.csv',
                 usecols=['session_pitch', 'time', 'pelvis_thorax_seg_pwr', 'fp_poi_time', 'BR_time'])
ef = ef.sort_values(['session_pitch', 'time'])
rows6 = []
for pid, g in ef.groupby('session_pitch', sort=False):
    t = g['time'].values
    p = g['pelvis_thorax_seg_pwr'].values
    s, e = near(t, g['fp_poi_time'].iloc[0]), near(t, g['BR_time'].iloc[0])
    tt, pp = t[s:e + 1], p[s:e + 1]
    rows6.append(dict(session_pitch=pid, pos_J=trapz(np.maximum(pp, 0), tt), neg_J=trapz(np.minimum(pp, 0), tt),
                      net_J=trapz(pp, tt), nsamp=len(tt)))
e6 = pd.DataFrame(rows6).merge(df[['session_pitch', 'session', 'session_mass_kg', 'session_height_m', SPEED,
                                   'pelvis_rotation_fp', 'pelvis_lumbar_transfer_fp_br']], on='session_pitch')
chk(6, 'pitches in energy_flow', len(e6), len(e6) == 411)
for c in ['pos', 'neg', 'net']:
    e6[f'{c}_Jkg'] = e6[f'{c}_J'] / e6['session_mass_kg']
zz = e6.dropna(subset=['pelvis_lumbar_transfer_fp_br'])
rn = corr(zz['net_J'].values, zz['pelvis_lumbar_transfer_fp_br'].values)
mdiff = float((zz['net_J'] + zz['pelvis_lumbar_transfer_fp_br']).abs().median())
chk(6, 'net_J vs POI pelvis_lumbar_transfer_fp_br: r (expected strongly NEGATIVE: opposite sign convention) / median |net_J+POI| J / n_nan_POI',
    f"{rn:.3f} / {mdiff:.1f} / {int(e6['pelvis_lumbar_transfer_fp_br'].isna().sum())}", rn < -0.9)
print(f'  median net_J={e6["net_J"].median():.2f}, POI transfer={e6["pelvis_lumbar_transfer_fp_br"].median():.2f}; '
      f'median pos_J={e6["pos_J"].median():.2f}, neg_J={e6["neg_J"].median():.2f}')
e6.to_csv(OUT / 'item6_per_pitch.csv', index=False)
c6, q6, rel6 = [], [], []
for y in ['pos_J', 'neg_J', 'pos_Jkg', 'neg_Jkg', 'pelvis_lumbar_transfer_fp_br']:
    r2 = common(e6, y, extra={'pelvRotFP': ['pelvis_rotation_fp'], 'pelvRotFP_body': ['pelvis_rotation_fp'] + BODY},
                label=f'{y} -> speed')
    c6.append(r2)
    print(' ', fmt(r2), f"| partial|pelvRotFP={r2['partial_pelvRotFP']:.3f}[{r2['partial_pelvRotFP_lo']:.3f},{r2['partial_pelvRotFP_hi']:.3f}]"
          f" partial|pelvRotFP+body={r2['partial_pelvRotFP_body']:.3f}")
    rl = common(e6, 'pelvis_rotation_fp', y=y, ctrl=[], label=f'pelvis_rotation_fp -> {y}')
    qq = quad(athlete(e6.dropna(subset=[y, 'pelvis_rotation_fp']), [y, 'pelvis_rotation_fp'] + BODY),
              'pelvis_rotation_fp', y=y, ctrl=[], label=f'pelvis_rotation_fp -> {y}')
    rel6.append(rl); q6.append(qq)
    print(f"    vs pelvis_rotation_fp: r={rl['r_between']:.3f}[{rl['r_lo']:.3f},{rl['r_hi']:.3f}] quad p={qq['quad_p']:.3f} "
          f"coef={qq['quad_coef']:.5f}")
save(c6, 'item6_speed_common.csv'); save(rel6, 'item6_vs_pelvis_rotation_fp.csv'); save(q6, 'item6_nonlinear.csv')

pd.DataFrame(CHECKS).to_csv(OUT / 'checks.csv', index=False, encoding='utf-8-sig')
print('done; failed checks:', [c['check'] for c in CHECKS if c['status'] == 'FAIL'])
