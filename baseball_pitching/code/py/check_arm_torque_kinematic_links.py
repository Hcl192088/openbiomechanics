# Supervisor check 2026-12-10: kinematic (exported-moment-free) pitching-arm axial reaction on thorax vs separation/wait.
# Reads arm_torque_handedness_outputs/per_pitch.csv and separation_threshold_free_timing_outputs/per_pitch.csv. Run from code/py.
import numpy as np, pandas as pd
k = pd.read_csv("arm_torque_handedness_outputs/per_pitch.csv", usecols=["session_pitch","session","w3_kin_pitch_tot_imp","w2_kin_pitch_tot_imp"])
t = pd.read_csv("separation_threshold_free_timing_outputs/per_pitch.csv", usecols=["session_pitch","sep_max","d1_wait_angle_10_ms","pitch_speed_mph","p_throws"])
d = k.merge(t, on="session_pitch")
def btw(df, x, y): m = df.groupby("session")[[x, y]].mean(); return np.corrcoef(m[x], m[y])[0, 1]
def win(df, x, y):
    c = df[[x, y]] - df.groupby("session")[[x, y]].transform("mean"); return np.corrcoef(c[x], c[y])[0, 1]
rng = np.random.default_rng(0); S = d.session.unique(); rows = []
for x in ["w3_kin_pitch_tot_imp", "w2_kin_pitch_tot_imp"]:
    for y in ["sep_max", "d1_wait_angle_10_ms", "pitch_speed_mph"]:
        bb, ww = [], []
        for _ in range(2000):
            s = rng.choice(S, len(S)); b = pd.concat([d[d.session == q].assign(session=f"{q}_{i}") for i, q in enumerate(s)])
            bb.append(btw(b, x, y)); ww.append(win(b, x, y))
        r = dict(x=x, y=y, r_btw=btw(d, x, y), lo_b=np.percentile(bb, 2.5), hi_b=np.percentile(bb, 97.5), r_win=win(d, x, y), lo_w=np.percentile(ww, 2.5), hi_w=np.percentile(ww, 97.5))
        rows.append(r); print(f"{x} vs {y}: btw {r['r_btw']:+.3f} [{r['lo_b']:+.3f},{r['hi_b']:+.3f}] win {r['r_win']:+.3f} [{r['lo_w']:+.3f},{r['hi_w']:+.3f}]")
# split-half for w3 vs sep_max
ss = np.array(sorted(S)); np.random.default_rng(44).shuffle(ss); h = [set(ss[:len(ss)//2]), set(ss[len(ss)//2:])]
for i, H in enumerate(h): sub = d[d.session.isin(H)]; print(f"half{i+1} w3 vs sep btw {btw(sub,'w3_kin_pitch_tot_imp','sep_max'):+.3f} win {win(sub,'w3_kin_pitch_tot_imp','sep_max'):+.3f}")
pd.DataFrame(rows).to_csv("arm_torque_handedness_outputs/kinematic_links.csv", index=False)
