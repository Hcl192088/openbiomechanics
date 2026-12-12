
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from scipy import stats

plt.style.use('ggplot')
plt.rcParams['font.size'] = 11


def analyze_lead_grf_vs_trunk_tilt_br():
    """Analyze relationship between lead leg GRF components and trunk forward tilt at ball release."""
    data_path = os.path.join('baseball_pitching', 'data', 'poi', 'poi_metrics.csv')
    df = pd.read_csv(data_path)

    target = 'torso_anterior_tilt_br'

    grf_features = {
        'lead_grf_x_max': 'Lead GRF Braking (N)',
        'lead_grf_y_max': 'Lead GRF Lateral (N)',
        'lead_grf_z_max': 'Lead GRF Vertical (N)',
        'lead_grf_mag_max': 'Lead GRF Resultant (N)',
        'lead_grf_angle_at_max': 'Lead GRF Angle at Peak (deg)',
    }

    # ── Overall statistics ──
    print("=" * 70)
    print("Lead Leg GRF vs Trunk Forward Tilt at Ball Release")
    print("=" * 70)

    valid = df.dropna(subset=[target])
    print(f"\nTotal valid pitches: {len(valid)}")
    print(f"Trunk Forward Tilt BR: mean={valid[target].mean():.1f}°, "
          f"std={valid[target].std():.1f}°, "
          f"range=[{valid[target].min():.1f}, {valid[target].max():.1f}]")

    print(f"\n{'Variable':<30} {'n':>5} {'r':>8} {'p-value':>12} {'Sig':>5}")
    print("-" * 70)

    results = []
    for feat, label in grf_features.items():
        sub = df[[feat, target]].dropna()
        n = len(sub)
        if n < 10:
            continue
        r, p = stats.pearsonr(sub[feat], sub[target])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f"{feat:<30} {n:>5} {r:>8.3f} {p:>12.2e} {sig:>5}")
        results.append((feat, label, n, r, p, sig))

    # ── Scatter plots ──
    n_feats = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()

    palette = sns.color_palette('Set2', n_feats)

    for idx, (feat, label, n, r, p, sig) in enumerate(results):
        ax = axes[idx]
        sub = df[[feat, target]].dropna()

        sns.regplot(
            data=sub, x=feat, y=target, ax=ax,
            color=palette[idx],
            scatter_kws={'alpha': 0.45, 's': 30, 'edgecolor': 'white', 'linewidth': 0.3},
            line_kws={'linewidth': 2},
        )

        # Annotate stats
        ax.annotate(
            f'r = {r:.3f}  (p = {p:.2e})\nn = {n}',
            xy=(0.05, 0.95), xycoords='axes fraction',
            fontsize=11, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.85, edgecolor='gray'),
        )

        ax.set_xlabel(label, fontsize=12)
        ax.set_ylabel('Trunk Forward Tilt at BR (deg)', fontsize=12)
        ax.set_title(label.replace(' (N)', '').replace(' (deg)', ''), fontsize=13, fontweight='bold')

    # Remove last empty subplot if odd number
    for j in range(n_feats, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle('Lead Leg GRF Components vs Trunk Forward Tilt at Ball Release',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()

    output_dir = os.path.join('baseball_pitching', 'imgs')
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'lead_grf_vs_trunk_tilt_br.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"\nScatter plot saved to {save_path}")
    plt.close()

    # ── Speed-grouped comparison ──
    print("\n" + "=" * 70)
    print("Speed-Grouped Analysis (split at 90 mph)")
    print("=" * 70)

    speed_col = 'pitch_speed_mph'
    df_sp = df.dropna(subset=[speed_col, target])
    df_sp['speed_group'] = np.where(df_sp[speed_col] >= 90, 'Fast (>=90 mph)', 'Slow (<90 mph)')

    for group_name, gdf in df_sp.groupby('speed_group'):
        print(f"\n[{group_name}]  n = {len(gdf)}")
        for feat, label in grf_features.items():
            sub = gdf[[feat, target]].dropna()
            if len(sub) < 10:
                continue
            r, p = stats.pearsonr(sub[feat], sub[target])
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            print(f"  {feat:<30} r={r:>7.3f}  p={p:.3e}  {sig}")

    # ── Scatter coloured by speed group ──
    fig2, axes2 = plt.subplots(2, 3, figsize=(20, 12))
    axes2 = axes2.flatten()

    group_colors = {'Fast (>=90 mph)': '#e74c3c', 'Slow (<90 mph)': '#3498db'}

    for idx, (feat, label, n, r, p, sig) in enumerate(results):
        ax = axes2[idx]
        sub = df_sp[[feat, target, 'speed_group']].dropna()

        for gname, gdata in sub.groupby('speed_group'):
            r_g, p_g = stats.pearsonr(gdata[feat], gdata[target])
            ax.scatter(gdata[feat], gdata[target],
                       alpha=0.45, s=30, color=group_colors[gname],
                       label=f'{gname} (r={r_g:.3f})', edgecolor='white', linewidth=0.3)

        # Overall regression line
        sub_all = df[[feat, target]].dropna()
        slope, intercept, _, _, _ = stats.linregress(sub_all[feat], sub_all[target])
        x_range = np.linspace(sub_all[feat].min(), sub_all[feat].max(), 100)
        ax.plot(x_range, slope * x_range + intercept, 'k--', linewidth=1.5, alpha=0.6, label=f'All (r={r:.3f})')

        ax.set_xlabel(label, fontsize=12)
        ax.set_ylabel('Trunk Forward Tilt at BR (deg)', fontsize=12)
        ax.set_title(label.replace(' (N)', '').replace(' (deg)', ''), fontsize=13, fontweight='bold')
        ax.legend(fontsize=9, loc='best')

    for j in range(n_feats, len(axes2)):
        fig2.delaxes(axes2[j])

    fig2.suptitle('Lead Leg GRF vs Trunk Forward Tilt at BR (by Speed Group)',
                  fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()

    save_path2 = os.path.join(output_dir, 'lead_grf_vs_trunk_tilt_br_by_speed.png')
    plt.savefig(save_path2, dpi=200, bbox_inches='tight')
    print(f"\nSpeed-grouped scatter saved to {save_path2}")
    plt.close()


if __name__ == '__main__':
    analyze_lead_grf_vs_trunk_tilt_br()
