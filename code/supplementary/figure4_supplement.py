"""
figure4_supplement.py

Figure 4 supplement (Supplementary Figure 6): the same mediation model
(Effective Dose (DCI_AM) -> HVA Change (Z_Change) -> outcome) as Figure 4's
main panel 2, repeated for 6 secondary clinical outcomes, composed into one
3x2 grid:
    Sit change (12mo), Sit change (24mo), OGC Resolution,
    Insomnia, Dyskinesia, Diarrhea

Mediation predictor (X) = DCI_AM, matching Figure 4's main mediation panel.
Dose-weighting definition: `DCI_AM_effdose_reached` (figure2.py's primary
variant, "dose reaching the structure" -- see figure2.py's module
docstring, METHODS item 2, for the formula).

DEPENDENCY
----------
Reads `data/processed/figure4_broad_cohort_dataset.csv`, produced by
figure4.py -- run that script first. (This is the "broad cohort": all
subjects with imaging/dose data, including those without complete GMFM
follow-up.)

OUTPUTS
-------
    figures/supplementary/suppfig6_mediation_secondary_outcomes_grid.png
    figures/supplementary/suppfig6_mediation_<outcome>.png   (individual panels)
    data/processed/figure4_supplement_mediation_summary.csv
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pingouin as pg

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
FIGURE_DIR = os.path.join(REPO_ROOT, 'figures', 'supplementary')

BROAD_COHORT_CSV = os.path.join(PROCESSED_DIR, 'figure4_broad_cohort_dataset.csv')
SUMMARY_CSV = os.path.join(PROCESSED_DIR, 'figure4_supplement_mediation_summary.csv')

FIGURE_DPI = 600
PRIMARY_COLOR = 'darkgreen'   # matches figure4.py
COVARIATES = ['Age', 'Sex_bin', 'Z_Baseline', 'Volume (mm3)']

# Dose-weighting definition -- figure2.py's primary variant, "dose
# reaching the structure" (see the module docstring above).
DCI_AM_COLUMN = 'DCI_AM_effdose_reached'

# The 6 secondary outcomes, in the 3x2 grid layout order (2 rows x 3 cols).
# key -> display y-axis label for the mediation diagram's outcome box.
OUTCOMES = [
    ('Sit_change_12M', 'Sitting\n(12mo)'),
    ('Sit_change_24M', 'Sitting\n(24mo)'),
    ('OGC_Resolution', 'OGC\nResolution'),
    ('Insomnia_event', 'Insomnia'),
    ('Dyskinesia_event', 'Dyskinesia'),
    ('Diarrhea_change', 'Diarrhea'),
]

# Verbose output (every computed statistic/model summary) is available
# via --verbose/-v; without it, only short progress messages are shown.
VERBOSE = '--verbose' in sys.argv or '-v' in sys.argv
_real_print = print


def print(*args, **kwargs):
    if VERBOSE:
        _real_print(*args, **kwargs)


def progress(msg):
    _real_print(msg)


def _require_files(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s):\n  " + "\n  ".join(missing) +
            "\n\nRun figure4.py first."
        )



# =============================================================================
# MEDIATION MACHINERY
# =============================================================================

def sigstar(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "n.s."


def standardize_for_mediation(data, cols):
    """Z-score the given columns (mean 0, SD 1) before pg.mediation_analysis.
    pingouin reports RAW regression slopes per path; X (a dose x overlap
    composite) and M/Y (Z-scored change scores, not renormalized to unit
    variance) are on incompatible scales, so raw coefficients aren't
    comparable in magnitude across paths even when similarly significant.
    Standardizing is a per-column linear rescaling, so every path's
    t-statistic/p-value is left EXACTLY unchanged -- only the coefficient's
    scale becomes a standardized beta, comparable across paths."""
    out = data.copy()
    for c in cols:
        out[c] = (out[c] - out[c].mean()) / out[c].std()
    return out


def get_pg_value(med, path, col="coef"):
    return med.loc[med["path"] == path, col].iloc[0]


def plot_mediation_from_pg(
    med, x_label="Effective\nDose", m_label="HVA\nChange", y_label="Outcome",
    title=None, decimals=2, figsize=(8, 8), base_figsize=(8, 8), scale_multiplier=1,
    ax=None, save_path=None, dpi=FIGURE_DPI,
):
    """Mediation-path box diagram from a pingouin `mediation_analysis` result.
    ax=None draws its own standalone figure (saved to save_path if given);
    ax=<Axes> draws into that Axes instead, for composing the 3x2 grid."""
    scale = figsize[0] / base_figsize[0] * scale_multiplier

    a = get_pg_value(med, "Z_Change ~ X", "coef")
    p_a = get_pg_value(med, "Z_Change ~ X", "pval")
    b = get_pg_value(med, "Y ~ Z_Change", "coef")
    p_b = get_pg_value(med, "Y ~ Z_Change", "pval")
    c_total = get_pg_value(med, "Total", "coef")
    p_c = get_pg_value(med, "Total", "pval")
    c_direct = get_pg_value(med, "Direct", "coef")
    p_direct = get_pg_value(med, "Direct", "pval")
    ab = get_pg_value(med, "Indirect", "coef")
    p_ab = get_pg_value(med, "Indirect", "pval")

    fmt = f"{{:.{decimals}f}}"

    standalone = ax is None
    fig = None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=17 * scale)

    box_w, box_h = 2.75, 1.5

    def draw_box(x, y, text, facecolor):
        patch = FancyBboxPatch((x - box_w / 2, y - box_h / 2), box_w, box_h,
                               boxstyle="round,pad=0.04,rounding_size=0.08",
                               linewidth=2.2 * scale, edgecolor="black", facecolor=facecolor, zorder=3)
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=17 * scale, zorder=4)

    x_pos, m_pos, y_pos = (1.75, 3.75), (5.00, 7.45), (8.25, 3.75)
    draw_box(*x_pos, x_label, "#b2182b")
    draw_box(*m_pos, m_label, "#ead9bd")
    draw_box(*y_pos, y_label, "#5b8f5a")

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=22 * scale, lw=2.5 * scale, color="0.3",
                    shrinkA=0, shrinkB=0, zorder=2)

    def border_point(p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = x2 - x1, y2 - y1
        tx = (box_w / 2) / abs(dx) if dx != 0 else float("inf")
        ty = (box_h / 2) / abs(dy) if dy != 0 else float("inf")
        t = min(tx, ty)
        return (x1 + dx * t, y1 + dy * t)

    def arrow_between(p1, p2, **kwargs):
        start, end = border_point(p1, p2), border_point(p2, p1)
        ax.add_patch(FancyArrowPatch(start, end, **arrow_kw, **kwargs))

    arrow_between(x_pos, m_pos)
    ax.text(2.3, 5.95, f"Path a:\nβ = {fmt.format(a)} {sigstar(p_a)}", ha="center", va="center", fontsize=13.5 * scale)

    arrow_between(m_pos, y_pos)
    ax.text(7.8, 5.95, f"Path b:\nβ = {fmt.format(b)} {sigstar(p_b)}", ha="center", va="center", fontsize=13.5 * scale)

    direct_start = (x_pos[0] + box_w / 2, x_pos[1])
    direct_end = (y_pos[0] - box_w / 2, y_pos[1])
    ax.add_patch(FancyArrowPatch(direct_start, direct_end, linestyle="--", **arrow_kw))
    ax.text(5.0, 4.25, f"Direct Effect (c'):\nβ = {fmt.format(c_direct)} {sigstar(p_direct)}",
           ha="center", va="center", fontsize=13.5 * scale)

    total_y = 1.65
    total_start = (x_pos[0], x_pos[1] - box_h / 2)
    total_mid1 = (x_pos[0], total_y)
    total_mid2 = (y_pos[0], total_y)
    total_end = (y_pos[0], y_pos[1] - box_h / 2)
    ax.plot([total_start[0], total_mid1[0], total_mid2[0]], [total_start[1], total_mid1[1], total_mid2[1]],
           color="0.3", lw=2.5 * scale, zorder=2)
    ax.add_patch(FancyArrowPatch(total_mid2, total_end, arrowstyle="-|>", mutation_scale=22 * scale,
                                 lw=2.5 * scale, color="0.3", shrinkA=0, shrinkB=0, zorder=2))
    ax.text(5.0, total_y + 0.25, f"Total Effect (c):\nβ = {fmt.format(c_total)} {sigstar(p_c)}",
           ha="center", va="bottom", fontsize=13.5 * scale)

    ax.text(5, 0.55, "*p<0.05, **p<0.01, n.s.=not significant", ha="center", va="center", fontsize=13.5 * scale)

    if standalone:
        plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)

    return dict(a=a, p_a=p_a, b=b, p_b=p_b, c_total=c_total, p_c=p_c,
                c_direct=c_direct, p_direct=p_direct, indirect=ab, p_indirect=p_ab)



# =============================================================================
# MAIN
# =============================================================================

def main():
    progress("Generating Figure 4 supplement (secondary-outcome mediation sweep)...")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    _require_files([BROAD_COHORT_CSV])
    df_se_base = pd.read_csv(BROAD_COHORT_CSV)
    print(f"Loaded {BROAD_COHORT_CSV}: n={len(df_se_base)} subjects (broad cohort)")

    # =========================================================================
    # PART A: 6 SECONDARY OUTCOMES, DCI_AM_effdose_reached (primary), 3x2 grid
    # =========================================================================
    progress("Running mediation models for 6 secondary outcomes...")
    print("\n" + "=" * 80)
    print("PART A: 6 secondary-outcome mediation sweep (DCI_AM_effdose_reached)")
    print("=" * 80)

    df_se = df_se_base.copy()
    df_se['DCI_AM'] = df_se[DCI_AM_COLUMN]

    summary_rows = []
    individual_meds = {}

    for outcome_key, outcome_label in OUTCOMES:
        cols = ['DCI_AM', 'Z_Change', outcome_key] + COVARIATES
        n_available = df_se[cols].dropna().shape[0]
        print(f"\n[{outcome_key}] n={n_available}")

        med = pg.mediation_analysis(
            data=standardize_for_mediation(df_se, cols), x='DCI_AM', m='Z_Change', y=outcome_key,
            covar=COVARIATES, n_boot=5000, seed=42,
        )
        print(med)
        individual_meds[outcome_key] = med

        summary_rows.append(dict(
            outcome=outcome_key, n=n_available,
            path_a=get_pg_value(med, "Z_Change ~ X", "coef"),
            path_a_p=get_pg_value(med, "Z_Change ~ X", "pval"),
            path_b=get_pg_value(med, "Y ~ Z_Change", "coef"),
            path_b_p=get_pg_value(med, "Y ~ Z_Change", "pval"),
            total_effect=get_pg_value(med, "Total", "coef"),
            total_effect_p=get_pg_value(med, "Total", "pval"),
            direct_effect=get_pg_value(med, "Direct", "coef"),
            direct_effect_p=get_pg_value(med, "Direct", "pval"),
            indirect_effect=get_pg_value(med, "Indirect", "coef"),
            indirect_effect_p=get_pg_value(med, "Indirect", "pval"),
        ))

        # Individual panel (in addition to the composed grid), matching the
        # main figure's single-mediation styling.
        plot_mediation_from_pg(
            med, x_label="Effective\nDose", m_label="HVA\nChange", y_label=outcome_label,
            decimals=2, figsize=(20, 20), scale_multiplier=1.3,
            save_path=os.path.join(FIGURE_DIR, f'suppfig6_mediation_{outcome_key.lower()}.png'),
        )

    # Composed 3x2 grid
    fig, axes = plt.subplots(2, 3, figsize=(30, 20))
    for ax, (outcome_key, outcome_label) in zip(axes.flat, OUTCOMES):
        plot_mediation_from_pg(
            individual_meds[outcome_key], ax=ax,
            x_label="Effective\nDose", m_label="HVA\nChange", y_label=outcome_label,
            decimals=2, figsize=(10, 10), scale_multiplier=1.3, title=outcome_key,
        )
    fig.tight_layout()
    grid_path = os.path.join(FIGURE_DIR, 'suppfig6_mediation_secondary_outcomes_grid.png')
    fig.savefig(grid_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved 3x2 mediation grid: {grid_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    pd.set_option('display.width', 160)
    print("\n" + summary_df.round(4).to_string(index=False))
    print(f"\nSaved: {SUMMARY_CSV}")
    print(f"Figures saved to: {FIGURE_DIR}")

    progress(f"Done. Mediation grid saved to {grid_path}, summary table saved to {SUMMARY_CSV}.")


if __name__ == '__main__':
    main()
