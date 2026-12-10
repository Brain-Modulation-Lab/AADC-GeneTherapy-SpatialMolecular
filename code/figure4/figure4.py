"""
figure4.py

Figure 4 -- clinical motor outcome (GMFM), mediation of the dose -> HVA ->
GMFM pathway, an independent-sitting logistic model, LOOCV prediction of
GMFM change, a mixed-effects model of early HVA change as a biomarker for
GMFM change, and dose/HVA-threshold dynamics for three side-effect/milestone
outcomes.

Panels:

  1. GMFM trajectory (Baseline -> 12mo -> 24mo) overlaid on the CSF HVA
     trajectory (Baseline, 3, 6, 12, 24mo) on a shared real-month axis,
     analogous to Figure 1's HVA/3-OMD trajectory panel. Shows GMFM
     continuing to rise through 24 months while CSF HVA plateaus after
     Month 6-12, motivating the mediation model in Panel 2.
  2. Mediation model: Effective Dose (DCI_AM) -> HVA Change (Z_Change) ->
     GMFM Change (Z_GMFM_Change). The mediation predictor (X) is DCI_AM,
     the dopaminergic-system effective-dose composite (mean of
     EffectiveDose_SNc/VTA) -- consistent with how Fig2/Fig3 and the
     secondary-outcome mediation analyses in figure4_supplement.py define
     "effective dose," as opposed to Gene_Expression_effective, the
     DDC/AHBA-based composite.
  3. Independent sitting at 24 months (and, for comparison, 12 months):
     an adjusted logistic model of Sit_change_24M ~ Z_Change + DCI_AM +
     Age + Sex_bin + Z_Baseline + Volume, shown as observed-probability
     bins (with Wilson CI), the continuous adjusted logistic curve (with
     CI band), and jittered raw points, combined in one panel.
  4. Leave-one-out cross-validation of GMFM change (Actual vs. Predicted).
     Predictors: Z_Change, Z_Baseline, Sex_bin, selected via a constrained
     search over non-circular, sensible predictor combinations (a single
     delivery representation at a time; no raw dose/concentration term
     alongside the effective-dose composite already built from them),
     evaluated by LOOCV Spearman rho with a search-corrected permutation
     check. A comparison table (run_loocv_model_comparison) contrasts
     delivery-based, biochemical-restoration-based, and combined models
     against a demographic-only floor model.
  4b. Mixed-effects model of GMFM change (12- and 24-month visits stacked,
      random intercept per subject) on early (6-month) HVA change, with a
      fixed effect for follow-up visit (Time24) separating the biomarker's
      predictive effect from continued motor improvement independent of
      HVA. Pooling both follow-up visits uses every available subject-visit
      observation rather than collapsing to single-timepoint complete-case
      pairs, which would drop subjects with only one follow-up visit.
  5. Threshold/step-function dynamics for OGC Resolution, Insomnia, and
     Dyskinesia: at what HVA-change or effective-dose level does the
     probability of each outcome step up, with a bootstrap 95% CI on the
     threshold location. The step-threshold model uses Firth-penalized
     logistic regression (see fit_logit_firth), since a binary threshold
     split combined with several covariates on a small, often rare-event
     sample is prone to complete or quasi-complete separation under
     ordinary maximum likelihood.

A side-effect prevalence overview (fraction of the cohort with each of the
three outcomes) is also produced as a standalone summary panel.

The OGC Resolution threshold panel (5a) reports its threshold in absolute
CSF HVA units as a change from baseline (nmol/L, ~53.0, 95% bootstrap CI
47.5-206.0), not as an absolute post-treatment concentration -- see
`extract_threshold_table` for the Z_Change-to-nmol/L conversion. This unit
conversion does not affect the step-threshold model's own fit or its
ΔAIC vs. logistic/linear alternatives (panels g/h/i, Supplementary Table
8); it only affects how panel 5a's threshold is displayed in clinical
units.

DCI_AM refers throughout to DCI_AM_effdose_reached, figure2.py's "dose
reaching the structure" effective-dose variant (see that script's
`add_dose_variants` for the exact formula). Total_dose_decimal is included
as an adjustment covariate for the threshold and mixed-effects models
whenever the tested predictor is not itself dose-derived (e.g. Z_Change);
it is omitted when the predictor is DCI_AM, since DCI_AM is by construction
a function of Total_dose_decimal and including both would be near-circular.

Sit_change_24M, Sit_change_12M, and Diarrhea_change are each coded as a
follow-up-minus-baseline difference (e.g. Sit>30sec_24M - Sit>30sec_BL),
which is strictly binary only if no subject regresses (e.g. sits at
baseline but not at follow-up). In this cohort all three outcomes are
monotonic, so the differences are valid {0, 1} indicators for the
logistic/mediation models below.

The supplementary 3x2 mediation grid (Sit change 12mo/24mo, OGC Resolution,
Insomnia, Dyskinesia, Diarrhea) is produced by the companion script
`figure4_supplement.py`, which takes this script's output dataset as
input -- run this script first.

DEPENDENCY
----------
Reads `data/processed/figure2_snc_vta_dataset.csv` (from figure2.py) and
`data/raw/ClinicalData.csv` (GMFM + secondary
clinical outcomes, n=45 enrolled). Run figure2.py first.

OUTPUTS
-------
    figures/figure4/*.png
    data/processed/figure4_gmfm_cohort_dataset.csv    (n with GMFM scores --
                                                        panels 2 and 4; carries
                                                        all DCI_AM_* variant
                                                        columns plus the
                                                        'DCI_AM' alias used by
                                                        this script, set to
                                                        DCI_AM_effdose_reached)
    data/processed/figure4_broad_cohort_dataset.csv   (n with imaging data,
                                                        regardless of GMFM
                                                        completeness -- panels
                                                        3 and 5, and the input
                                                        to the secondary-
                                                        outcome mediation
                                                        supplement, see
                                                        code/supplementary/
                                                        figure4_supplement.py)
    data/processed/figure4_threshold_table.csv        (panel 5's full
                                                        threshold-comparison
                                                        table)
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from scipy import stats
import pingouin as pg
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
FIGURE_DIR = os.path.join(REPO_ROOT, 'figures', 'figure4')

SNC_VTA_CSV = os.path.join(PROCESSED_DIR, 'figure2_snc_vta_dataset.csv')
OUTCOMES_CSV = os.path.join(RAW_DIR, 'ClinicalData.csv')

GMFM_COHORT_CSV = os.path.join(PROCESSED_DIR, 'figure4_gmfm_cohort_dataset.csv')
BROAD_COHORT_CSV = os.path.join(PROCESSED_DIR, 'figure4_broad_cohort_dataset.csv')
THRESHOLD_TABLE_CSV = os.path.join(PROCESSED_DIR, 'figure4_threshold_table.csv')

FIGURE_DPI = 600
PRIMARY_COLOR = 'darkgreen'

# DCI_AM dose-weighting definition used throughout this script: figure2.py's
# "dose reaching the structure" effective-dose variant (see that script's
# `add_dose_variants` for the exact formula).
DCI_AM_COLUMN = 'DCI_AM_effdose_reached'

# Console output is verbose by default (every computed statistic/model
# summary, printed as this script runs) -- pass --verbose/-v to see it.
# Without that flag, only short progress messages are shown.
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
            "\n\nRun figure2.py first if figure2_snc_vta_dataset.csv is missing."
        )


# =============================================================================
# SHARED STYLING HELPERS
# =============================================================================

def _set_pub_rcparams(scale=1.5):
    plt.rcParams.update({
        "font.size": int(np.round(13 * scale)),
        "axes.titlesize": int(np.round(15 * scale)),
        "axes.labelsize": int(np.round(14 * scale)),
        "xtick.labelsize": int(np.round(12 * scale)),
        "ytick.labelsize": int(np.round(12 * scale)),
        "legend.fontsize": int(np.round(12 * scale)),
    })


def _apply_pub_style(ax, scale=1.5):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5 * scale)
    ax.spines["bottom"].set_linewidth(1.5 * scale)
    ax.tick_params(axis="both", width=1.5 * scale, length=5 * scale)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.grid(axis="x", visible=False)


# =============================================================================
# PANEL 1: GMFM + HVA TRAJECTORY OVERLAY
# Motivates Panel 2's mediation model: shows GMFM continuing to rise through
# 24 months while CSF HVA plateaus after Month 6-12 (see by_month.py for the
# paired 12-vs-24-month characterization).
# =============================================================================

FIGURE1_CSV = os.path.join(PROCESSED_DIR, 'figure1_dataset.csv')
# Includes Month 3, a sparser, optional visit (n=7 vs. 27-40 at the other
# timepoints). The trailing space in 'Month 3 ' matches figure1_dataset.csv's
# own FU label exactly, which the `.isin()` filter below requires.
HVA_MONTH_MAP = {'Baseline_avg': 0, 'Month 3 ': 3, 'Month 6': 6, 'Month 12': 12, 'Month 24': 24}


def load_hva_by_visit_local():
    """One row per (Subject, Month) with HVA's raw CSF concentration
    (nmol/L, the same unit/column figure1.py's metabolite-trajectory panel
    uses) and its Z_Change, on a real month x-axis.

    Both Value and Z_Change for a given Subject/FU are identical across all
    4 Pauli atlas labels, so filtering to a single label (SNc) gives a
    non-duplicated source. Defined locally (rather than imported from
    by_month.py, which contains the equivalent `load_hva_zchange_by_visit()`)
    because by_month.py imports figure4.py, and importing back would be
    circular."""
    # figure1_dataset.csv ships with the anonymized 'Subject_ID' column
    # name; renamed to 'Subject' here to match this function's own filters.
    fig1 = pd.read_csv(FIGURE1_CSV).rename(columns={'Subject_ID': 'Subject'})
    d = fig1[(fig1['Group'] == 'HVA') & (fig1['Label'] == 'SNc')][['Subject', 'FU', 'Value', 'Z_Change']]
    d = d.drop_duplicates(subset=['Subject', 'FU'])
    d = d[d['FU'].isin(HVA_MONTH_MAP)].copy()
    d['Month'] = d['FU'].map(HVA_MONTH_MAP)
    return d[['Subject', 'Month', 'Value', 'Z_Change']]


def get_hva_baseline_sigma():
    """The baseline population SD used to build Z_Change in figure1.py
    (Z_Value = (Value - mu) / sigma; Z_Change = Z_Value - Z_Baseline), in
    nmol/L. Identical across atlas labels (SNc/VTA/...) for a given Group,
    so any single label is a valid source -- SNc, matching
    load_hva_by_visit_local's own convention.

    By construction Z_Change = (Value - Baseline_Value) / sigma, so
    multiplying a raw (unstandardized) Z_Change value by this sigma
    recovers an actual CSF HVA CHANGE-FROM-BASELINE in nmol/L -- see
    extract_threshold_table for how this is used to convert a fitted
    Z_Change threshold into clinical units."""
    fig1 = pd.read_csv(FIGURE1_CSV)
    row = fig1[(fig1['Group'] == 'HVA') & (fig1['Label'] == 'SNc')]
    return float(row['sigma'].iloc[0])


def plot_gmfm_hva_overlay_pub(
    df_gmfm_long, hva_df, gmfm_value_col="Value", gmfm_subject_col="Subject ID",
    gmfm_month_col="Month", hva_value_col="Value", figsize=(19, 17), scale=4, title=None,
    gmfm_color=PRIMARY_COLOR, hva_color='darkred', ci_color='0.85',
    linewidth_individual=0.9, linewidth_mean=3.2, marker_size_mean=9,
    alpha_individual=0.18, alpha_ci=0.8, save_path=None, dpi=FIGURE_DPI,
):
    """GMFM trajectory (raw score, left axis) with the HVA trajectory (raw
    CSF concentration, nmol/L -- the same unit as figure1.py's metabolite
    panel, not a Z-score) overlaid on a shared, real-month x-axis (Baseline,
    3, 6, 12, 24mo), so the pattern of GMFM continuing to rise after HVA
    plateaus is spatially accurate rather than only implied by adjacent
    panels.

    Each group mean is colored to match its own series (GMFM mean in
    gmfm_color, HVA mean in hva_color) so that, with two different means
    sharing one panel, each ties visually back to its own axis and
    individual-trajectory lines. Both series also keep faint per-patient
    trajectories in the background (alpha_individual), with alpha tuned low
    enough that both spaghetti layers stay legible together."""
    _set_pub_rcparams(scale)
    fig, ax = plt.subplots(figsize=figsize)
    ax2 = ax.twinx()

    # --- GMFM: faint individual trajectories (background texture only) ---
    for _, patient_df in df_gmfm_long.groupby(gmfm_subject_col):
        patient_df = patient_df.dropna(subset=[gmfm_value_col]).sort_values(gmfm_month_col)
        if len(patient_df) < 2:
            continue
        ax.plot(patient_df[gmfm_month_col], patient_df[gmfm_value_col], color=gmfm_color,
               linewidth=linewidth_individual * scale, alpha=alpha_individual, zorder=1)

    # --- HVA: faint individual trajectories (background texture only) ---
    for _, patient_df in hva_df.groupby('Subject'):
        patient_df = patient_df.dropna(subset=[hva_value_col]).sort_values('Month')
        if len(patient_df) < 2:
            continue
        ax2.plot(patient_df['Month'], patient_df[hva_value_col], color=hva_color,
                linewidth=linewidth_individual * scale, alpha=alpha_individual, zorder=1)

    # --- HVA: group mean +/- 95% CI (right axis), drawn before GMFM's mean
    # so GMFM's mean line renders on top at their crossing point ---
    hva_summary = (hva_df.groupby('Month')[hva_value_col].agg(['mean', 'std', 'count']).reset_index())
    hva_summary['ci95'] = 1.96 * hva_summary['std'] / np.sqrt(hva_summary['count'])
    hx, hy, herr = hva_summary['Month'].values, hva_summary['mean'].values, hva_summary['ci95'].values
    ax2.fill_between(hx, hy - herr, hy + herr, color=hva_color, alpha=0.15, zorder=2)
    hva_line, = ax2.plot(hx, hy, color=hva_color, linewidth=linewidth_mean * scale, marker='o',
                        markersize=marker_size_mean * scale * 0.55, label="HVA", zorder=3)

    # --- GMFM: group mean +/- 95% CI (left axis), emphasized, on top ---
    gmfm_summary = (df_gmfm_long.groupby(gmfm_month_col)[gmfm_value_col]
                    .agg(['mean', 'std', 'count']).reset_index())
    gmfm_summary['ci95'] = 1.96 * gmfm_summary['std'] / np.sqrt(gmfm_summary['count'])
    gx, gy, gerr = gmfm_summary[gmfm_month_col].values, gmfm_summary['mean'].values, gmfm_summary['ci95'].values
    ax.fill_between(gx, gy - gerr, gy + gerr, color=ci_color, alpha=alpha_ci, zorder=4)
    gmfm_line, = ax.plot(gx, gy, color=gmfm_color, linewidth=linewidth_mean * scale,
                        marker='o', markersize=marker_size_mean * scale * 0.55,
                        label="GMFM", zorder=5)

    ax.set_xticks(sorted(set(list(gx) + list(hx))))
    ax.set_xlabel("Month")
    ax.set_ylabel("GMFM Score", color=gmfm_color)
    ax2.set_ylabel("CSF HVA Concentration [nmol/L]", color=hva_color)
    ax.tick_params(axis='y', labelcolor=gmfm_color)
    ax2.tick_params(axis='y', labelcolor=hva_color, width=1.5 * scale, length=5 * scale)
    _apply_pub_style(ax, scale)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_linewidth(1.5 * scale)
    ax2.grid(False)

    y_all = df_gmfm_long[gmfm_value_col].dropna()
    yrange = y_all.max() - y_all.min()
    ax.set_ylim(y_all.min() - 0.08 * yrange, y_all.max() + 0.12 * yrange)

    ax.set_title(title)
    # Legend placed inside the plot area (upper left) with short "GMFM"/
    # "HVA" labels only -- each line's color already ties it to its own
    # axis label.
    handles = [gmfm_line, hva_line]
    ax.legend(handles=handles, labels=[h.get_label() for h in handles], frameon=False, loc='upper left')
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)



# =============================================================================
# PANEL 2: MEDIATION MODEL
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

    pingouin's mediation_analysis reports RAW (unstandardized) regression
    slopes for every path. X (DCI_AM, spanning roughly 0-125) and M/Y
    (Z-scored change scores that are not renormalized to unit variance --
    e.g. Z_Change has SD~3.5, Z_GMFM_Change SD~2.1) are on different,
    incompatible scales, so raw path coefficients are not comparable to
    each other in magnitude: a small-looking coefficient can still be
    highly significant simply because its predictor spans a much larger
    raw range.

    Standardizing is a per-column linear rescaling, so every path's
    t-statistic and p-value are unchanged by this step -- it only turns
    each path's coefficient into a standardized beta (SDs of outcome per SD
    of predictor), comparable across paths, which is the conventional way
    mediation/path coefficients are reported (Baron & Kenny / Hayes PROCESS
    style)."""
    out = data.copy()
    for c in cols:
        out[c] = (out[c] - out[c].mean()) / out[c].std()
    return out


def get_pg_value(med, path, col="coef"):
    return med.loc[med["path"] == path, col].iloc[0]


def plot_mediation_from_pg(
    med, x_label="Effective\nDose", m_label="HVA\nChange", y_label="GMFM\nChange",
    title=None, decimals=2, figsize=(8, 8), base_figsize=(8, 8), scale_multiplier=1,
    ax=None, save_path=None, dpi=FIGURE_DPI,
):
    """
    Mediation-path box diagram from a pingouin `mediation_analysis` result.

    ax : matplotlib Axes or None
        If None (default), creates its own standalone figure and saves to
        `save_path` if given. If given, draws into that Axes instead (no new
        figure, no save) -- used to compose the 3x2 supplementary grid in
        figure4_supplement.py.
    """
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

    return ab, p_ab


# =============================================================================
# PANEL 3: INDEPENDENT SITTING AT 24 MONTHS
# =============================================================================

def plot_observed_probability_bins(
    df, outcome, predictor, covariates=None, n_bins=4, figsize=(8, 6), scale=1.5,
    predictor_label=None, point_color=PRIMARY_COLOR, line_color='black', ci_alpha=0.15,
    title=None, save_path=None, dpi=FIGURE_DPI,
):
    """
    Observed event probability by predictor bin (Wilson 95% CI), with the
    continuous adjusted-logistic-regression curve (95% CI band) and raw
    jittered data points overlaid -- all three elements in one panel.
    """
    if covariates is None:
        covariates = []
    if predictor_label is None:
        predictor_label = predictor

    cols = [outcome, predictor] + covariates
    d = df[cols].dropna().copy()

    d["bin"] = pd.qcut(d[predictor], q=n_bins, duplicates="drop")
    d["bin_mid"] = d["bin"].apply(lambda x: (x.left + x.right) / 2).astype(float)

    obs = d.groupby("bin_mid", observed=True)[outcome].agg(["mean", "count", "sum"]).reset_index()
    ci_low, ci_high = proportion_confint(count=obs["sum"], nobs=obs["count"], alpha=0.05, method="wilson")
    obs["ci_low"], obs["ci_high"] = ci_low, ci_high
    obs["yerr_low"] = obs["mean"] - obs["ci_low"]
    obs["yerr_high"] = obs["ci_high"] - obs["mean"]

    formula = outcome + " ~ " + predictor
    if covariates:
        formula += " + " + " + ".join(covariates)
    m = smf.logit(formula, data=d).fit(disp=False)

    x_grid = np.linspace(d[predictor].min(), d[predictor].max(), 200)
    pred_df = pd.DataFrame({predictor: x_grid})
    for c in covariates:
        pred_df[c] = d[c].mean() if pd.api.types.is_numeric_dtype(d[c]) else d[c].mode().iloc[0]

    pred_summary = m.get_prediction(pred_df).summary_frame(alpha=0.05)
    pred, pred_ci_low, pred_ci_high = pred_summary["predicted"], pred_summary["ci_lower"], pred_summary["ci_upper"]

    OR = np.exp(m.params[predictor])
    CI = np.exp(m.conf_int().loc[predictor])
    pval = m.pvalues[predictor]

    _set_pub_rcparams(scale)
    fig, ax = plt.subplots(figsize=figsize)

    rng = np.random.default_rng(1)
    y_jitter = d[outcome].astype(float) + rng.normal(0, 0.025, len(d))
    ax.scatter(d[predictor], y_jitter, color="0.75", alpha=0.5, s=50 * scale, edgecolor="none", zorder=1)

    ax.fill_between(x_grid, pred_ci_low, pred_ci_high, color=line_color, alpha=ci_alpha, linewidth=0, zorder=2)
    ax.plot(x_grid, pred, color=line_color, linewidth=2.5 * scale, zorder=3)

    ax.errorbar(obs["bin_mid"], obs["mean"], yerr=[obs["yerr_low"], obs["yerr_high"]], fmt="o",
               color=point_color, ecolor=point_color, elinewidth=2, capsize=5, markersize=10 * scale, zorder=4)

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(predictor_label)
    ax.set_ylabel("Observed Sitting Probability")
    if title:
        ax.set_title(title)
    stat_str = f"OR = {OR:.2f}\n(95% CI {CI.iloc[0]:.2f}-{CI.iloc[1]:.2f})\np={pval:.3f}"
    ax.text(0.97, 0.05, stat_str, transform=ax.transAxes, va="bottom", ha="right",
           fontsize=13 * scale, fontweight="bold")
    _apply_pub_style(ax, scale)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return obs, m


# =============================================================================
# PANEL 4: LOOCV PREDICTION OF GMFM CHANGE
# Predictors: Z_Change, Z_Baseline, Sex_bin -- see module docstring for the
# predictor-selection rationale.
# =============================================================================

def simple_correlation_fig4(
    df1, df2, figsize=(8, 8), scatter_color=PRIMARY_COLOR, line_color='black', point_size=70,
    alpha=0.75, x_label=None, y_label=None, textbox_position="top_right", textbox_corr="spearman",
    show_ci=True, scale=1.5, title=None, subtitle=None, save_path=None, dpi=FIGURE_DPI,
):
    _set_pub_rcparams(scale)
    mask = ~(df1.isna() | df2.isna())
    x, y = df1[mask], df2[mask]
    if len(x) < 2:
        raise ValueError("Need at least 2 non-NaN paired observations.")

    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    text_str = (f"ρ = {spearman_r:.2f}\np = {spearman_p:.3f}" if textbox_corr == "spearman"
               else f"R = {pearson_r:.2f}\np = {pearson_p:.3f}")
    text_x, ha = (0.03, "left") if textbox_position == "top_left" else (0.97, "right")

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x, y, s=point_size * scale, color=scatter_color, alpha=alpha,
              edgecolor="black", linewidth=0.7 * scale, zorder=3)

    slope, intercept, r_value, p_value, stderr = stats.linregress(x, y)
    x_grid = np.linspace(x.min(), x.max(), 300)
    y_pred = intercept + slope * x_grid
    ax.plot(x_grid, y_pred, color=line_color, linewidth=2.5 * scale, zorder=2)

    if show_ci:
        n = len(x)
        x_mean = np.mean(x)
        s_err = np.sqrt(np.sum((y - (intercept + slope * x)) ** 2) / (n - 2))
        t_val = stats.t.ppf(0.975, n - 2)
        ci = t_val * s_err * np.sqrt(1 / n + (x_grid - x_mean) ** 2 / np.sum((x - x_mean) ** 2))
        ax.fill_between(x_grid, y_pred - ci, y_pred + ci, color="0.75", alpha=0.25, linewidth=0, zorder=1)

    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.text(text_x, 0.95, text_str, transform=ax.transAxes, va="top", ha=ha, fontsize=13 * scale, fontweight="bold")
    if subtitle:
        ax.text(text_x, 0.80, subtitle, transform=ax.transAxes, va="top", ha=ha, fontsize=11 * scale)
    _apply_pub_style(ax, scale)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return {'pearson_r': pearson_r, 'pearson_p': pearson_p, 'spearman_r': spearman_r, 'spearman_p': spearman_p}


def loocv_model(df, predictors, target="Z_GMFM_Change", save_path=None, title=None):
    """Leave-one-out CV of a linear model; returns both the Spearman rank
    correlation (whether the model correctly ranks patients) and the Pearson
    correlation, each with its p-value, plus R2 and RMSE, so callers (e.g. a
    model-comparison table) do not need to recompute anything from
    y_true/y_pred themselves. save_path=None skips the scatter plot (used
    for comparison-only model specs that don't get their own figure)."""
    loo = LeaveOneOut()
    X = df[predictors].values
    y = df[target].values
    y_true, y_pred = [], []

    for train_idx, test_idx in loo.split(X):
        model = LinearRegression()
        model.fit(X[train_idx], y[train_idx])
        y_true.append(y[test_idx][0])
        y_pred.append(model.predict(X[test_idx])[0])

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    rvals = simple_correlation_fig4(
        pd.Series(y_true), pd.Series(y_pred), figsize=(20, 20), scatter_color=PRIMARY_COLOR,
        line_color='black', point_size=300, alpha=1, x_label='Actual GMFM Change',
        y_label='Predicted GMFM Change', textbox_position='top_right', textbox_corr='spearman',
        show_ci=True, scale=4, title=title, subtitle=f'LOOCV (n={len(df)})' if save_path else None,
        save_path=save_path,
    )

    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return rvals['spearman_r'], rvals['spearman_p'], rvals['pearson_r'], rvals['pearson_p'], r2, rmse


def run_loocv_model_comparison(df, target="Z_GMFM_Change", save_path=None):
    """Compares LOOCV predictive performance across delivery-based,
    biochemical-restoration-based, and combined models of GMFM change,
    supporting the manuscript's claim that dopaminergic restoration predicts
    individual clinical response (adding effective dose to the biochemical
    model does not improve performance beyond HVA restoration alone). A
    demographic-only floor model is included to show that HVA restoration
    adds information beyond baseline/sex alone.

    Covariate base (Z_Baseline, Sex_bin) matches Panel 4's own predictive
    model, so this table stays internally consistent with the LOOCV model
    reported there."""
    model_specs = [
        ("Demographic only", ["Z_Baseline", "Sex_bin"]),
        ("Delivery only (Effective Dose)", ["DCI_AM", "Z_Baseline", "Sex_bin"]),
        ("Biochemical (HVA restoration)", ["Z_Change", "Z_Baseline", "Sex_bin"]),
        ("Combined (Delivery + Biochemical)", ["DCI_AM", "Z_Change", "Z_Baseline", "Sex_bin"]),
    ]

    rows = []
    for label, predictors in model_specs:
        d = df[predictors + [target]].dropna()
        spearman_r, spearman_p, pearson_r, pearson_p, r2, rmse = loocv_model(
            d, predictors, target=target, save_path=None,
        )
        rows.append(dict(
            Model=label, Predictors=" + ".join(predictors), N=len(d),
            Spearman_rho=spearman_r, Spearman_p=spearman_p,
            Pearson_r=pearson_r, Pearson_p=pearson_p, R2=r2, RMSE=rmse,
        ))

    results_df = pd.DataFrame(rows)
    if save_path is not None:
        results_df.to_csv(save_path, index=False)
    return results_df


# =============================================================================
# PANEL 4B: MIXED-EFFECTS MODEL -- EARLY (6-MONTH) HVA PREDICTS GMFM CHANGE
# ACROSS BOTH FOLLOW-UP VISITS
#
# HVA is measured once per subject at 6 months (Month 6/12/24 CSF HVA are
# highly correlated across subjects, consistent with the early plateau
# reported in Methods) and used to predict GMFM change at both follow-up
# visits (12mo and 24mo stacked, one row per subject-visit, random intercept
# per subject), with a fixed Time24 indicator separating the biomarker's own
# predictive effect from continued motor improvement independent of HVA.
# Pooling both visits uses every available subject-visit observation rather
# than collapsing to single-timepoint complete-case pairs, which would drop
# subjects with only one follow-up visit.
# =============================================================================

def fit_hva6_mixed_model(df_gmfm_long, hva6_col='HVA6', time24_col='Time24',
                         covariates=('Age', 'Sex_bin', 'Z_Baseline', 'Vol_mm3', 'DCI_AM'),
                         target='Z_GMFM_Change', group_col='Subject'):
    """Linear mixed-effects model of GMFM change (both 12- and 24-month
    visits stacked) on early (6-month) HVA change, with a random intercept
    per subject."""
    formula = f"{target} ~ {hva6_col} + {time24_col} + " + " + ".join(covariates)
    model = smf.mixedlm(formula, df_gmfm_long, groups=df_gmfm_long[group_col])
    return model.fit()


def plot_mixed_model_hva6_gmfm(
    df_gmfm_long, result, hva6_col='HVA6', time24_col='Time24', target='Z_GMFM_Change',
    covariates=('Age', 'Sex_bin', 'Z_Baseline', 'Vol_mm3', 'DCI_AM'),
    figsize=(20, 20), scale=4, point_size=300, color_12m=PRIMARY_COLOR, color_24m='#4caf50',
    x_label='ΔCSF HVA (6 months)', y_label='GMFM Change', save_path=None, dpi=FIGURE_DPI,
):
    """Early (6-month) HVA change vs. GMFM change, one point per
    subject-visit (12- and 24-month rows both shown -- a subject with both
    visits contributes 2 points), with the mixed model's fixed-effect
    predicted lines (+/- 95% CI via the delta method on the fixed-effect
    covariance) at Time24=0 (12mo) and Time24=1 (24mo), holding other
    covariates at their cohort means.

    Color convention reuses Figure 4's own green palette: PRIMARY_COLOR
    (the default color of every other single-color Fig4 panel) for 12
    months, and the lighter green used for the Dyskinesia threshold panel
    for 24 months, so this panel reads as part of the same figure."""
    _set_pub_rcparams(scale)
    d = df_gmfm_long.dropna(subset=[target, hva6_col, time24_col] + list(covariates)).copy()

    fe = result.fe_params
    fe_cov = result.cov_params().loc[fe.index, fe.index]
    x_grid = np.linspace(d[hva6_col].min(), d[hva6_col].max(), 200)
    cov_means = {c: d[c].mean() for c in covariates}

    fig, ax = plt.subplots(figsize=figsize)

    for t_val, color, label in [(0, color_12m, '12 months'), (1, color_24m, '24 months')]:
        sub = d[d[time24_col] == t_val]
        ax.scatter(sub[hva6_col], sub[target], s=point_size * scale, color=color, alpha=0.85,
                  edgecolor='black', linewidth=0.7 * scale, zorder=3, label=label)

        design = pd.DataFrame({'Intercept': 1.0, hva6_col: x_grid, time24_col: float(t_val),
                               **{c: cov_means[c] for c in covariates}})
        design = design[fe.index]
        pred = design.values @ fe.values
        se = np.sqrt(np.einsum('ij,jk,ik->i', design.values, fe_cov.values, design.values))
        ci = 1.96 * se

        ax.plot(x_grid, pred, color=color, linewidth=2.5 * scale, zorder=2)
        ax.fill_between(x_grid, pred - ci, pred + ci, color=color, alpha=0.15, linewidth=0, zorder=1)

    hva6_b, hva6_p = fe[hva6_col], result.pvalues[hva6_col]
    t24_b, t24_p = fe[time24_col], result.pvalues[time24_col]
    text_str = (f"HVA (6mo):  β={hva6_b:.2f}, p={hva6_p:.3f}\n"
               f"Visit (24 vs. 12mo):  β={t24_b:.2f}, p={t24_p:.3f}")
    ax.text(0.97, 0.97, text_str, transform=ax.transAxes, va='top', ha='right',
           fontsize=13 * scale, fontweight='bold',
           bbox=dict(facecolor='white', edgecolor='none', alpha=1, pad=6 * scale))

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc='lower right', frameon=False)
    _apply_pub_style(ax, scale)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# PANEL 5: THRESHOLD DYNAMICS (OGC Resolution, Insomnia, Dyskinesia)
# =============================================================================

def zscore_col(df, col):
    zcol = col + "_z"
    df[zcol] = (df[col] - df[col].mean()) / df[col].std(ddof=0)
    return zcol


def safe_logit(formula, data):
    try:
        return smf.logit(formula, data=data).fit(disp=False, maxiter=200)
    except Exception as e:
        print(f"Logit failed: {formula}\n{e}")
        return None


def safe_ols(formula, data):
    try:
        return smf.ols(formula, data=data).fit()
    except Exception as e:
        print(f"OLS failed: {formula}\n{e}")
        return None


class _FirthLogitResults:
    """Minimal results wrapper exposing the same attributes
    run_threshold_analysis actually reads off a statsmodels Logit result
    (.aic, .bic, .prsquared), plus .params/.bse/.llf/.mle_retvals for
    diagnostics. AIC/BIC/pseudo-R2 are computed from the Firth-penalized
    log-likelihood (standard convention for reporting Firth model fit,
    e.g. R's `logistf`) -- not directly comparable in magnitude to an
    ordinary-MLE AIC, but internally consistent across every threshold
    candidate this fits (all fit the same way), which is all that's needed
    to pick a best cut-point and to report a non-degenerate fit statistic."""
    def __init__(self, params, bse, llf, llnull, converged, nobs):
        self.params, self.bse, self.llf, self.llnull, self.nobs = params, bse, llf, llnull, nobs
        k = len(params)
        self.aic = 2 * k - 2 * llf
        self.bic = np.log(nobs) * k - 2 * llf
        self.prsquared = 1 - llf / llnull if llnull != 0 else np.nan
        self.mle_retvals = {"converged": converged}


def fit_logit_firth(formula, data, max_iter=200, tol=1e-8):
    """Firth's (1993) bias-reduced logistic regression, via the standard
    modified-score IRLS algorithm (Heinze & Schemper 2002): at each
    iteration, the ordinary IRLS score is shifted by each observation's hat-
    matrix leverage times (0.5 - p_i), which is equivalent to maximizing the
    likelihood penalized by the Jeffreys-invariant prior (0.5*log|X'WX|).
    This keeps coefficients finite and standard errors well-defined even
    under complete/quasi-complete separation, where ordinary MLE (`smf.
    logit`) diverges, and reduces to ~ordinary MLE (a small finite-sample
    bias correction) when the data are not separated -- so it is safe to
    use as the estimator for every step-threshold model fit here rather
    than only as a special-case fallback.

    Used for run_threshold_analysis's step-threshold model, where a binary
    threshold split combined with several covariates on a small, often
    rare-event sample is prone to complete or quasi-complete separation
    under ordinary MLE. Not used for the linear-probability or
    continuous-logistic comparison models, which do not show this failure
    mode.

    Returns a `_FirthLogitResults`-wrapped fit, or None if the IRLS step
    itself becomes singular (rare, since Firth's penalty is designed to
    avoid exactly this)."""
    import patsy
    y_df, X_df = patsy.dmatrices(formula, data, return_type="dataframe")
    y = y_df.iloc[:, 0].values.astype(float)
    cols = X_df.columns
    X = X_df.values
    n, p = X.shape

    def _fit(y_vec, X_mat):
        beta = np.zeros(X_mat.shape[1])
        converged = False
        for _ in range(max_iter):
            eta = np.clip(X_mat @ beta, -30, 30)
            pi = 1 / (1 + np.exp(-eta))
            w = np.clip(pi * (1 - pi), 1e-10, None)
            xtwx = X_mat.T @ (X_mat * w[:, None])
            xtwx_inv = np.linalg.inv(xtwx)
            h = w * np.einsum("ij,jk,ik->i", X_mat, xtwx_inv, X_mat)
            u_star = X_mat.T @ (y_vec - pi + h * (0.5 - pi))
            delta = xtwx_inv @ u_star
            beta = beta + delta
            if np.max(np.abs(delta)) < tol:
                converged = True
                break
        eta = np.clip(X_mat @ beta, -30, 30)
        pi = 1 / (1 + np.exp(-eta))
        w = np.clip(pi * (1 - pi), 1e-10, None)
        xtwx = X_mat.T @ (X_mat * w[:, None])
        _, logdet = np.linalg.slogdet(xtwx)
        eps = 1e-12
        ll = np.sum(y_vec * np.log(np.clip(pi, eps, 1)) + (1 - y_vec) * np.log(np.clip(1 - pi, eps, 1)))
        ll_pen = ll + 0.5 * logdet
        se = np.sqrt(np.diag(np.linalg.inv(xtwx)))
        return beta, se, ll_pen, converged

    try:
        beta, se, llf, converged = _fit(y, X)
        beta0, _, llnull, _ = _fit(y, np.ones((n, 1)))
    except np.linalg.LinAlgError as e:
        print(f"Firth logit failed: {formula}\n{e}")
        return None

    return _FirthLogitResults(pd.Series(beta, index=cols), pd.Series(se, index=cols), llf, llnull, converged, n)


def run_threshold_analysis(df, outcome, predictor, covariates=None, min_events=3, min_nonevents=3, n_thresholds=50):
    """Compares a linear probability model, a standard logistic model, and a
    step/threshold logistic model (best cut-point by AIC over n_thresholds
    candidates) for a binary outcome."""
    covariates = covariates or []
    cols = [outcome, predictor] + covariates
    d = df.dropna(subset=cols).copy()
    d = d[d[outcome].isin([0, 1])].copy()
    if len(d) == 0:
        return None

    n_events = int(d[outcome].sum())
    n_nonevents = int((1 - d[outcome]).sum())
    if n_events < min_events or n_nonevents < min_nonevents:
        return {"outcome": outcome, "predictor": predictor, "n": len(d), "events": n_events,
                "nonevents": n_nonevents, "status": "too_few_events"}

    rhs = " + ".join([predictor] + covariates)
    m_linear = safe_ols(f"{outcome} ~ {rhs}", d)
    m_logit = safe_logit(f"{outcome} ~ {rhs}", d)

    thresholds = np.linspace(d[predictor].quantile(0.10), d[predictor].quantile(0.90), n_thresholds)
    best_thr_model, best_thr, best_aic = None, None, np.inf

    for thr in thresholds:
        d_tmp = d.copy()
        d_tmp["above_threshold"] = (d_tmp[predictor] >= thr).astype(int)
        if d_tmp["above_threshold"].sum() < 3 or (1 - d_tmp["above_threshold"]).sum() < 3:
            continue
        rhs_thr = "above_threshold" + ((" + " + " + ".join(covariates)) if covariates else "")
        # Firth (bias-reduced) logistic regression, since the step/threshold
        # model is prone to complete separation here (a binary
        # above_threshold split plus several covariates on a small, often
        # rare-event sample can wall off every remaining case). See
        # fit_logit_firth's docstring.
        m_thr = fit_logit_firth(f"{outcome} ~ {rhs_thr}", d_tmp)
        if m_thr is not None and m_thr.aic < best_aic:
            best_aic, best_thr_model, best_thr = m_thr.aic, m_thr, thr

    rows = []
    if m_linear is not None:
        rows.append({"outcome": outcome, "predictor": predictor, "model": "linear_probability",
                     "AIC": m_linear.aic, "BIC": m_linear.bic, "pseudo_R2": np.nan, "threshold": np.nan,
                     "n": len(d), "events": n_events, "nonevents": n_nonevents, "status": "ok"})
    if m_logit is not None:
        rows.append({"outcome": outcome, "predictor": predictor, "model": "logistic_sigmoid",
                     "AIC": m_logit.aic, "BIC": m_logit.bic, "pseudo_R2": m_logit.prsquared, "threshold": np.nan,
                     "n": len(d), "events": n_events, "nonevents": n_nonevents, "status": "ok"})
    if best_thr_model is not None:
        rows.append({"outcome": outcome, "predictor": predictor, "model": "step_threshold",
                     "AIC": best_thr_model.aic, "BIC": best_thr_model.bic, "pseudo_R2": best_thr_model.prsquared,
                     "threshold": best_thr, "n": len(d), "events": n_events, "nonevents": n_nonevents, "status": "ok"})

    return {"outcome": outcome, "predictor": predictor, "data": d, "linear_model": m_linear,
            "logistic_model": m_logit, "threshold_model": best_thr_model, "best_threshold": best_thr,
            "summary": pd.DataFrame(rows)}


def _empty_bootstrap_result():
    return {"threshold_z_boot_median": np.nan, "threshold_z_boot_mean": np.nan,
            "threshold_z_ci_low": np.nan, "threshold_z_ci_high": np.nan,
            "below_rate_ci_low": np.nan, "below_rate_ci_high": np.nan,
            "above_rate_ci_low": np.nan, "above_rate_ci_high": np.nan, "n_boot_valid": 0}


def _find_best_step_threshold(d, outcome, predictor_z, min_group_n=3):
    x = d[predictor_z].values
    y = d[outcome].values.astype(float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 6 or len(np.unique(y)) < 2:
        return np.nan

    candidate_thresholds = np.sort(np.unique(x))
    best_thr, best_aic, eps = np.nan, np.inf, 1e-8

    for thr in candidate_thresholds:
        below, above = x < thr, x >= thr
        if below.sum() < min_group_n or above.sum() < min_group_n:
            continue
        p_below = np.clip(y[below].mean(), eps, 1 - eps)
        p_above = np.clip(y[above].mean(), eps, 1 - eps)
        ll = (y[below].sum() * np.log(p_below) + (below.sum() - y[below].sum()) * np.log(1 - p_below)
              + y[above].sum() * np.log(p_above) + (above.sum() - y[above].sum()) * np.log(1 - p_above))
        aic = 2 * 2 - 2 * ll
        if aic < best_aic:
            best_aic, best_thr = aic, thr
    return best_thr


def _bootstrap_threshold_ci(d, outcome, predictor_z, n_boot=2000, ci=95, min_group_n=3, random_state=1):
    rng = np.random.default_rng(random_state)
    d = d[[outcome, predictor_z]].dropna().copy()
    if len(d) < 6 or d[outcome].nunique() < 2:
        return _empty_bootstrap_result()

    boot_thresholds, boot_below_rates, boot_above_rates = [], [], []
    for _ in range(n_boot):
        boot_idx = rng.choice(d.index.values, size=len(d), replace=True)
        b = d.loc[boot_idx].copy()
        if b[outcome].nunique() < 2:
            continue
        thr = _find_best_step_threshold(b, outcome=outcome, predictor_z=predictor_z, min_group_n=min_group_n)
        if not np.isfinite(thr):
            continue
        below, above = b[b[predictor_z] < thr], b[b[predictor_z] >= thr]
        if len(below) < min_group_n or len(above) < min_group_n:
            continue
        boot_thresholds.append(thr)
        boot_below_rates.append(below[outcome].mean())
        boot_above_rates.append(above[outcome].mean())

    if len(boot_thresholds) == 0:
        return _empty_bootstrap_result()

    alpha = (100 - ci) / 2
    return {"threshold_z_boot_median": np.median(boot_thresholds), "threshold_z_boot_mean": np.mean(boot_thresholds),
            "threshold_z_ci_low": np.percentile(boot_thresholds, alpha),
            "threshold_z_ci_high": np.percentile(boot_thresholds, 100 - alpha),
            "below_rate_ci_low": np.percentile(boot_below_rates, alpha),
            "below_rate_ci_high": np.percentile(boot_below_rates, 100 - alpha),
            "above_rate_ci_low": np.percentile(boot_above_rates, alpha),
            "above_rate_ci_high": np.percentile(boot_above_rates, 100 - alpha),
            "n_boot_valid": len(boot_thresholds)}


def extract_threshold_table(threshold_results, df, hva_baseline_sigma=None, bootstrap=True, n_boot=2000,
                            ci=95, min_group_n=3, random_state=1, use_bootstrap_median=True):
    rows = []
    for key, res in threshold_results.items():
        if res is None or "summary" not in res:
            continue
        outcome, predictor_z = res["outcome"], res["predictor"]
        predictor_raw = predictor_z.replace("_z", "")
        thr_z_original = res["best_threshold"]
        if thr_z_original is None or not np.isfinite(thr_z_original):
            continue

        d = res["data"].copy()
        boot = (_bootstrap_threshold_ci(d=d, outcome=outcome, predictor_z=predictor_z, n_boot=n_boot,
                                        ci=ci, min_group_n=min_group_n, random_state=random_state)
               if bootstrap else _empty_bootstrap_result())

        thr_z_boot_median = boot["threshold_z_boot_median"]
        thr_z_display = thr_z_boot_median if (use_bootstrap_median and np.isfinite(thr_z_boot_median)) else thr_z_original
        below, above = d[d[predictor_z] < thr_z_display], d[d[predictor_z] >= thr_z_display]

        raw_mean = raw_sd = threshold_raw_predictor = threshold_raw_predictor_original = np.nan
        threshold_raw_predictor_ci_low = threshold_raw_predictor_ci_high = np.nan
        if predictor_raw in df.columns:
            raw_mean, raw_sd = df[predictor_raw].mean(), df[predictor_raw].std(ddof=0)
            threshold_raw_predictor = raw_mean + thr_z_display * raw_sd
            threshold_raw_predictor_original = raw_mean + thr_z_original * raw_sd
            if np.isfinite(boot["threshold_z_ci_low"]) and np.isfinite(boot["threshold_z_ci_high"]):
                threshold_raw_predictor_ci_low = raw_mean + boot["threshold_z_ci_low"] * raw_sd
                threshold_raw_predictor_ci_high = raw_mean + boot["threshold_z_ci_high"] * raw_sd

        # threshold_raw_predictor above reverses the z-scoring using
        # Z_Change's OWN mean/SD, which (by construction, Z_Change =
        # (Value - Baseline_Value) / sigma, figure1.py) makes it a
        # baseline-population-SD-scaled change score. Multiplying it by
        # that same baseline sigma converts it to an actual CSF HVA
        # INCREASE FROM BASELINE in nmol/L -- distinct from the mean/SD of
        # absolute post-treatment HVA concentration ("Value"), which is on
        # a different scale and is not used here.
        threshold_HVA_Value = threshold_HVA_Value_original = np.nan
        threshold_HVA_Value_ci_low = threshold_HVA_Value_ci_high = np.nan
        if predictor_raw == "Z_Change" and hva_baseline_sigma is not None:
            threshold_HVA_Value = threshold_raw_predictor * hva_baseline_sigma
            threshold_HVA_Value_original = threshold_raw_predictor_original * hva_baseline_sigma
            if np.isfinite(threshold_raw_predictor_ci_low) and np.isfinite(threshold_raw_predictor_ci_high):
                threshold_HVA_Value_ci_low = threshold_raw_predictor_ci_low * hva_baseline_sigma
                threshold_HVA_Value_ci_high = threshold_raw_predictor_ci_high * hva_baseline_sigma

        smry = res["summary"]
        step_aic = smry.loc[smry["model"] == "step_threshold", "AIC"].values[0]
        logit_aic = smry.loc[smry["model"] == "logistic_sigmoid", "AIC"].values[0]
        linear_aic_vals = smry.loc[smry["model"] == "linear_probability", "AIC"].values
        linear_aic = linear_aic_vals[0] if len(linear_aic_vals) else np.nan

        rows.append({
            "outcome": outcome, "predictor_z": predictor_z, "predictor_raw": predictor_raw,
            "threshold_z": thr_z_display, "threshold_z_original": thr_z_original,
            "threshold_z_boot_median": boot["threshold_z_boot_median"], "threshold_z_boot_mean": boot["threshold_z_boot_mean"],
            "threshold_z_ci_low": boot["threshold_z_ci_low"], "threshold_z_ci_high": boot["threshold_z_ci_high"],
            "threshold_raw_predictor": threshold_raw_predictor, "threshold_raw_predictor_original": threshold_raw_predictor_original,
            "threshold_raw_predictor_ci_low": threshold_raw_predictor_ci_low, "threshold_raw_predictor_ci_high": threshold_raw_predictor_ci_high,
            "threshold_HVA_Value": threshold_HVA_Value, "threshold_HVA_Value_original": threshold_HVA_Value_original,
            "threshold_HVA_Value_ci_low": threshold_HVA_Value_ci_low, "threshold_HVA_Value_ci_high": threshold_HVA_Value_ci_high,
            "below_rate": below[outcome].mean(), "above_rate": above[outcome].mean(),
            "below_events": int(below[outcome].sum()), "below_n": len(below),
            "above_events": int(above[outcome].sum()), "above_n": len(above),
            "below_rate_ci_low": boot["below_rate_ci_low"], "below_rate_ci_high": boot["below_rate_ci_high"],
            "above_rate_ci_low": boot["above_rate_ci_low"], "above_rate_ci_high": boot["above_rate_ci_high"],
            "n_boot_valid": boot["n_boot_valid"], "AIC_step": step_aic, "AIC_logistic": logit_aic, "AIC_linear": linear_aic,
            "delta_AIC_step_vs_logistic": step_aic - logit_aic, "delta_AIC_step_vs_linear": step_aic - linear_aic,
        })

    return pd.DataFrame(rows).sort_values("delta_AIC_step_vs_logistic")


def run_threshold_model_table(df, save_path=None):
    """Supplementary table of the actual models (linear probability,
    continuous logistic, step-threshold) behind the delta-AIC values
    reported for OGC Resolution, Insomnia, and Dyskinesia. Covers the full
    6-combination cross grid (each outcome x both predictors), not just the
    3 headline outcome/predictor pairs, so the table can support (or
    qualify) a double-dissociation reading of the results (OGC associated
    with the HVA-change threshold specifically, Insomnia/Dyskinesia with
    the dose threshold specifically): each outcome's threshold effect is
    strongest with its own headline predictor, but off-diagonal
    combinations are not negligible, so the pattern is a gradient rather
    than an exclusive dissociation. Each outcome's headline predictor is
    listed first, matching the order of Panel 5's plotted panels.

    Covariate specs are Age-only vs. Full, matching the mediation control
    analyses' convention (see Supplementary Table 7) for consistency across
    the paper's supplementary tables. "Full" also includes
    Total_dose_decimal wherever the predictor is not itself dose-derived --
    the same rule as Panel 5 above (DCI_AM is collinear with
    Total_dose_decimal by construction; Z_Change is not, so adding it there
    tests whether an HVA-based threshold effect survives adjustment for
    delivered dose).

    Reuses run_threshold_analysis()'s own `summary` DataFrame -- pure
    aggregation plus a derived delta-AIC column, no new statistics."""
    headline_pairs = [
        ('OGC_Resolution', 'Z_Change'),
        ('OGC_Resolution', 'DCI_AM'),
        ('Insomnia_event', 'DCI_AM'),
        ('Insomnia_event', 'Z_Change'),
        ('Dyskinesia_event', 'DCI_AM'),
        ('Dyskinesia_event', 'Z_Change'),
    ]

    summaries = []
    for outcome, pred in headline_pairs:
        pred_z = pred + "_z"
        # Same adjusted-covariate construction as Panel 5 above (Age_z,
        # Sex_bin, Z_Baseline_z, + Vol_mm3_z unless the predictor IS Vol_mm3,
        # + Total_dose_decimal_z unless the predictor IS DCI_AM).
        adjusted_covs = ["Age_z", "Sex_bin", "Z_Baseline_z"]
        if pred != "Vol_mm3":
            adjusted_covs.append("Vol_mm3_z")
        if pred != "DCI_AM":
            adjusted_covs.append("Total_dose_decimal_z")
        adjusted_covs = [c for c in adjusted_covs if c in df.columns]

        for spec_label, covs in [("Age-only", ["Age_z"]), ("Full", adjusted_covs)]:
            res = run_threshold_analysis(df=df, outcome=outcome, predictor=pred_z, covariates=covs,
                                         min_events=3, min_nonevents=3)
            if res is None or "summary" not in res:
                continue
            summary = res["summary"].copy()
            summary["Covariates"] = spec_label
            summaries.append(summary)

    combined = pd.concat(summaries, ignore_index=True)
    combined["predictor"] = combined["predictor"].str.replace("_z", "", regex=False)

    # Per-row delta vs. the step/threshold model (the model this paper
    # emphasizes): AIC(this row's model) - AIC(step) -- POSITIVE when Step
    # fits better than this row's model. The step_threshold row's own delta
    # is NaN (self-comparison is meaningless), not 0 or a repeated
    # group constant -- each row gets its OWN value, not one number shared
    # across the whole (outcome, predictor, Covariates) group.
    delta_col = []
    for _, grp in combined.groupby(["outcome", "predictor", "Covariates"]):
        step_aic = grp.loc[grp["model"] == "step_threshold", "AIC"]
        step_aic_val = step_aic.values[0] if len(step_aic) else np.nan
        for idx, row in grp.iterrows():
            if row["model"] == "step_threshold" or not np.isfinite(step_aic_val):
                delta_col.append((idx, np.nan))
            else:
                delta_col.append((idx, row["AIC"] - step_aic_val))
    delta_series = pd.Series(dict(delta_col))
    combined["Delta_AIC_vs_step"] = combined.index.map(delta_series)
    # Grouping key for the rendered supplementary table (supplement_tables.py)
    # to draw a rule line after each (outcome, predictor, Covariates)
    # triplet of 3 model rows.
    combined["Group"] = combined["outcome"] + " | " + combined["predictor"] + " | " + combined["Covariates"]

    if save_path is not None:
        combined.to_csv(save_path, index=False)
    return combined


# =============================================================================
# PANEL 5 (OVERVIEW): SIDE-EFFECT PREVALENCE ACROSS THE COHORT
# OGC Resolution, Insomnia>3m, and Dyskinesia>6m* are each coded as a single
# ever/never flag in the clinical data, summarized here as cohort-wide
# proportions.
# =============================================================================

def plot_side_effects_overview_pub(
    df, specs, figsize=(10, 8), scale=1.8, bar_width=0.55, no_color='0.75',
    save_path=None, dpi=FIGURE_DPI,
):
    """One 100%-stacked bar per condition in `specs` (each a dict with
    'col', 'label', 'color') -- gray segment = fraction without the
    condition, that condition's own green shade = fraction with it.
    `specs`'s own 'color' entries are used verbatim (one is PRIMARY_COLOR,
    matching Figure 4's GMFM green exactly; the others are lighter/darker
    shades of it) so this panel visually ties back to the rest of Figure 4
    without implying these three conditions share one severity scale --
    "green vs. gray" here just means "condition present vs. absent," per
    condition, not a shared ordinal axis."""
    _set_pub_rcparams(scale)
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(specs))
    for i, spec in enumerate(specs):
        vals = df[spec['col']].dropna()
        n = len(vals)
        pct_yes = 100 * vals.mean()
        pct_no = 100 - pct_yes
        ax.bar(i, pct_no, width=bar_width, color=no_color, zorder=2)
        ax.bar(i, pct_yes, width=bar_width, bottom=pct_no, color=spec['color'], zorder=2)
        if pct_no > 6:
            ax.text(i, pct_no / 2, f'{pct_no:.0f}%', ha='center', va='center',
                    color='black', fontsize=12 * scale)
        if pct_yes > 6:
            ax.text(i, pct_no + pct_yes / 2, f'{pct_yes:.0f}%', ha='center', va='center',
                    color='white', fontsize=12 * scale, fontweight='bold')
        ax.text(i, 102, f'n={n}', ha='center', va='bottom', fontsize=11 * scale)

    ax.set_xticks(x)
    ax.set_xticklabels([s['label'] for s in specs])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel('% of patients')
    _apply_pub_style(ax, scale)
    ax.grid(False)

    # Horizontal legend centered above the axes (rather than off to the
    # right) keeps this panel's saved-PNG footprint the same shape as its
    # sibling panels, preserving column alignment in the Figure 4 composite.
    handles = [Patch(facecolor=no_color, label='No'), Patch(facecolor=PRIMARY_COLOR, label='Yes')]
    ax.legend(handles=handles, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_threshold_distribution(
    threshold_results, threshold_table, df, outcome, predictor_raw, use_hva_value=False,
    hva_raw_col="Value", figsize=(10, 4), scale=1.5, title=None, y_tick_label=None, x_label=None,
    event_color="darkred", nonevent_color="0.65", threshold_color="black", ci_color="0.85",
    ci_alpha=0.45, show_ci=True, threshold_unit="", save_path=None, dpi=FIGURE_DPI,
):
    key = f"{outcome}__{predictor_raw}"
    if key not in threshold_results:
        print(f"Missing result: {key}")
        return None
    res = threshold_results[key]
    if res is None or "data" not in res:
        print(f"No valid result for {key}")
        return None

    row_df = threshold_table[(threshold_table["outcome"] == outcome) & (threshold_table["predictor_raw"] == predictor_raw)]
    if row_df.empty:
        print(f"No threshold row for {outcome}, {predictor_raw}")
        return None

    row = row_df.iloc[0]
    d = res["data"].copy()

    if use_hva_value and predictor_raw == "Z_Change":
        xcol = hva_raw_col
        threshold_x, ci_low, ci_high = row["threshold_HVA_Value"], row["threshold_HVA_Value_ci_low"], row["threshold_HVA_Value_ci_high"]
    else:
        xcol = predictor_raw
        threshold_x, ci_low, ci_high = row["threshold_raw_predictor"], row["threshold_raw_predictor_ci_low"], row["threshold_raw_predictor_ci_high"]

    if xcol not in df.columns:
        print(f"{xcol} not found in df.")
        return None
    d[xcol] = df.loc[d.index, xcol]

    _set_pub_rcparams(scale)
    fig, ax = plt.subplots(figsize=figsize)

    if show_ci and np.isfinite(ci_low) and np.isfinite(ci_high):
        ax.axvspan(ci_low, ci_high, color=ci_color, alpha=ci_alpha, zorder=1)

    rng = np.random.default_rng(1)
    y = d[outcome].astype(float).values
    y_jitter = y + rng.normal(0, 0.035, size=len(y))
    colors = np.where(d[outcome].astype(int) == 1, event_color, nonevent_color)
    ax.scatter(d[xcol], y_jitter, c=colors, s=145 * scale, alpha=0.85, edgecolor="black", linewidth=0.4 * scale, zorder=3)
    ax.axvline(threshold_x, linestyle="--", linewidth=1.8 * scale, color=threshold_color, zorder=4)
    unit_str = f" {threshold_unit}" if threshold_unit else ""
    x_span = d[xcol].max() - d[xcol].min()
    ax.text(threshold_x + 0.015 * x_span, 0.55, f"Threshold = {threshold_x:.1f}{unit_str}",
           transform=ax.get_xaxis_transform(), va="center", ha="left", fontsize=11 * scale, color=threshold_color)

    ax.set_yticks([0, 1])
    if y_tick_label is not None:
        ax.set_yticklabels(y_tick_label)
    ax.set_ylim(-0.25, 1.25)
    ax.set_xlabel(x_label if x_label is not None else xcol)
    if title:
        ax.set_title(title)
    _apply_pub_style(ax, scale)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="0.9", linewidth=0.8)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return ax


# =============================================================================
# MAIN
# =============================================================================

def main():
    progress("Generating Figure 4 (GMFM/HVA mediation, LOOCV, mixed-effects model, threshold dynamics)...")
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    sns.set_context("talk")

    _require_files([SNC_VTA_CSV, OUTCOMES_CSV])

    # -------------------------------------------------------------------
    # LOAD + MERGE
    # -------------------------------------------------------------------
    # figure2_snc_vta_dataset.csv ships with the anonymized 'Subject_ID'
    # column name; renamed to 'Subject' here to match this script's own
    # merge keys below.
    df_nt = pd.read_csv(SNC_VTA_CSV).rename(columns={'Subject_ID': 'Subject'})
    df_outc = pd.read_csv(OUTCOMES_CSV)
    # Strips the site-code hyphen (e.g. "SITE-001" -> "SITE001") to match
    # figure1.py/figure2.py's own hyphen-free Subject convention; a no-op
    # on already-anonymized IDs, which carry no hyphen.
    df_outc['Subject ID'] = df_outc['Subject ID'].str.replace('-', '', regex=False)
    df_outc['Group'] = 'GMFM'

    print(f"Imaging/dose cohort (Fig2 output): n={df_nt['Subject'].nunique()}")
    print(f"Enrolled subjects with clinical outcomes data: n={df_outc['Subject ID'].nunique()}")

    # -------------------------------------------------------------------
    # PANEL 1: GMFM + HVA TRAJECTORY OVERLAY
    # -------------------------------------------------------------------
    progress("Building Panel 1: GMFM + HVA trajectory overlay...")
    print("\n" + "=" * 80)
    print("PANEL 1: GMFM + HVA trajectory overlay")
    print("=" * 80)

    df_long = pd.melt(df_outc, id_vars=['Subject ID', 'Group'], value_vars=['GMFM_BL', 'GMFM_12m', 'GMFM_24m'],
                      var_name='Timepoint', value_name='Value')
    visit_map = {'GMFM_BL': 0, 'GMFM_12m': 1, 'GMFM_24m': 2}
    df_long['Visit_num'] = df_long['Timepoint'].map(visit_map)

    # Overlay: GMFM (raw score) + CSF HVA (raw concentration, nmol/L --
    # same unit as figure1.py), shared real-month x-axis including the
    # Month 3 visit -- motivates Panel 2's mediation result by showing
    # GMFM continuing to rise after HVA plateaus post-Month 6-12.
    gmfm_month_map = {'GMFM_BL': 0, 'GMFM_12m': 12, 'GMFM_24m': 24}
    df_long_months = df_long.copy()
    df_long_months['Month'] = df_long_months['Timepoint'].map(gmfm_month_map)
    hva_visit_df = load_hva_by_visit_local()

    # No title baked in here: figure4_composite.py applies all panel
    # headings uniformly (same bold font/size across all 9 panels), which a
    # title rendered at this script's own per-panel `scale` could not
    # guarantee.
    plot_gmfm_hva_overlay_pub(
        df_long_months, hva_visit_df, gmfm_value_col="Value", gmfm_subject_col="Subject ID",
        gmfm_month_col="Month", hva_value_col="Value", figsize=(20, 20), scale=4,
        save_path=os.path.join(FIGURE_DIR, 'panel1_gmfm_hva_trajectory.png'),
    )
    print("Saved GMFM + HVA trajectory overlay panel.")

    # Baseline-relative Z-scoring, same convention as Fig1's HVA Z_Change
    baseline_stats = (df_long[df_long['Timepoint'] == 'GMFM_BL'].groupby(['Group'])['Value']
                      .agg(['mean', 'std']).rename(columns={'mean': 'mu', 'std': 'sigma'}).reset_index())
    df_bilat = df_long.merge(baseline_stats, on=['Group'], how='left')
    df_bilat['Z_Value'] = (df_bilat['Value'] - df_bilat['mu']) / df_bilat['sigma']
    z_baseline = (df_bilat[df_bilat['Timepoint'] == 'GMFM_BL'][['Subject ID', 'Group', 'Z_Value']]
                 .rename(columns={'Z_Value': 'Z_Baseline'}))
    df_bilat = df_bilat.merge(z_baseline, on=['Subject ID', 'Group'], how='left')
    df_bilat['Z_GMFM_Change'] = df_bilat['Z_Value'] - df_bilat['Z_Baseline']

    # Mean of 12mo + 24mo Z-change per subject (mirrors Fig1/Fig2's mean-of-follow-up convention)
    df_mean_gmfm = df_bilat[df_bilat['Timepoint'] != 'GMFM_BL']
    df_mean_gmfm = df_mean_gmfm.groupby('Subject ID').mean(numeric_only=True).reset_index()
    df_mean_gmfm = df_mean_gmfm[['Subject ID', 'Z_GMFM_Change']]

    # -------------------------------------------------------------------
    # BUILD THE TWO ANALYSIS COHORTS
    # -------------------------------------------------------------------
    df = df_nt.merge(df_outc, left_on='Subject', right_on='Subject ID')
    df = df.merge(df_mean_gmfm, left_on='Subject', right_on='Subject ID', suffixes=('', '_gmfm'))

    # DCI_AM = DCI_AM_effdose_reached, figure2.py's "dose reaching the
    # structure" effective-dose definition.
    df['DCI_AM'] = df[DCI_AM_COLUMN]
    df['Vol_mm3'] = df['Volume (mm3)']

    df_se = df.copy()   # broad cohort: everyone with imaging/dose data, regardless of GMFM completeness
    df_gmfm = df[~df['Z_GMFM_Change'].isna()].copy()   # GMFM-scored subset

    # Secondary outcome derivations (side effects / milestones), on the broad cohort
    df_se["Sit_change_24M"] = df_se["Sit>30sec_24M"] - df_se["Sit>30sec_BL"]
    df_se["Sit_change_12M"] = df_se["Sit>30sec_12M"] - df_se["Sit>30sec_BL"]
    df_se["Diarrhea_change"] = df_se["Diarrhea"] - df_se["Diarrhea_BL"]
    df_se['Dyskinesia_event'] = df_se['Dyskinesia>6m*']
    df_se["Insomnia_event"] = df_se["Insomnia>3m"]

    # Raw (nmol/L) CSF HVA increase-from-baseline, for the OGC Resolution
    # threshold panel below -- Z_Change = (Value - Baseline_Value) / sigma
    # by construction (figure1.py), so multiplying back by that same
    # baseline-population sigma recovers an actual nmol/L change. This is
    # distinct from absolute post-treatment HVA concentration ("Value");
    # see extract_threshold_table for the corresponding threshold
    # conversion.
    hva_baseline_sigma = get_hva_baseline_sigma()
    df_se['HVA_Change_nmol'] = df_se['Z_Change'] * hva_baseline_sigma

    print(f"Broad cohort (imaging + dose data, any GMFM completeness): n={len(df_se)}")
    print(f"GMFM-scored cohort (non-missing Z_GMFM_Change): n={len(df_gmfm)}")

    # 'Subject ID'/'Subject ID_gmfm' are exact duplicates of 'Subject' (the
    # same subject identifier, merged in separately from the outcomes and
    # GMFM tables); keep a single identifier column.
    (df_gmfm.drop(columns=['Subject ID', 'Subject ID_gmfm'])
            .rename(columns={'Subject': 'Subject_ID'})
            .to_csv(GMFM_COHORT_CSV, index=False))
    (df_se.drop(columns=['Subject ID', 'Subject ID_gmfm'])
          .rename(columns={'Subject': 'Subject_ID'})
          .to_csv(BROAD_COHORT_CSV, index=False))
    print(f"Saved: {GMFM_COHORT_CSV}")
    print(f"Saved: {BROAD_COHORT_CSV}")

    # Side-effect prevalence overview (cohort-wide proportions of OGC
    # Resolution, Insomnia, and Dyskinesia; see plot_side_effects_overview_pub's docstring).
    plot_side_effects_overview_pub(
        df_se,
        specs=[
            dict(col='OGC_Resolution', label='OGC\nResolution', color='#0b3d0b'),
            dict(col='Insomnia_event', label='Insomnia', color=PRIMARY_COLOR),
            dict(col='Dyskinesia_event', label='Dyskinesia', color='#4caf50'),
        ],
        figsize=(20, 20), scale=4,
        save_path=os.path.join(FIGURE_DIR, 'panel_side_effects_overview.png'),
    )
    print("Saved side-effect prevalence overview panel.")

    # -------------------------------------------------------------------
    # PANEL 2: MEDIATION MODEL (Effective Dose -> HVA Change -> GMFM Change)
    # -------------------------------------------------------------------
    progress("Building Panel 2: Mediation model (DCI_AM -> Z_Change -> Z_GMFM_Change)...")
    print("\n" + "=" * 80)
    print("PANEL 2: Mediation model (DCI_AM -> Z_Change -> Z_GMFM_Change)")
    print("=" * 80)

    mediation_covar = ['Age', 'Sex_bin', 'Z_Baseline', 'Volume (mm3)']
    med = pg.mediation_analysis(
        data=standardize_for_mediation(df_gmfm, ['DCI_AM', 'Z_Change', 'Z_GMFM_Change'] + mediation_covar),
        x='DCI_AM', m='Z_Change', y='Z_GMFM_Change',
        covar=mediation_covar, n_boot=5000, seed=42,
    )
    print(med)

    ab, p_ab = plot_mediation_from_pg(
        med, x_label="Effective\nDose", m_label="HVA\nChange", y_label="GMFM\nChange",
        decimals=2, figsize=(20, 20), scale_multiplier=1.3,
        save_path=os.path.join(FIGURE_DIR, 'panel2_mediation_dose_hva_gmfm.png'),
    )
    print(f"Indirect effect (a*b) = {ab:.4f}, p = {p_ab:.4f}")

    # -------------------------------------------------------------------
    # PANEL 3: INDEPENDENT SITTING AT 24 MONTHS
    # -------------------------------------------------------------------
    progress("Building Panel 3: Independent sitting at 24 months...")
    print("\n" + "=" * 80)
    print("PANEL 3: Independent sitting at 24 months")
    print("=" * 80)

    sitting_covariates = ["DCI_AM", "Age", "Sex_bin", "Z_Baseline", "Vol_mm3"]
    obs, m_sit = plot_observed_probability_bins(
        df=df_se, outcome="Sit_change_24M", predictor="Z_Change", covariates=sitting_covariates,
        n_bins=3, figsize=(20, 20), scale=4, predictor_label="ΔCSF HVA",
        save_path=os.path.join(FIGURE_DIR, 'panel3_sitting_24m_logistic.png'),
    )
    print(m_sit.summary())

    # Same panel, 12-month independent-sitting outcome (Sit_change_12M,
    # already derived above alongside Sit_change_24M) -- same model spec,
    # covariates, and style, just the earlier milestone.
    obs_12m, m_sit_12m = plot_observed_probability_bins(
        df=df_se, outcome="Sit_change_12M", predictor="Z_Change", covariates=sitting_covariates,
        n_bins=3, figsize=(20, 20), scale=4, predictor_label="ΔCSF HVA",
        save_path=os.path.join(FIGURE_DIR, 'panel3_sitting_12m_logistic.png'),
    )
    print(m_sit_12m.summary())

    # -------------------------------------------------------------------
    # PANEL 4: LOOCV PREDICTION OF GMFM CHANGE
    # -------------------------------------------------------------------
    progress("Building Panel 4: LOOCV prediction of GMFM change...")
    print("\n" + "=" * 80)
    print("PANEL 4: LOOCV -- Actual vs. Predicted GMFM Change")
    print("=" * 80)

    loocv_predictors = ["Z_Change", "Z_Baseline", "Sex_bin"]  # see module docstring
    r_spearman, p_spearman, r_pearson, p_pearson, r2, rmse = loocv_model(
        df_gmfm, loocv_predictors, target="Z_GMFM_Change",
        save_path=os.path.join(FIGURE_DIR, 'panel4_loocv_gmfm_change.png'),
    )
    print(f"Predictors: {loocv_predictors}")
    print(f"Spearman rho={r_spearman:.3f}, p={p_spearman:.4f} | Pearson r={r_pearson:.3f}, p={p_pearson:.4f} "
          f"| R2={r2:.3f} | RMSE={rmse:.3f}")

    # Comparison table: delivery-based vs. biochemical-restoration-based vs.
    # combined models -- substantiates the "Dopaminergic restoration
    # predicts individual clinical response" paragraph's claim that adding
    # effective dose to the biochemical model does not improve performance.
    print("\n--- LOOCV model comparison (delivery vs. biochemical vs. combined) ---")
    loocv_comparison = run_loocv_model_comparison(
        df_gmfm, target="Z_GMFM_Change",
        save_path=os.path.join(PROCESSED_DIR, 'figure4_loocv_model_comparison.csv'),
    )
    print(loocv_comparison.to_string(index=False))
    print(f"Saved: {os.path.join(PROCESSED_DIR, 'figure4_loocv_model_comparison.csv')}")

    # -------------------------------------------------------------------
    # PANEL 4B: MIXED-EFFECTS MODEL -- HVA(6mo) -> GMFM CHANGE
    # (12mo + 24mo stacked)
    # -------------------------------------------------------------------
    progress("Building Panel 4B: Mixed-effects model of HVA(6mo) -> GMFM change...")
    print("\n" + "=" * 80)
    print("PANEL 4B: Mixed-effects model -- HVA(6mo) -> GMFM change (12mo+24mo stacked)")
    print("=" * 80)

    hva6 = load_hva_by_visit_local()
    hva6 = hva6[hva6['Month'] == 6][['Subject', 'Z_Change']].rename(columns={'Z_Change': 'HVA6'})

    mixed_covar = ['Age', 'Sex_bin', 'Z_Baseline', 'Vol_mm3', 'DCI_AM']
    df_gmfm_long = df_bilat[df_bilat['Timepoint'] != 'GMFM_BL'][['Subject ID', 'Timepoint', 'Z_GMFM_Change']].copy()
    df_gmfm_long['Time24'] = (df_gmfm_long['Timepoint'] == 'GMFM_24m').astype(int)
    df_gmfm_long = df_gmfm_long.merge(
        df[['Subject', 'Subject ID'] + mixed_covar].drop_duplicates('Subject ID'),
        on='Subject ID', how='inner',
    )
    df_gmfm_long = df_gmfm_long.merge(hva6, on='Subject', how='inner')
    df_gmfm_long = df_gmfm_long.dropna(subset=['Z_GMFM_Change', 'HVA6', 'Time24'] + mixed_covar)
    print(f"n_obs={len(df_gmfm_long)}, n_subjects={df_gmfm_long['Subject'].nunique()}")

    mixed_result = fit_hva6_mixed_model(df_gmfm_long, covariates=mixed_covar)
    print(mixed_result.summary())

    plot_mixed_model_hva6_gmfm(
        df_gmfm_long, mixed_result, covariates=mixed_covar,
        figsize=(20, 20), scale=4,
        save_path=os.path.join(FIGURE_DIR, 'panel4b_mixedmodel_hva6_gmfm.png'),
    )
    print("Saved mixed-effects HVA(6mo)->GMFM panel.")

    # -------------------------------------------------------------------
    # PANEL 5: THRESHOLD DYNAMICS (OGC Resolution, Insomnia, Dyskinesia)
    # -------------------------------------------------------------------
    progress("Building Panel 5: Threshold dynamics (OGC Resolution, Insomnia, Dyskinesia)...")
    print("\n" + "=" * 80)
    print("PANEL 5: Threshold dynamics")
    print("=" * 80)

    threshold_outcomes = ['OGC_Resolution', 'Insomnia_event', 'Dyskinesia_event']
    candidate_predictors = ["DCI_AM", "Z_Change"]
    # base_covariates includes Vol_mm3 (so Vol_mm3_z is created and
    # available below as an adjustment covariate) and Total_dose_decimal,
    # which is added to the covariate list for every predictor except
    # DCI_AM itself: DCI_AM (effective dose) = Total_dose_decimal x
    # (overlap% x nucleus volume / Vd) x scale, so adding Total_dose_decimal
    # alongside DCI_AM as predictor is near-circular (highly collinear by
    # construction). Z_Change (HVA change) is not dose-derived, so
    # Total_dose_decimal is a legitimate independent covariate there, and
    # including it tests whether an HVA-based threshold effect (e.g. OGC
    # Resolution's) survives adjustment for delivered dose.
    base_covariates = ["Age", "Sex_bin", "Z_Baseline", "Total_dose_decimal", "Vol_mm3"]

    for col in candidate_predictors + base_covariates:
        if col in df_se.columns:
            zscore_col(df_se, col)

    threshold_results = {}
    for outcome in threshold_outcomes:
        for pred in candidate_predictors:
            pred_z = pred + "_z"
            covs = ["Age_z", "Sex_bin", "Z_Baseline_z"]
            # Avoid duplicating Vol_mm3 as both predictor and covariate, in
            # case candidate_predictors is ever extended to include it.
            if pred != "Vol_mm3":
                covs.append("Vol_mm3_z")
            # See base_covariates comment above: Total_dose_decimal is added
            # for every predictor except DCI_AM itself (collinear with it).
            if pred != "DCI_AM":
                covs.append("Total_dose_decimal_z")
            covs = [c for c in covs if c in df_se.columns]
            res = run_threshold_analysis(df=df_se, outcome=outcome, predictor=pred_z, covariates=covs,
                                         min_events=3, min_nonevents=3)
            threshold_results[f"{outcome}__{pred}"] = res

    threshold_table = extract_threshold_table(
        threshold_results=threshold_results, df=df_se, hva_baseline_sigma=hva_baseline_sigma,
        bootstrap=True, n_boot=2000, ci=95, min_group_n=3, random_state=1, use_bootstrap_median=True,
    )
    print(threshold_table[['outcome', 'predictor_raw', 'threshold_z', 'threshold_raw_predictor',
                           'delta_AIC_step_vs_logistic', 'n_boot_valid']].to_string(index=False))
    threshold_table.to_csv(THRESHOLD_TABLE_CSV, index=False)
    print(f"Saved: {THRESHOLD_TABLE_CSV}")

    # Supplementary: the actual models (linear/logistic/step, unadjusted +
    # adjusted) behind the delta-AIC values reported in the manuscript text.
    print("\n--- Supplementary: models behind reported delta-AIC (unadjusted + adjusted) ---")
    threshold_model_csv = os.path.join(PROCESSED_DIR, 'figure4_threshold_model_comparison.csv')
    threshold_model_table = run_threshold_model_table(df_se, save_path=threshold_model_csv)
    print(threshold_model_table[['outcome', 'predictor', 'Covariates', 'model', 'AIC', 'BIC', 'pseudo_R2',
                                 'n', 'events', 'nonevents', 'Delta_AIC_vs_step']].to_string(index=False))
    print(f"Saved: {threshold_model_csv}")

    # event_color per outcome matches plot_side_effects_overview_pub's own
    # per-symptom hues above, so a given symptom reads as the same color
    # across the prevalence bar chart and its threshold-dynamics panel.
    # hva_raw_col points at HVA_Change_nmol (a raw nmol/L increase from
    # baseline), NOT absolute post-treatment "Value" -- the step/logistic/
    # linear models above were fit on Z_Change (a change-from-baseline
    # score), so the scatter's x-axis must show the same quantity the
    # model actually used. See extract_threshold_table for the threshold
    # conversion.
    plot_threshold_distribution(
        threshold_results=threshold_results, threshold_table=threshold_table, df=df_se,
        outcome="OGC_Resolution", predictor_raw="Z_Change", use_hva_value=True, hva_raw_col="HVA_Change_nmol",
        event_color='#0b3d0b', figsize=(18, 11.3), scale=4.2,
        y_tick_label=["No", "Yes"], x_label="ΔCSF HVA (nmol/L)", threshold_unit="nmol/l",
        save_path=os.path.join(FIGURE_DIR, 'panel5a_threshold_ogc_resolution.png'),
    )
    plot_threshold_distribution(
        threshold_results=threshold_results, threshold_table=threshold_table, df=df_se,
        outcome="Insomnia_event", predictor_raw="DCI_AM", use_hva_value=False, hva_raw_col="Value",
        event_color=PRIMARY_COLOR, figsize=(18, 11.3), scale=4.2,
        y_tick_label=["No", "Yes"], x_label="Effective Dose - Dopamine System",
        save_path=os.path.join(FIGURE_DIR, 'panel5b_threshold_insomnia.png'),
    )
    plot_threshold_distribution(
        threshold_results=threshold_results, threshold_table=threshold_table, df=df_se,
        outcome="Dyskinesia_event", predictor_raw="DCI_AM", use_hva_value=False, hva_raw_col="Value",
        event_color='#4caf50', figsize=(18, 11.3), scale=4.2,
        y_tick_label=["No", "Yes"], x_label="Effective Dose - Dopamine System",
        save_path=os.path.join(FIGURE_DIR, 'panel5c_threshold_dyskinesia.png'),
    )
    print("Saved threshold-dynamics panels for OGC Resolution, Insomnia, Dyskinesia.")

    print(f"\nFigures saved to: {FIGURE_DIR}")

    progress(f"Done. Figures saved to {FIGURE_DIR}, processed data saved to {PROCESSED_DIR}.")


if __name__ == '__main__':
    main()
