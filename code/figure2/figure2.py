"""
figure2.py

Figure 2 -- infusion/dose overlap with SNc and VTA vs. change in CSF HVA,
a sensitivity analysis across the other atlas-defined midbrain/basal-ganglia
nuclei, the combined dopaminergic-system index (DCI_AM), and the isobole/
dose-surface analysis (`run_isobole_analysis` -- Figure 2 panels f-h: what
SNc/VTA combination is needed at a given dose to reach a given probability
of response, with its own explanatory figure and cross-validation, plus
the isobole sensitivity grids, Supplementary Figure 3), and the age-split
effective-dose plots (`plot_age_moderation` -- Supplementary Figure 2).

METHODS
-------
1. Covariate adjustment throughout uses partial correlation via
   Frisch-Waugh-Lovell: both the predictor and outcome are residualized on
   the covariates and the residuals are correlated. This is the same
   partial-correlation convention used throughout Figure 3.

2. Every correlation in this script is computed under 3 predictor
   definitions:
     - `vol_overlap`     : Vol_overlap_perc alone (no dose weighting)
     - `effdose_reached` : Total_dose_decimal x ((Vol_overlap_perc/100) x
                            NucleusVolume) / SubjectVd x VOL_WEIGHTED_DOSE_SCALE
                            [PRIMARY] -- dose reaching the structure,
                            accounting for what fraction of the infusion
                            volume the nucleus's own overlap represents;
                            VOL_WEIGHTED_DOSE_SCALE rescales the result to
                            an order-1 value for readable modeling/plotting.
     - `effdose_conc`    : Vol_overlap_perc x Conc_decimal  [robustness]
   `effdose_reached` is the primary dose-weighting construct: it is a
   literal estimate of dose delivered to the target structure, computed by
   scaling the fraction of the infused volume that overlapped the nucleus
   by the subject's total administered dose. Full figures (scatter +
   covariate-adjusted scatter) are generated only for the primary
   predictor; `effdose_conc`, a concentration-weighted alternative, is
   reported as a robustness/sensitivity table entry (see
   `figure2_predictor_sensitivity.csv`).

3. The "other nuclei" sensitivity bar chart shows partial correlation r
   (signed, comparable across nuclei) colored by partial-correlation
   significance.

4. DCI_AM (the combined dopaminergic-system index) is the arithmetic mean
   of the SNc and VTA predictor values, computed once per predictor
   variant.

DEPENDENCY ON FIGURE 1
-----------------------
This script reads `data/processed/figure1_dataset.csv`, produced by
`figure1.py` -- run that script first. That CSV is the single source of
truth for the SNc/VTA/DCI_AM component (the same baseline-Z-scored,
Pauli2017-restricted dataset used in Figure 1); the raw inputs are
independently reloaded only for the "other nuclei" sensitivity component,
which needs atlas labels (GPi, RN, STN, DR, SNr) that Fig1's
Pauli2017-only dataset doesn't carry.

INPUTS
------
    data/processed/figure1_dataset.csv           (from figure1.py)
    data/raw/Vol_overlaps_MNI.csv
    data/raw/Vol_distribution_MNI.csv
    data/raw/AADC_Vector_Dosing.xlsx
    data/raw/AADC_NT.xlsx

OUTPUTS
-------
    figures/figure2/*.png
    figures/supplementary/suppfig3_isobole_sensitivity_grid_*.png
    data/processed/figure2_snc_vta_dataset.csv         (per-subject, all 3
                                                          predictor variants)
    data/processed/figure2_other_nuclei_dataset.csv    (per-subject x nucleus)
    data/processed/figure2_predictor_sensitivity.csv   (robustness table:
                                                          every component x
                                                          predictor variant)
    data/processed/figure2_isobole_loocv_comparison.csv
"""

import os
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
FIGURE_DIR = os.path.join(REPO_ROOT, 'figures', 'figure2')
SUPPLEMENTARY_DIR = os.path.join(REPO_ROOT, 'figures', 'supplementary')

FIG1_CSV = os.path.join(PROCESSED_DIR, 'figure1_dataset.csv')
VOL_OVERLAP_CSV = os.path.join(RAW_DIR, 'Vol_overlaps_MNI.csv')
VD_CSV = os.path.join(RAW_DIR, 'Vol_distribution_MNI.csv')
DOSING_XLSX = os.path.join(RAW_DIR, 'AADC_Vector_Dosing.xlsx')
NT_XLSX = os.path.join(RAW_DIR, 'AADC_NT.xlsx')

SNC_VTA_CSV = os.path.join(PROCESSED_DIR, 'figure2_snc_vta_dataset.csv')
OTHER_NUCLEI_CSV = os.path.join(PROCESSED_DIR, 'figure2_other_nuclei_dataset.csv')
SENSITIVITY_CSV = os.path.join(PROCESSED_DIR, 'figure2_predictor_sensitivity.csv')
ISOBOLE_LOOCV_CSV = os.path.join(PROCESSED_DIR, 'figure2_isobole_loocv_comparison.csv')

# Primary isobole parameters, matching the manuscript Methods exactly: HVA
# change binarized at the 60th percentile, a 50% predicted-probability
# contour, second-degree (quadratic) SNc/VTA polynomial terms, faceted by
# total-vector-dose PERCENTILE (not by discrete concentration cohort).
PRIMARY_ISO_PERCENTILE = 60.0
PRIMARY_ISO_PROBABILITY = 0.5
PRIMARY_ISO_DOSE_LEVELS = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
PRIMARY_ISO_DEGREE = 2

# Sensitivity grid: top row varies percentile at fixed probability=0.5;
# bottom row varies probability at fixed percentile=60th.
ISO_SENSITIVITY_GRID = [
    [(50.0, 0.50), (60.0, 0.50), (70.0, 0.50)],
    [(60.0, 0.50), (60.0, 0.55), (60.0, 0.60)],
]

OUTCOME = 'Z_Change'
OUTCOME_LABEL = 'ΔCSF HVA (Z)'
COVARIATES = ['Sex_bin', 'Z_Baseline', 'Age', 'Volume (mm3)']
ALPHA = 0.05

DOSE_SCALE = 1e13          # matches figure1.py -- raw dose/conc rescaled to order-1
VOL_WEIGHTED_DOSE_SCALE = 1e4   # scaling factor in the "dose reaching structure" formula

# Atlas-defined absolute nucleus volumes (mm3), used only by the
# dose-reaching-structure predictor variant (Pauli et al. 2017 for
# SNc/VTA/SNr, Edlow et al. 2012 for DR, DISTAL atlas for GPi/RN/STN).
NUCLEUS_VOLUMES = {
    'VTA': 28.875, 'SNc': 237.5, 'GPi': 770.125, 'RN': 574.375,
    'STN': 246.5, 'DR': 342.625, 'SNr': 526.25,
}

# Predictor variants applied uniformly to every component below.
# key -> (display label, is_primary)
# `effdose_reached` is primary; `effdose_conc` is a concentration-based
# robustness/control check. See the module docstring (METHODS, item 2).
PREDICTOR_VARIANTS = {
    'vol_overlap':     ('Volume Overlap (%, no dose weighting)', False),
    'effdose_reached': ('Effective Dose (Volume Overlap x Dose / Vd)', True),
    'effdose_conc':    ('Effective Dose (Volume Overlap x Concentration)', False),
}
PRIMARY_VARIANT = next(k for k, (_, is_p) in PREDICTOR_VARIANTS.items() if is_p)

# Short, single-line axis-label text for figures -- the fully descriptive
# PREDICTOR_VARIANTS labels above stay in the sensitivity table/console
# output, where length isn't a constraint; on-figure axis text needs to stay
# compact enough to fit one line at publication font sizes.
AXIS_LABEL_SHORT = {
    'vol_overlap':     'Volume Overlap',
    'effdose_reached': 'Effective Dose',
    'effdose_conc':    'Effective Dose (conc.)',
}

PRIMARY_COLOR = '#ffc800'
FIGURE_DPI = 300

# Console output is verbose by default (every computed statistic, printed
# as this script runs) -- pass --verbose/-v to see it. Without that flag,
# only short progress messages are shown.
VERBOSE = '--verbose' in sys.argv or '-v' in sys.argv
_real_print = print


def print(*args, **kwargs):
    if VERBOSE:
        _real_print(*args, **kwargs)


def progress(msg):
    _real_print(msg)


# =============================================================================
# STATS HELPERS
# (re-implemented rather than imported from figure3.py, so each figure's
# script stays runnable standalone)
# =============================================================================

def partial_correlation(x, y, covariates_df, method='spearman'):
    """
    Partial correlation of x with y controlling for covariates_df, via
    Frisch-Waugh-Lovell: residualize both x and y on [intercept, covariates],
    then correlate the residuals. method='spearman' rank-transforms x, y, and
    each covariate independently before residualizing (matching pingouin's
    partial_corr).

    Returns (r, p, n).
    """
    data = pd.concat([x.rename('x'), y.rename('y'), covariates_df], axis=1).dropna()
    n = len(data)
    if n < 5:
        return np.nan, np.nan, n

    xv = data['x'].to_numpy(dtype=float)
    yv = data['y'].to_numpy(dtype=float)
    Z_raw = data[covariates_df.columns].to_numpy(dtype=float)

    if method == 'spearman':
        xv = pd.Series(xv).rank().to_numpy()
        yv = pd.Series(yv).rank().to_numpy()
        Z_raw = pd.DataFrame(Z_raw).rank(axis=0).to_numpy()

    Z = np.column_stack([np.ones(n), Z_raw])
    Q, _ = np.linalg.qr(Z)

    def resid(v):
        v = v.reshape(-1, 1)
        return (v - Q @ (Q.T @ v)).ravel()

    x_resid = resid(xv)
    y_resid = resid(yv)

    r = np.corrcoef(x_resid, y_resid)[0, 1]
    k = Z.shape[1]              # intercept + covariates
    df_resid = n - k - 1        # minus 1 more for the x term itself
    if df_resid <= 0 or not np.isfinite(r) or abs(r) >= 1:
        return r, np.nan, n
    t = r * np.sqrt(df_resid / (1 - r ** 2))
    p = 2 * stats.t.sf(np.abs(t), df=df_resid)
    return float(r), float(p), n


def residualize_series(series, covariates_df, method='spearman'):
    """Residualize a single series on [intercept, covariates] for plotting
    an adjusted scatter (same convention as partial_correlation above)."""
    data = pd.concat([series.rename('v'), covariates_df], axis=1).dropna()
    v = data['v'].to_numpy(dtype=float)
    Z_raw = data[covariates_df.columns].to_numpy(dtype=float)
    if method == 'spearman':
        v = pd.Series(v).rank().to_numpy()
        Z_raw = pd.DataFrame(Z_raw).rank(axis=0).to_numpy()
    Z = np.column_stack([np.ones(len(v)), Z_raw])
    Q, _ = np.linalg.qr(Z)
    resid = v - Q @ (Q.T @ v)
    return pd.Series(resid, index=data.index)


def simple_correlation(
    df1, df2, figsize=(12, 12), scatter_color='darkred', line_color='black',
    point_size=60, alpha=0.75, x_label=None, y_label=None,
    textbox_position='top_right', show_ci=True,
    display_method='spearman', override_r=None, override_p=None,
    save_path=None, dpi=FIGURE_DPI,
):
    """
    Correlation scatter (poster context, font_scale=1.5). `display_method`
    selects whether the textbox reports Pearson or Spearman;
    `override_r`/`override_p` force the displayed numbers to match a
    statistic computed elsewhere (e.g. a partial correlation on
    residualized data, where a plain pearsonr/spearmanr on the plotted
    values would not reproduce it).
    """
    sns.set_context("poster", font_scale=1.5)
    mask = ~(df1.isna() | df2.isna())
    x, y = df1[mask], df2[mask]
    if len(x) < 2:
        raise ValueError("Need at least 2 non-NaN paired observations.")

    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)

    if override_r is not None and override_p is not None:
        disp_r, disp_p = override_r, override_p
    elif display_method == 'pearson':
        disp_r, disp_p = pearson_r, pearson_p
    else:
        disp_r, disp_p = spearman_r, spearman_p
    disp_symbol = 'r' if display_method == 'pearson' else 'ρ'

    text_x, ha = (0.02, 'left') if textbox_position == 'bottom_left' else (0.98, 'right')

    fig = plt.figure(figsize=figsize)
    ax = sns.regplot(
        x=x, y=y, ci=95 if show_ci else None, seed=42,
        scatter_kws={'s': point_size, 'alpha': alpha, 'color': scatter_color},
        line_kws={'linewidth': 3, 'color': line_color}
    )
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.text(
    text_x, 0.05,
    f"{disp_symbol} = {disp_r:.2f}\np = {disp_p:.3f}",
    transform=ax.transAxes,
    va='bottom',
    ha=ha,
    fontsize=35,
    fontweight='bold'
)

    # Axis labels are kept short (see AXIS_LABEL_SHORT) so they fit on one
    # line at the poster context's default label size (36pt at
    # font_scale=1.5) -- no multi-line wrapping.
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return {'pearson_r': pearson_r, 'pearson_p': pearson_p,
            'spearman_r': spearman_r, 'spearman_p': spearman_p, 'n': len(x)}


def evaluate_predictor(df, x_col, y_col, covariates_df, method='spearman'):
    """Bivariate + partial correlation for one (predictor, outcome) pair."""
    data = pd.concat([df[x_col], df[y_col]], axis=1).dropna()
    if len(data) < 5:
        return dict(n=len(data), bivariate_r=np.nan, bivariate_p=np.nan,
                    partial_r=np.nan, partial_p=np.nan)
    if method == 'spearman':
        biv_r, biv_p = stats.spearmanr(data[x_col], data[y_col])
    else:
        biv_r, biv_p = stats.pearsonr(data[x_col], data[y_col])
    part_r, part_p, n = partial_correlation(df[x_col], df[y_col], covariates_df, method=method)
    return dict(n=n, bivariate_r=biv_r, bivariate_p=biv_p, partial_r=part_r, partial_p=part_p)


def add_dose_variants(df, vol_pct_col, total_dose_col, conc_col, nucleus_volume,
                       subject_vd_col, prefix):
    """
    Add the 3 predictor-variant columns to `df`, named
    "{prefix}_vol_overlap", "{prefix}_effdose_reached", "{prefix}_effdose_conc".

    `total_dose_col` (Total_dose_decimal) is a component of the
    `effdose_reached` formula.

    nucleus_volume : float, or the name of a column in `df` -- lets this
        same function serve both the SNc/VTA case (one fixed nucleus volume
        per call) and the multi-nucleus sensitivity case (one row per
        nucleus, volume varies by row via NUCLEUS_VOLUMES merged in).
    """
    vol = df[nucleus_volume] if isinstance(nucleus_volume, str) else nucleus_volume

    df[f'{prefix}_vol_overlap'] = df[vol_pct_col]
    df[f'{prefix}_effdose_conc'] = df[vol_pct_col] * df[conc_col]
    df[f'{prefix}_effdose_reached'] = (
        df[total_dose_col] * (((df[vol_pct_col] / 100) * vol) / df[subject_vd_col])
        * VOL_WEIGHTED_DOSE_SCALE
    )
    return df


def _require_files(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s):\n  " + "\n  ".join(missing) +
            "\n\nRun figure1.py first if figure1_dataset.csv is missing. "
            "See README.md for the raw data files."
        )


# =============================================================================
# COMPONENT 1+3: SNc/VTA overlap correlations + combined dopaminergic index (DCI_AM)
# =============================================================================

def build_snc_vta_dataset():
    # figure1_dataset.csv ships with the anonymized 'Subject_ID' column
    # name; renamed to 'Subject' here to match this function's own merge
    # keys below.
    fig1 = pd.read_csv(FIG1_CSV).rename(columns={'Subject_ID': 'Subject'})

    df_filtered = fig1[(fig1['Group'] == 'HVA') & (fig1['Label'].isin(['SNc', 'VTA']))].copy()
    df_filtered = df_filtered.drop_duplicates()

    df_snc = df_filtered[df_filtered['Label'] == 'SNc'].copy()
    df_vta = df_filtered[df_filtered['Label'] == 'VTA'].copy()

    df_merged = pd.merge(
        df_snc,
        df_vta[['Subject', 'FU', 'Vol_overlap_perc', 'EffectiveDosexStructure', 'Voxel Count']],
        on=['Subject', 'FU'], suffixes=('', '_VTA'),
    )
    df_merged.rename(columns={
        'Vol_overlap_perc': 'SNc_Vol_overlap_perc', 'Voxel Count': 'SNc_Voxel_Count',
        'EffectiveDosexStructure': 'EffectiveDose_SNc_orig', 'Vol_overlap_perc_VTA': 'VTA_Vol_overlap_perc',
        'EffectiveDosexStructure_VTA': 'EffectiveDose_VTA_orig', 'Voxel Count_VTA': 'VTA_Voxel_Count',
        'Age (y)': 'Age',
    }, inplace=True)

    df_mean_fu = df_merged[df_merged['FU'].isin(['Month 6', 'Month 12', 'Month 24'])].copy()
    df_mean_fu = df_mean_fu.dropna(subset=[OUTCOME])
    df_mean_fu = df_mean_fu.groupby('Subject').mean(numeric_only=True).reset_index()

    add_dose_variants(df_mean_fu, 'SNc_Vol_overlap_perc', 'Total_dose_decimal', 'Conc_decimal',
                       NUCLEUS_VOLUMES['SNc'], 'Volume (mm3)', prefix='SNc')
    add_dose_variants(df_mean_fu, 'VTA_Vol_overlap_perc', 'Total_dose_decimal', 'Conc_decimal',
                       NUCLEUS_VOLUMES['VTA'], 'Volume (mm3)', prefix='VTA')

    # Combined dopaminergic-system index -- arithmetic mean of SNc and VTA,
    # one version per predictor variant.
    for key in PREDICTOR_VARIANTS:
        df_mean_fu[f'DCI_AM_{key}'] = df_mean_fu[[f'SNc_{key}', f'VTA_{key}']].mean(axis=1)

    # Intermediate columns not used beyond this point: the pre-add_dose_variants
    # raw effective-dose/voxel-count fields, and the HVA baseline-scoring
    # inputs already summarized by Z_Baseline/Z_Change. 'Value' (raw CSF HVA
    # concentration, nmol/L) is kept -- figure4.py's threshold-dynamics panel
    # plots the OGC Resolution threshold on this raw scale, not just Z_Change.
    df_mean_fu = df_mean_fu.drop(columns=[
        'EffectiveDose_SNc_orig', 'EffectiveDose_VTA_orig', 'SNc_Voxel_Count', 'VTA_Voxel_Count',
        'mu', 'sigma', 'Z_Value',
    ])

    return df_mean_fu


def run_snc_vta_and_dci(df_mean_fu, covariates_df_full):
    sensitivity_rows = []

    components = {
        'SNc': dict(col_prefix='SNc', label='SNc'),
        'VTA': dict(col_prefix='VTA', label='VTA'),
        'DCI_AM': dict(col_prefix='DCI_AM', label='Dopaminergic system'),
    }

    for comp_key, comp in components.items():
        for variant_key, (variant_label, is_primary) in PREDICTOR_VARIANTS.items():
            x_col = f"{comp['col_prefix']}_{variant_key}"
            covariates_df = covariates_df_full.loc[df_mean_fu.index]
            res = evaluate_predictor(df_mean_fu, x_col, OUTCOME, covariates_df, method='spearman')
            sensitivity_rows.append(dict(
                component=comp['label'], predictor_variant=variant_label,
                predictor_key=variant_key, is_primary=is_primary, **res,
                significant_partial=res['partial_p'] < ALPHA if pd.notna(res['partial_p']) else False,
            ))

            if is_primary:
                print(f"[{comp['label']} | {variant_label} | PRIMARY] "
                      f"bivariate rho={res['bivariate_r']:.3f} p={res['bivariate_p']:.4f} | "
                      f"partial rho={res['partial_r']:.3f} p={res['partial_p']:.4f} (n={res['n']})")

                # Figure panel (partial/covariate-adjusted correlation) for
                # the primary predictor -- SNc and VTA only (Figure 2 panels
                # a/c). The combined dopaminergic-system index (DCI_AM) has
                # no panel of its own in the manuscript, so its figure is
                # not generated (the sensitivity-table row above is still
                # computed and reported for it). Only the covariate-adjusted
                # scatter is a manuscript panel; the bivariate (unadjusted)
                # statistic is not saved as a figure for any component, but
                # remains available in the sensitivity table above.
                if comp_key in ('SNc', 'VTA'):
                    slug = f"{comp_key.lower()}_{variant_key}"
                    axis_variant_label = AXIS_LABEL_SHORT[variant_key]
                    x_resid = residualize_series(df_mean_fu[x_col], covariates_df)
                    y_resid = residualize_series(df_mean_fu[OUTCOME], covariates_df)
                    simple_correlation(
                        x_resid, y_resid,
                        figsize=(12, 12), scatter_color=PRIMARY_COLOR, point_size=300, alpha=1,
                        x_label=f"{axis_variant_label} {comp_key} (adj.)",
                        y_label=f"{OUTCOME_LABEL} (adj.)",
                        textbox_position='top_right', display_method='spearman',
                        override_r=res['partial_r'], override_p=res['partial_p'],
                        save_path=os.path.join(FIGURE_DIR, f'{slug}_partial.png'),
                    )

    return pd.DataFrame(sensitivity_rows)


def run_covariate_contribution(df_mean_fu):
    """Subanalysis to the primary effdose_reached models (SNc/VTA/DCI_AM):
    for each covariate, treat it as the predictor of interest and compute
    its Spearman partial correlation with the outcome, controlling for the
    OTHER covariates PLUS the primary predictor. By Frisch-Waugh-Lovell this
    reproduces exactly the p-value that covariate's coefficient would have
    in a multiple regression containing the primary predictor and every
    covariate together, using the same partial-correlation convention as
    every other reported association in this script and in Figure 3.

    Print-only -- a console diagnostic/subanalysis, not a manuscript
    table/figure (no CSV, no plot)."""
    progress("Running covariate-contribution subanalysis...")
    print("\n" + "=" * 80)
    print("COVARIATE CONTRIBUTION (subanalysis to the primary effdose_reached models)")
    print("=" * 80)
    print("Each covariate tested as X, Spearman partial-correlated against the outcome,")
    print("controlling for the OTHER covariates PLUS the primary predictor -- equivalent")
    print("(Frisch-Waugh-Lovell) to that covariate's coefficient in a multiple regression")
    print("run alongside the primary predictor.")

    primary_predictors = {
        'SNc': f'SNc_{PRIMARY_VARIANT}',
        'VTA': f'VTA_{PRIMARY_VARIANT}',
        'Dopaminergic system (DCI_AM)': f'DCI_AM_{PRIMARY_VARIANT}',
    }

    for label, predictor_col in primary_predictors.items():
        print(f"\n--- Primary predictor: {label} ({predictor_col}) ---")
        for covariate in COVARIATES:
            other_terms = [c for c in COVARIATES if c != covariate] + [predictor_col]
            cov_df = df_mean_fu[other_terms]
            res = evaluate_predictor(df_mean_fu, covariate, OUTCOME, cov_df, method='spearman')
            sig = 'Yes' if pd.notna(res['partial_p']) and res['partial_p'] < ALPHA else 'No'
            print(f"  {covariate:14s} partial rho={res['partial_r']:+.3f}  p={res['partial_p']:.4f}  "
                  f"(n={res['n']})  significant={sig}")


def plot_age_moderation(df_mean_fu, col_prefix, axis_label, save_slug):
    """Age-split visualization of a primary effdose_reached vs. outcome
    relationship -- descriptive companion to run_covariate_contribution's
    finding that Age is the one covariate with a robust independent
    association across all 3 primary predictors (SNc/VTA/DCI_AM). Called
    once per component (see main()). Median-split into younger/older groups
    (each group's own bivariate rho/p annotated), plus a formal
    interaction-term nested F-test (EffDose x Age-group): whether the slope
    itself differs by age group is a genuinely multivariable question that
    a single partial correlation cannot express (the same reasoning behind
    the SNc+VTA joint test in dose_vs_coverage.py), so real OLS with a
    product term is used here, purely to back up the figure and not as a
    new headline statistic."""
    x_col = f'{col_prefix}_{PRIMARY_VARIANT}'
    d = df_mean_fu[[x_col, OUTCOME] + COVARIATES].dropna()   # COVARIATES already includes 'Age'
    median_age = d['Age'].median()
    younger = d[d['Age'] <= median_age]
    older = d[d['Age'] > median_age]

    progress(f"Running age-moderation analysis ({col_prefix})...")
    print("\n" + "=" * 80)
    print(f"AGE MODERATION OF THE PRIMARY EFFECTIVE-DOSE-REACHED RESULT ({col_prefix})")
    print("=" * 80)
    print(f"Median age split at {median_age:.1f}y: younger n={len(younger)}, older n={len(older)}")

    sns.set_context("poster", font_scale=1.5)
    fig, ax = plt.subplots(figsize=(12, 12))
    for group, color, label in [(younger, '#2a6f97', f'Younger (≤{median_age:.0f}y)'),
                                 (older, '#c1440e', f'Older (>{median_age:.0f}y)')]:
        r, p = stats.spearmanr(group[x_col], group[OUTCOME])
        print(f"  {label:22s} n={len(group)}  bivariate rho={r:+.3f}  p={p:.4f}")
        sns.regplot(x=group[x_col], y=group[OUTCOME], ci=95, seed=42,
                    scatter_kws={'s': 200, 'alpha': 0.85, 'color': color},
                    line_kws={'linewidth': 3, 'color': color},
                    label=f'{label}, n={len(group)}: ρ={r:.2f}, p={p:.3f}', ax=ax)
    ax.set_xlabel(axis_label)
    ax.set_ylabel(OUTCOME_LABEL)
    ax.legend(fontsize=20, loc='upper left', frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    plt.tight_layout()
    os.makedirs(SUPPLEMENTARY_DIR, exist_ok=True)
    save_path = os.path.join(SUPPLEMENTARY_DIR, f'suppfig2_{save_slug}_age_split.png')   # Supp. Fig. 2
    fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")

    # Formal interaction test: does allowing EffDose's slope to differ by
    # age group explain significantly more variance than two separate main
    # effects? Rank-transformed OLS (matches this script's Spearman
    # convention elsewhere -- rank first, then the interaction term is built
    # from the RANKED EffDose column, not re-ranked afterward). 'younger'
    # is itself a step function of Age, so continuous Age is dropped from
    # the covariate set here (kept as 'younger' instead) -- including both
    # would make the design matrix near-singular.
    other_covariates = [c for c in COVARIATES if c != 'Age']
    d2 = d.copy()
    d2['younger'] = (d2['Age'] <= median_age).astype(float)
    rank_cols = [x_col, OUTCOME] + other_covariates
    for c in rank_cols:
        d2[c] = d2[c].rank()
    d2['interaction'] = d2[x_col] * d2['younger']

    full_X = sm.add_constant(d2[[x_col, 'younger', 'interaction'] + other_covariates])
    reduced_X = sm.add_constant(d2[[x_col, 'younger'] + other_covariates])
    full = sm.OLS(d2[OUTCOME], full_X).fit()
    reduced = sm.OLS(d2[OUTCOME], reduced_X).fit()
    df_num = reduced.df_resid - full.df_resid
    f_stat = ((reduced.ssr - full.ssr) / df_num) / (full.ssr / full.df_resid)
    p_val = 1 - stats.f.cdf(f_stat, df_num, full.df_resid)
    print(f"\nInteraction test ({col_prefix} EffDose x Age-group, rank-transformed OLS): "
          f"F({df_num:.0f},{full.df_resid:.0f})={f_stat:.3f}, p={p_val:.4f}")


# =============================================================================
# COMPONENT 2: sensitivity analysis across other atlas-defined nuclei
# =============================================================================

def clean_value(x):
    if isinstance(x, (int, float)):
        return x
    elif isinstance(x, str):
        x = x.strip()
        return 0 if x.startswith('<') else np.nan
    elif pd.isna(x):
        return np.nan
    else:
        return np.nan


def build_other_nuclei_dataset():
    """
    Builds the multi-atlas (not just Pauli2017) per-nucleus dataset needed
    for the "other nuclei" sensitivity analysis. Mirrors figure1.py's
    loading/baseline-Z-scoring logic, but keeps every atlas label instead
    of restricting to Pauli2017.
    """
    vols = pd.read_csv(VOL_OVERLAP_CSV, header=[0, 1, 2], index_col=0)
    vols = vols.stack(level=[0, 1, 2], future_stack=True).reset_index()
    vols.columns = ['Subject', 'Atlas', 'Label', 'Hemisphere', 'Vol_overlap_perc']
    vds = pd.read_csv(VD_CSV)
    vols = vols.merge(vds, left_on='Subject', right_on='Filename')

    dosing = pd.read_excel(DOSING_XLSX)
    dosing['Subject ID'] = dosing['Subject ID'].str.replace('-', '', regex=False)

    nt_conc = pd.read_excel(NT_XLSX)
    nt_conc.columns = list(nt_conc.columns[:2]) + [c.replace('-', '') for c in nt_conc.columns[2:]]
    nt_conc = nt_conc.melt(id_vars=['Group', 'FU'], var_name='Patient', value_name='Value')

    df = vols.merge(dosing, left_on='Subject', right_on='Subject ID')
    df = df.merge(nt_conc, left_on='Subject', right_on='Patient')
    df_bilat_all = df[df['Hemisphere'] == 'bilateral'].copy()
    df_bilat_all['Value'] = [clean_value(v) for v in df_bilat_all['Value']]

    df_nuclei = df_bilat_all[df_bilat_all['Group'] == 'HVA'].copy()
    # Exclusions: drop Edlow2012's VTA/LC (Pauli2017's VTA is used instead),
    # drop atlases not used for this sensitivity check, and drop labels
    # either redundant (SNc_VTA) or already covered by the primary SNc/VTA
    # analysis (SNc, VTA) or not of interest (Thal, LC, GPe).
    df_nuclei = df_nuclei[~((df_nuclei['Atlas'] == 'Edlow2012') & (df_nuclei['Label'].isin(['VTA', 'LC'])))]
    df_nuclei = df_nuclei[~df_nuclei['Atlas'].isin(['Neudorfer2020', 'Wang2016', 'Xiao2017', 'Zhang2017'])]
    df_nuclei = df_nuclei[~df_nuclei['Label'].isin(['Thal', 'SNc_VTA', 'LC', 'GPe', 'SNc', 'VTA'])]
    df_nuclei['Sex_bin'] = df_nuclei['Sex'].map({'M': 1, 'F': 0})
    df_nuclei.rename(columns={'Age (y)': 'Age'}, inplace=True)

    baseline_stats = (
        df_nuclei[df_nuclei['FU'] == 'Baseline_avg']
        .groupby(['Group', 'Label'])['Value'].agg(['mean', 'std'])
        .rename(columns={'mean': 'mu', 'std': 'sigma'}).reset_index()
    )
    df_nuclei = df_nuclei.merge(baseline_stats, on=['Group', 'Label'], how='left')
    df_nuclei['Z_Value'] = (df_nuclei['Value'] - df_nuclei['mu']) / df_nuclei['sigma']

    z_baseline = (df_nuclei[df_nuclei['FU'] == 'Baseline_avg'][['Patient', 'Group', 'Label', 'Z_Value']]
                  .rename(columns={'Z_Value': 'Z_Baseline'}))
    df_nuclei = df_nuclei.merge(z_baseline, on=['Patient', 'Group', 'Label'], how='left')
    df_nuclei[OUTCOME] = df_nuclei['Z_Value'] - df_nuclei['Z_Baseline']

    df_nuclei['Total_dose_decimal'] = df_nuclei['Total dose (vg)'] / DOSE_SCALE
    df_nuclei['Conc_decimal'] = df_nuclei['Vector Conc (vg/mL)'] / DOSE_SCALE

    nucleus_vol_lookup = pd.DataFrame({'Label': list(NUCLEUS_VOLUMES.keys()),
                                        'NucleusVolume': list(NUCLEUS_VOLUMES.values())})
    df_nuclei = df_nuclei.merge(nucleus_vol_lookup, on='Label', how='left')

    add_dose_variants(df_nuclei, 'Vol_overlap_perc', 'Total_dose_decimal', 'Conc_decimal',
                       'NucleusVolume', 'Volume (mm3)', prefix='')
    df_nuclei.columns = [c.lstrip('_') for c in df_nuclei.columns]  # tidy the '_vol_overlap' etc. names

    return df_nuclei


def run_other_nuclei_sensitivity(df_nuclei, extra_bar_rows=None):
    """
    extra_bar_rows : list of dicts with keys {nucleus, partial_r, partial_p, n},
        or None. Lets the caller include SNc/VTA's already-computed primary
        partial correlation in the bar chart for visual reference, without
        recomputing them or re-adding them to the per-nucleus sensitivity
        table (they already have their own full component elsewhere).
    """
    sensitivity_rows = []
    per_nucleus_primary = []

    # SNc/VTA are the primary pair (already fully analyzed in
    # run_snc_vta_and_dci); this loop covers the OTHER nuclei only.
    other_labels = sorted(set(df_nuclei['Label'].unique()) - {'SNc', 'VTA'})

    for label in other_labels:
        df_ncl = df_nuclei[df_nuclei['Label'] == label]
        df_ncl = (df_ncl[df_ncl['FU'].isin(['Month 6', 'Month 12', 'Month 24'])]
                  .groupby('Subject').mean(numeric_only=True).reset_index())
        if len(df_ncl) < 5:
            continue

        covariates_df = df_ncl[COVARIATES]

        for variant_key, (variant_label, is_primary) in PREDICTOR_VARIANTS.items():
            x_col = variant_key  # add_dose_variants(prefix='') -> plain variant-key column names
            res = evaluate_predictor(df_ncl, x_col, OUTCOME, covariates_df, method='spearman')
            sensitivity_rows.append(dict(
                component=f"{label}", predictor_variant=variant_label,
                predictor_key=variant_key, is_primary=is_primary, **res,
                significant_partial=res['partial_p'] < ALPHA if pd.notna(res['partial_p']) else False,
                            ))
            if is_primary:
                per_nucleus_primary.append(dict(nucleus=label, partial_r=res['partial_r'],
                                                 partial_p=res['partial_p'], n=res['n']))

    # Bar chart: partial correlation r per nucleus, for the primary
    # predictor, colored by significance. SNc/VTA are included via
    # extra_bar_rows (see this function's docstring).
    bar_df = pd.DataFrame(per_nucleus_primary + (extra_bar_rows or [])).sort_values(
        'partial_r', ascending=False)
    bar_df['significant'] = bar_df['partial_p'] < ALPHA

    sns.set_context("poster", font_scale=1.5)
    palette = {True: '#FFD700', False: 'gray'}
    fig, ax = plt.subplots(figsize=(20, 12))
    sns.barplot(data=bar_df, x='nucleus', y='partial_r', hue='significant', dodge=False,
                palette=palette, ax=ax)
    ax.axhline(0, color='black', linewidth=1)
    ax.set_xlabel('Atlas-defined nucleus')
    ax.set_ylabel(f'Partial ρ with {OUTCOME_LABEL} (adj.)')
    ax.legend(title=f'Significant (p<{ALPHA})')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, 'other_nuclei_sensitivity_barplot.png'), dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)

    print("\n[Nuclei sensitivity barplot, primary predictor] partial correlations "
          "(SNc/VTA shown for reference):")
    print(bar_df.to_string(index=False))

    return pd.DataFrame(sensitivity_rows)


# =============================================================================
# ISOBOLE ANALYSIS: for a given AAV dose, what combination of SNc% and VTA%
# overlap is needed to reach a given probability of a favorable metabolite
# response, and are SNc/VTA additive, synergistic, or antagonistic in that
# respect. Answers a structurally different question from the correlation
# analyses above, so it has its own explanatory figure, dose-surface model,
# and cross-validation.
#
# This is a prospective-planning question -- given the dose about to be
# delivered, what SNc%/VTA% overlap is needed to reach a target response --
# so the dose quantity used as a facet of the isobole curves and as a
# covariate in the LOOCV surface model is one known before surgery:
# `Total_dose_decimal` or `Conc_decimal`, not `effdose_reached`: computing
# `effdose_reached` requires the achieved SNc%/VTA% overlap, which is the
# very quantity this model solves for. `effdose_reached` appears later
# only as a covariate-only LOOCV baseline, a retrospective check of
# whether the surface model improves on a single fused dose measure
# computed after the fact.
# =============================================================================

def plot_isoboles_synthetic(save_path, figsize=(12, 12), lw=4, font_scale=1.0, offset_amp=0.18):
    """
    Conceptual illustration of additive / synergistic / antagonistic
    dose-response curves for two combined "compounds" (here: SNc and VTA
    overlap). Purely schematic -- no data -- meant to orient the reader
    before showing the real, data-derived isobole plot below.
    """
    base_fs = 35 * font_scale
    plt.rcParams.update({"font.size": base_fs, "axes.labelsize": base_fs, "axes.linewidth": 3.5})

    cmap = matplotlib.colormaps["cividis_r"]
    col_syn, col_ant, col_add = cmap(0.18), cmap(0.88), "#7a7a7a"

    t = np.linspace(0, 1, 600)
    x_add, y_add = t, 1 - t
    n = np.array([1.0, 1.0]) / np.sqrt(2)
    bump = np.sin(np.pi * t)
    x_ant, y_ant = x_add + offset_amp * bump * n[0], y_add + offset_amp * bump * n[1]
    x_syn, y_syn = x_add - offset_amp * bump * n[0], y_add - offset_amp * bump * n[1]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x_syn, y_syn, color=col_syn, linewidth=lw)
    ax.plot(x_add, y_add, color=col_add, linewidth=lw)
    ax.plot(x_ant, y_ant, color=col_ant, linewidth=lw)
    ax.scatter([0, 1], [1, 0], s=140, color="black", zorder=5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(3.5)
    ax.spines["bottom"].set_linewidth(3.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Concentration of compound A", labelpad=24, fontsize=base_fs * 1.2)
    ax.set_ylabel("Concentration of compound B", labelpad=24, fontsize=base_fs * 1.2)
    ax.text(0.2, 0.25, "Synergistic", color=col_syn, rotation=-45, fontsize=base_fs * 0.9)
    ax.text(0.45, 0.45, "Additive", color=col_add, rotation=-45, fontsize=base_fs * 0.9)
    ax.text(0.58, 0.55, "Antagonistic", color=col_ant, rotation=-45, fontsize=base_fs * 0.9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    plt.rcdefaults()
    sns.set_context("talk")


def make_effective_label(z, method="percentile", value=60.0):
    """Binarize the outcome at a percentile or fixed threshold."""
    z = np.asarray(z, dtype=float)
    if method == "percentile":
        thr = np.nanpercentile(z, value)
    elif method == "fixed":
        thr = float(value)
    else:
        raise ValueError("method must be 'percentile' or 'fixed'")
    return (z >= thr).astype(int), float(thr)


def _build_iso_design(X_SV, X_cov, degree=2):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Phi_SV = poly.fit_transform(X_SV)
    return Phi_SV if X_cov is None else np.hstack([Phi_SV, X_cov])


def fit_prob_surface_with_covariates(df, x1_col, x2_col, y_bin_col, covariate_cols=None,
                                      degree=2, Cs=np.logspace(-3, 3, 9), max_iter=5000):
    """Logistic regression of a binarized outcome on a polynomial in (x1, x2) + covariates."""
    x1 = df[x1_col].astype(float).to_numpy()
    x2 = df[x2_col].astype(float).to_numpy()
    X_SV = np.column_stack([x1, x2])

    X_cov = df[covariate_cols].astype(float).to_numpy() if covariate_cols else None
    X_feat = _build_iso_design(X_SV, X_cov, degree=degree)
    y = df[y_bin_col].astype(int).to_numpy()

    pipe = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegressionCV(Cs=Cs, cv=min(5, len(df)), penalty="l2", solver="lbfgs",
                              scoring="roc_auc", max_iter=max_iter, class_weight="balanced")
    )
    pipe.fit(X_feat, y)
    auc = roc_auc_score(y, pipe.predict_proba(X_feat)[:, 1])

    def predict_proba(x1_new, x2_new, cov_new=None):
        X_SV_new = np.column_stack([x1_new, x2_new])
        X_cov_new = None
        if covariate_cols is not None and cov_new is not None:
            X_cov_new = np.array(cov_new, dtype=float)
            if X_cov_new.ndim == 1:
                X_cov_new = X_cov_new.reshape(-1, 1)
        return pipe.predict_proba(_build_iso_design(X_SV_new, X_cov_new, degree=degree))[:, 1]

    return predict_proba, auc


def grid_predict_with_covs(predict_fn, x1_min, x1_max, x2_min, x2_max, cov_vector=None, n=161):
    s = np.linspace(x1_min, x1_max, n)
    v = np.linspace(x2_min, x2_max, n)
    SS, VV = np.meshgrid(s, v, indexing="xy")
    covs = np.tile(cov_vector, (SS.size, 1)) if cov_vector is not None else None
    P = predict_fn(SS.ravel(), VV.ravel(), covs).reshape(SS.shape)
    return s, v, SS, VV, P


def min_required_curve(s_vec, v_vec, P, p_star=0.50, direction="v_for_s"):
    """For each value on one axis, the minimum value on the other axis needed to reach p_star."""
    if direction == "v_for_s":
        v_req = np.full_like(s_vec, np.nan, dtype=float)
        for i in range(len(s_vec)):
            hits = np.where(P[:, i] >= p_star)[0]
            if hits.size:
                v_req[i] = v_vec[hits[0]]
        return s_vec, v_req
    elif direction == "s_for_v":
        s_req = np.full_like(v_vec, np.nan, dtype=float)
        for j in range(len(v_vec)):
            hits = np.where(P[j, :] >= p_star)[0]
            if hits.size:
                s_req[j] = s_vec[hits[0]]
        return v_vec, s_req
    else:
        raise ValueError("direction must be 'v_for_s' or 's_for_v'")


def enforce_monotone_decrease(x, y):
    """Cumulative-min the required-curve values so they never increase as x grows.

    NaN-aware: if the required-curve solution doesn't exist for the first
    few grid points (p_star unreachable at one end of the axis), only the
    genuinely-unreachable points stay NaN rather than the whole rest of the
    curve (plain `np.minimum.accumulate` would propagate NaN forward)."""
    y = np.asarray(y, dtype=float)
    out = np.full_like(y, np.nan)
    running_min = np.inf
    for i, val in enumerate(y):
        if not np.isnan(val):
            running_min = min(running_min, val)
            out[i] = running_min
    return out


def compute_iso_percent_axes(df, snc_perc_col, vta_perc_col, z_col, covariate_cols=None,
                              cov_fixed_values=None, eff_method="percentile", eff_value=60.0,
                              p_star=0.50, degree=2, grid_n=161, percent_scale=100.0):
    """Probability surface (SNc%, VTA%) -> P(effective), covariates held fixed, plus the
    minimum-required curves along each axis at probability p_star."""
    y_eff, thr_used = make_effective_label(df[z_col], eff_method, eff_value)
    d0 = df.copy()
    d0["effective"] = y_eff

    S = d0[snc_perc_col].astype(float).to_numpy() / percent_scale
    V = d0[vta_perc_col].astype(float).to_numpy() / percent_scale
    d0 = d0.assign(S_=S, V_=V)

    cov_vals_vec = None
    if covariate_cols:
        cov_vals_vec = (d0[covariate_cols].median().to_numpy() if cov_fixed_values is None
                        else np.array([cov_fixed_values[c] for c in covariate_cols], dtype=float))

    predict_fn, auc = fit_prob_surface_with_covariates(
        d0, "S_", "V_", "effective", covariate_cols=covariate_cols, degree=degree
    )

    S_min, S_max = np.nanquantile(S, [0.02, 0.98])
    V_min, V_max = np.nanquantile(V, [0.02, 0.98])
    s, v, SS, VV, P = grid_predict_with_covs(predict_fn, S_min, S_max, V_min, V_max, cov_vals_vec, n=grid_n)

    s_axis, v_req = min_required_curve(s, v, P, p_star, "v_for_s")
    v_axis, s_req = min_required_curve(s, v, P, p_star, "s_for_v")
    v_req = enforce_monotone_decrease(s_axis, v_req)
    s_req = enforce_monotone_decrease(v_axis, s_req)

    return {
        "p_star": p_star, "auc_in_sample": float(auc),
        "grid": {"s_vec": s * percent_scale, "v_vec": v * percent_scale, "p_surface": P},
        "min_V_given_S": {"s": s_axis * percent_scale, "v_min": v_req * percent_scale},
        "min_S_given_V": {"v": v_axis * percent_scale, "s_min": s_req * percent_scale},
    }


def build_isos_by_dose(df, snc_perc_col, vta_perc_col, z_col, dose_col,
                        dose_levels=(0.20, 0.50, 0.80), covariate_cols=("Age_z", "Dose_z"),
                        dose_to_model=lambda x: x, fixed_age_model=None, percent_scale=100.0,
                        p_star=0.50, eff_method="percentile", eff_value=60.0,
                        degree=2, grid_n=161, levels_are_quantiles=True):
    """One iso surface per dose level, covariates (Age, Dose) held fixed at that level."""
    isos = {}
    if fixed_age_model is None and ("Age_z" in covariate_cols):
        fixed_age_model = float(df["Age_z"].median())

    if levels_are_quantiles:
        qvals = [float(df[dose_col].quantile(q)) for q in dose_levels]
        labels = [f"{int(q * 100)}th percentile" for q in dose_levels]
    else:
        qvals = sorted(float(x) for x in dose_levels)
        labels = [f"{x:g}" for x in qvals]

    for lab, raw_dose in zip(labels, qvals):
        cov_fixed = {}
        for c in covariate_cols:
            if c == "Dose_z":
                cov_fixed[c] = float(dose_to_model(raw_dose))
            elif c == "Age_z" and fixed_age_model is not None:
                cov_fixed[c] = float(fixed_age_model)
            else:
                cov_fixed[c] = float(df[c].median())

        iso = compute_iso_percent_axes(
            df, snc_perc_col, vta_perc_col, z_col,
            covariate_cols=list(covariate_cols) if covariate_cols else None,
            cov_fixed_values=cov_fixed if covariate_cols else None,
            eff_method=eff_method, eff_value=eff_value, p_star=p_star,
            degree=degree, grid_n=grid_n, percent_scale=percent_scale,
        )
        iso["_label"] = f"{lab} • dose={raw_dose:.5f}"
        isos[lab] = iso

    return isos


def _clean_percentile_label(label):
    s = label.strip()
    for token in s.replace("•", " ").replace(",", " ").split():
        if token.endswith(("th", "st", "nd", "rd")) and token[:-2].isdigit():
            return token
    return s


def overlay_isoboles_from_iso_dict(
    isos_by_label, title=None, figsize=(10, 7), dpi=200, *,
    ax=None, save_path=None,
    show_surface=False, base_surface_label=None, p_levels=None, cmap_surface="Reds", surface_alpha=0.9,
    line_cmap="viridis", colors=None, line_width=4, show_ci=False, ci_alpha=0.15,
    inline_labels=True, label_text_transform=_clean_percentile_label,
    label_bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.75),
    label_fontsize=11, label_weight="bold",
    xlabel="SNc overlap (%)", ylabel="VTA overlap (%)", grid_alpha=0.30,
    crop_to_data=True, crop_pad=2.0, labels_perp_to_curves=True, perp_anchor_x="right", perp_spacing=7.0,
    show_points=False, points_df=None, point_x_col=None, point_y_col=None,
    point_group_col=None, point_groups_map=None, show_all_points=True,
    all_points_color="lightgray", all_points_alpha=0.6, all_points_size=35,
    highlight_group_points=True, group_point_alpha=0.95, group_point_size=55,
    point_edgecolor="black", point_linewidth=0.4, legend_points=False,
):
    """
    Overlay one "minimum VTA% needed given SNc%" curve per dose level.

    ax : matplotlib Axes or None
        If None (default), creates its own standalone figure -- saves to
        `save_path` if given. If given, draws into that Axes instead (no
        new figure, no save) -- used to compose the 3x2 sensitivity grid
        below.
    """
    if not isos_by_label:
        raise ValueError("isos_by_label is empty")

    base_key = (base_surface_label if (show_surface and base_surface_label in isos_by_label)
               else next(iter(isos_by_label.keys())))
    base_iso = isos_by_label[base_key]

    try:
        S_min, S_max, V_min, V_max = base_iso["bounds"]
    except Exception:
        S_min, S_max, V_min, V_max = (0, 100, 0, 100)

    standalone = ax is None
    fig = None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if show_surface:
        s, v = base_iso["grid"]["s_vec"], base_iso["grid"]["v_vec"]
        P = base_iso["grid"].get("p_surface", None)
        if P is not None:
            SS, VV = np.meshgrid(s, v, indexing="xy")
            levels = p_levels if p_levels is not None else np.linspace(0, 1, 11)
            cs = ax.contourf(SS, VV, P, levels=levels, cmap=cmap_surface, alpha=surface_alpha, zorder=1)
            if fig is not None:
                cbar = fig.colorbar(cs, ax=ax, shrink=0.9, pad=0.015)
                cbar.set_label("P(effective)")
            ax.contour(SS, VV, P, levels=[base_iso["p_star"]], colors="k", linewidths=1.4, zorder=2)

    labels = list(isos_by_label.keys())
    n = len(labels)
    if colors is None:
        cmap = matplotlib.colormaps[line_cmap].resampled(n)
        line_colors = [cmap(i) for i in range(n)]
    else:
        if len(colors) < n:
            raise ValueError("colors list shorter than number of curves")
        line_colors = colors

    if show_points:
        if points_df is None or point_x_col is None or point_y_col is None:
            raise ValueError("If show_points=True, provide points_df, point_x_col, and point_y_col.")
        dpts = points_df.copy()
        dpts = dpts[np.isfinite(dpts[point_x_col]) & np.isfinite(dpts[point_y_col])]
        if show_all_points:
            ax.scatter(dpts[point_x_col], dpts[point_y_col], s=all_points_size, c=all_points_color,
                      alpha=all_points_alpha, edgecolors="none", zorder=2.2,
                      label="All patients" if legend_points else None)

    xmins, xmaxs, plotted = [], [], []
    for i, (lab, iso) in enumerate(isos_by_label.items()):
        col = line_colors[i]
        g = iso.get("min_V_given_S", None)
        if g is None:
            continue
        x = np.asarray(g["s"], float)
        y = np.asarray(g["v_min"], float)
        m = np.isfinite(x) & np.isfinite(y)
        if not m.any():
            continue
        ax.plot(x[m], y[m], color=col, lw=line_width, zorder=3)

        if show_ci and ("lo" in g and "hi" in g):
            lo, hi = np.asarray(g["lo"], float), np.asarray(g["hi"], float)
            mm = m & np.isfinite(lo) & np.isfinite(hi)
            if mm.any():
                ax.fill_between(x[mm], lo[mm], hi[mm], color=col, alpha=ci_alpha, linewidth=0, zorder=2.5)

        xmins.append(x[m].min())
        xmaxs.append(x[m].max())
        plotted.append((lab, x[m], y[m], col))

        if show_points and highlight_group_points and (point_group_col is not None):
            group_value = lab if point_groups_map is None else point_groups_map.get(lab, None)
            if group_value is not None:
                try:
                    group_value_float = float(group_value)
                    mask = np.isclose(dpts[point_group_col].astype(float).to_numpy(), group_value_float, atol=1e-8)
                except Exception:
                    mask = dpts[point_group_col].astype(str) == str(group_value)
                dsub = dpts.loc[mask]
                if len(dsub) > 0:
                    ax.scatter(dsub[point_x_col], dsub[point_y_col], s=group_point_size, c=[col],
                              alpha=group_point_alpha, edgecolors=point_edgecolor, linewidths=point_linewidth,
                              zorder=3.2, label=str(lab) if legend_points else None)

    if inline_labels and plotted:
        slopes = []
        for _, x, y, _ in plotted:
            if len(x) >= 5:
                i0, i1 = len(x) // 3, 2 * len(x) // 3
                slopes.append(np.polyfit(x[i0:i1], y[i0:i1], 1)[0])
        m_avg = np.median(slopes) if slopes else -0.5
        d = np.array([0.0, 1.0]) if abs(m_avg) < 1e-6 else np.array([1.0, -1.0 / m_avg])
        if abs(m_avg) >= 1e-6:
            d = d / np.linalg.norm(d)

        top_curve = max(plotted, key=lambda t: np.nanmean(t[2]))
        _, x_top, y_top, _ = top_curve
        base = np.array([x_top[len(x_top) // 2], y_top[len(x_top) // 2]])
        plotted_sorted = sorted(plotted, key=lambda t: np.nanmean(t[2]))

        for k, (lab, x, y, col) in enumerate(plotted_sorted):
            pos = base + (k - (len(plotted_sorted) - 1) / 2.0) * perp_spacing * d
            if (pos[0] >= x.min()) and (pos[0] <= x.max()):
                y_curve = np.interp(pos[0], x, y)
                if pos[1] > y_curve:
                    pos[1] = y_curve - 2.5
            txt = label_text_transform(lab) if callable(label_text_transform) else lab
            ax.text(pos[0], pos[1], txt, ha="center", va="top", color=col,
                   fontsize=label_fontsize, weight=label_weight, bbox=label_bbox, zorder=4)

    if crop_to_data and xmins:
        ax.set_xlim(max(S_min, min(xmins) - crop_pad), min(S_max, max(xmaxs) + crop_pad))
    else:
        ax.set_xlim(S_min, S_max)
    ax.set_ylim(V_min, V_max)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=grid_alpha)
    ax.set_title(title or "Isoboles across dose levels")
    if legend_points:
        ax.legend(frameon=False, loc="best")

    if standalone:
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


def make_fold_covariates(train_df, test_df, continuous_covariates=None, binary_covariates=None):
    continuous_covariates = continuous_covariates or []
    binary_covariates = binary_covariates or []
    X_train_parts, X_test_parts = [], []
    for col in continuous_covariates:
        scaler = StandardScaler(with_mean=True, with_std=True)
        X_train_parts.append(scaler.fit_transform(train_df[[col]].astype(float).to_numpy()))
        X_test_parts.append(scaler.transform(test_df[[col]].astype(float).to_numpy()))
    for col in binary_covariates:
        X_train_parts.append(train_df[[col]].astype(float).to_numpy())
        X_test_parts.append(test_df[[col]].astype(float).to_numpy())
    if not X_train_parts:
        return None, None
    return np.hstack(X_train_parts), np.hstack(X_test_parts)


def build_design_train_test(X_sv_train, X_sv_test, X_cov_train=None, X_cov_test=None, degree=2):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Phi_train = poly.fit_transform(X_sv_train)
    Phi_test = poly.transform(X_sv_test)
    if X_cov_train is not None:
        return np.hstack([Phi_train, X_cov_train]), np.hstack([Phi_test, X_cov_test])
    return Phi_train, Phi_test


def loocv_isobole_regression(df, snc_perc_col="SNc_Vol_overlap_perc", vta_perc_col="VTA_Vol_overlap_perc",
                              y_col=OUTCOME, percent_scale=100.0, degree=2,
                              continuous_covariates=None, binary_covariates=None, alphas=np.logspace(-3, 3, 25)):
    """LOOCV of y ~ polynomial(SNc%, VTA%) + optional covariates, ridge-regularized."""
    continuous_covariates = continuous_covariates or []
    binary_covariates = binary_covariates or []
    needed_cols = [snc_perc_col, vta_perc_col, y_col] + continuous_covariates + binary_covariates
    d0 = df[needed_cols].copy().dropna().reset_index(drop=True)

    rows = []
    for i in range(len(d0)):
        train_df = d0.drop(index=i).reset_index(drop=True)
        test_df = d0.iloc[[i]].reset_index(drop=True)

        y_train = train_df[y_col].astype(float).to_numpy()
        y_test = test_df[y_col].astype(float).to_numpy()

        X_sv_train = np.column_stack([train_df[snc_perc_col].astype(float) / percent_scale,
                                       train_df[vta_perc_col].astype(float) / percent_scale])
        X_sv_test = np.column_stack([test_df[snc_perc_col].astype(float) / percent_scale,
                                      test_df[vta_perc_col].astype(float) / percent_scale])

        X_cov_train, X_cov_test = make_fold_covariates(train_df, test_df, continuous_covariates, binary_covariates)
        X_train, X_test = build_design_train_test(X_sv_train, X_sv_test, X_cov_train, X_cov_test, degree=degree)

        model = make_pipeline(StandardScaler(with_mean=True, with_std=True), RidgeCV(alphas=alphas))
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)[0]

        row = {"test_index": i, "y_true": float(y_test[0]), "y_pred": float(y_pred),
               "residual": float(y_test[0] - y_pred),
               "SNc_pct": float(test_df[snc_perc_col].iloc[0]), "VTA_pct": float(test_df[vta_perc_col].iloc[0])}
        for col in continuous_covariates + binary_covariates:
            row[col] = test_df[col].iloc[0]
        try:
            row["alpha"] = float(model.named_steps["ridgecv"].alpha_)
        except Exception:
            row["alpha"] = np.nan
        rows.append(row)

    pred_df = pd.DataFrame(rows)
    y_true, y_pred = pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy()
    pear_r, pear_p = stats.pearsonr(y_true, y_pred)
    spear_r, spear_p = stats.spearmanr(y_true, y_pred)
    metrics = {
        "n": int(len(pred_df)), "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)), "r2_loocv": float(r2_score(y_true, y_pred)),
        "pearson_r_pred_true": float(pear_r), "pearson_p": float(pear_p),
        "spearman_rho_pred_true": float(spear_r), "spearman_p": float(spear_p),
    }
    return pred_df, metrics


def loocv_covariate_only_regression(df, y_col=OUTCOME, continuous_covariates=None,
                                     binary_covariates=None, alphas=np.logspace(-3, 3, 25)):
    """Baseline LOOCV using only covariates (no SNc/VTA surface) -- what does the
    surface add over demographics/dose alone?"""
    continuous_covariates = continuous_covariates or []
    binary_covariates = binary_covariates or []
    needed_cols = [y_col] + continuous_covariates + binary_covariates
    d0 = df[needed_cols].copy().dropna().reset_index(drop=True)

    rows = []
    for i in range(len(d0)):
        train_df = d0.drop(index=i).reset_index(drop=True)
        test_df = d0.iloc[[i]].reset_index(drop=True)
        y_train = train_df[y_col].astype(float).to_numpy()
        y_test = test_df[y_col].astype(float).to_numpy()
        X_train_cov, X_test_cov = make_fold_covariates(train_df, test_df, continuous_covariates, binary_covariates)
        model = make_pipeline(StandardScaler(with_mean=True, with_std=True), RidgeCV(alphas=alphas))
        model.fit(X_train_cov, y_train)
        y_pred = model.predict(X_test_cov)[0]
        row = {"test_index": i, "y_true": float(y_test[0]), "y_pred": float(y_pred),
               "residual": float(y_test[0] - y_pred)}
        for col in continuous_covariates + binary_covariates:
            row[col] = test_df[col].iloc[0]
        try:
            row["alpha"] = float(model.named_steps["ridgecv"].alpha_)
        except Exception:
            row["alpha"] = np.nan
        rows.append(row)

    pred_df = pd.DataFrame(rows)
    y_true, y_pred = pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy()
    metrics = {
        "n": int(len(pred_df)), "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)), "r2_loocv": float(r2_score(y_true, y_pred)),
        "pearson_r_pred_true": float(stats.pearsonr(y_true, y_pred)[0]), "pearson_p": float(stats.pearsonr(y_true, y_pred)[1]),
        "spearman_rho_pred_true": float(stats.spearmanr(y_true, y_pred)[0]), "spearman_p": float(stats.spearmanr(y_true, y_pred)[1]),
    }
    return pred_df, metrics


def simple_correlation_isobole(
    df1, df2, figsize=(12, 12), scatter_color='darkred', line_color='black',
    point_size=60, alpha=0.75, x_label=None, y_label=None,
    textbox_position='top_right', show_ci=True, save_path=None, dpi=FIGURE_DPI,
):
    """Correlation scatter used for the LOOCV actual-vs-predicted plot
    (Spearman rho always displayed, text anchored top-right) -- kept
    distinct from `simple_correlation` above, which supports
    override_r/override_p and a bottom-anchored textbox for the
    covariate-adjusted correlation panels."""
    mask = ~(df1.isna() | df2.isna())
    x, y = df1[mask], df2[mask]
    if len(x) < 2:
        raise ValueError("Need at least 2 non-NaN paired observations.")

    spearman_r, spearman_p = stats.spearmanr(x, y)
    text_x, ha = (0.02, 'left') if textbox_position == 'top_left' else (0.98, 'right')

    fig = plt.figure(figsize=figsize)
    ax = sns.regplot(
        x=x, y=y, ci=95 if show_ci else None, seed=42,
        scatter_kws={'s': point_size, 'alpha': alpha, 'color': scatter_color},
        line_kws={'linewidth': 3, 'color': line_color}
    )
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.text(text_x, 0.95, f"ρ = {spearman_r:.2f}\np = {spearman_p:.3f}",
            transform=ax.transAxes, va='top', ha=ha, fontsize=35, fontweight='bold')
    ax.set_xlabel('\n'.join(textwrap.wrap(ax.get_xlabel(), width=28)))
    ax.set_ylabel('\n'.join(textwrap.wrap(ax.get_ylabel(), width=22)))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return {'spearman_r': spearman_r, 'spearman_p': spearman_p, 'n': len(x)}


def run_isobole_analysis(df_mean_fu):
    """Isobole/dose-surface analysis (Figure 2 panels f-h) plus the isobole
    sensitivity grids (Supplementary Figure 3) and LOOCV comparison table.
    Takes `df_mean_fu` (the already-built SNc/VTA dataset -- see
    `build_snc_vta_dataset`/`main`) rather than re-reading it from disk."""
    os.makedirs(SUPPLEMENTARY_DIR, exist_ok=True)
    df = df_mean_fu.copy()

    # -------------------------------------------------------------------
    # 1. EXPLANATORY FIGURE (Figure 2f)
    # -------------------------------------------------------------------
    plot_isoboles_synthetic(os.path.join(FIGURE_DIR, 'panel_explanatory_synthetic.png'))
    print("Saved explanatory synthetic isobole figure.")

    # -------------------------------------------------------------------
    # 2. PRIMARY ISOBOLE PLOT (Figure 2g): Total_dose_decimal, faceted by
    #    dose percentile, second-degree SNc/VTA polynomial -- see
    #    PRIMARY_ISO_* constants above.
    # -------------------------------------------------------------------
    df["Age_z"] = (df["Age"] - df["Age"].mean()) / df["Age"].std(ddof=0)
    dose_col = "Total_dose_decimal"
    dose_mean, dose_sd = df[dose_col].mean(), df[dose_col].std(ddof=0)
    df["Dose_z"] = (df[dose_col] - dose_mean) / dose_sd
    dose_to_model = lambda raw: (raw - dose_mean) / dose_sd

    isos_primary = build_isos_by_dose(
        df=df, snc_perc_col="SNc_Vol_overlap_perc", vta_perc_col="VTA_Vol_overlap_perc",
        z_col=OUTCOME, dose_col=dose_col, dose_levels=PRIMARY_ISO_DOSE_LEVELS,
        covariate_cols=("Age_z", "Dose_z"), dose_to_model=dose_to_model,
        fixed_age_model=float(df["Age_z"].median()), percent_scale=100.0,
        p_star=PRIMARY_ISO_PROBABILITY, eff_method="percentile", eff_value=PRIMARY_ISO_PERCENTILE,
        degree=PRIMARY_ISO_DEGREE, grid_n=1000, levels_are_quantiles=True,
    )
    overlay_isoboles_from_iso_dict(
        isos_primary, figsize=(15, 15), line_cmap="cividis", label_fontsize=25, inline_labels=True,
        title=f"{PRIMARY_ISO_PERCENTILE:g}th percentile • Probability = {PRIMARY_ISO_PROBABILITY:g}",
        save_path=os.path.join(FIGURE_DIR, 'panel_isobole_primary.png'),
    )
    print(f"Saved primary isobole plot ({PRIMARY_ISO_PERCENTILE:g}th percentile, p*={PRIMARY_ISO_PROBABILITY:g}, "
          f"degree={PRIMARY_ISO_DEGREE}, dose facet=total-dose percentile), no patient overlay.")

    # -------------------------------------------------------------------
    # 3. SENSITIVITY GRIDS (Supplementary Figure 3): saved directly into
    #    figures/supplementary/ -- these are control/robustness checks, not
    #    Figure 2 panels, so they aren't duplicated into figures/figure2/.
    # -------------------------------------------------------------------
    def build_sensitivity_grid(dose_col_grid, dose_to_model_grid, dose_levels_grid,
                              levels_are_quantiles_grid, save_path, degree_grid):
        fig, axes = plt.subplots(2, 3, figsize=(21, 14))
        for row_axes, row_params in zip(axes, ISO_SENSITIVITY_GRID):
            for ax, (percentile, prob) in zip(row_axes, row_params):
                isos = build_isos_by_dose(
                    df=df, snc_perc_col="SNc_Vol_overlap_perc", vta_perc_col="VTA_Vol_overlap_perc",
                    z_col=OUTCOME, dose_col=dose_col_grid, dose_levels=dose_levels_grid,
                    covariate_cols=("Age_z", "Dose_z"), dose_to_model=dose_to_model_grid,
                    fixed_age_model=float(df["Age_z"].median()), percent_scale=100.0,
                    p_star=prob, eff_method="percentile", eff_value=percentile,
                    degree=degree_grid, grid_n=300, levels_are_quantiles=levels_are_quantiles_grid,
                )
                overlay_isoboles_from_iso_dict(
                    isos, ax=ax, line_cmap="cividis", label_fontsize=13, inline_labels=True,
                    title=f"{percentile:g}th percentile • P = {prob:g}",
                )
        fig.tight_layout()
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved 3x2 isobole sensitivity grid (dose facet: {dose_col_grid}) "
              f"(row 1: percentile in {[p for p, _ in ISO_SENSITIVITY_GRID[0]]} @ P={ISO_SENSITIVITY_GRID[0][0][1]:g}; "
              f"row 2: P in {[p for _, p in ISO_SENSITIVITY_GRID[1]]} @ percentile={ISO_SENSITIVITY_GRID[1][0][0]:g}), "
              "no patient overlay.")

    # Concentration-faceted grid: an alternative dose facet to the primary
    # total-dose-percentile plot above, reported as a control/robustness
    # check and not a manuscript panel.
    dose_col_conc = "Conc_decimal"
    dose_mean_conc, dose_sd_conc = df[dose_col_conc].mean(), df[dose_col_conc].std(ddof=0)
    df["Dose_z"] = (df[dose_col_conc] - dose_mean_conc) / dose_sd_conc
    dose_to_model_conc = lambda raw: (raw - dose_mean_conc) / dose_sd_conc
    observed_concentrations = sorted(df[dose_col_conc].dropna().unique())
    build_sensitivity_grid(dose_col_conc, dose_to_model_conc, observed_concentrations, False,
                          os.path.join(SUPPLEMENTARY_DIR, 'suppfig3_isobole_sensitivity_grid_concentration.png'),
                          degree_grid=1)

    dose_col_td = "Total_dose_decimal"
    dose_mean_td, dose_sd_td = df[dose_col_td].mean(), df[dose_col_td].std(ddof=0)
    df["Dose_z"] = (df[dose_col_td] - dose_mean_td) / dose_sd_td
    dose_to_model_td = lambda raw: (raw - dose_mean_td) / dose_sd_td
    build_sensitivity_grid(dose_col_td, dose_to_model_td, PRIMARY_ISO_DOSE_LEVELS, True,
                          os.path.join(SUPPLEMENTARY_DIR, 'suppfig3_isobole_sensitivity_grid_totaldose.png'),
                          degree_grid=2)

    # -------------------------------------------------------------------
    # 4. LOOCV CROSS-VALIDATION (Figure 2h)
    # -------------------------------------------------------------------
    progress("Running LOOCV cross-validation of the SNc/VTA dose-surface model...")
    print("\n" + "=" * 80)
    print("LOOCV: polynomial SNc%/VTA% surface")
    print("=" * 80)

    pred_primary, metrics_primary = loocv_isobole_regression(
        df=df, y_col=OUTCOME, percent_scale=100.0, degree=2,
        continuous_covariates=["Age", "Total_dose_decimal"], binary_covariates=[],
    )
    print(f"[Primary: Age + Total_dose_decimal] {metrics_primary}")
    simple_correlation_isobole(
        pred_primary['y_true'], pred_primary['y_pred'],
        figsize=(12, 12), scatter_color='#ffc800', line_color='black', point_size=300, alpha=1,
        x_label='Actual', y_label='Predicted', textbox_position='top_right', show_ci=True,
        save_path=os.path.join(FIGURE_DIR, 'panel_loocv_primary_scatter.png'),
    )

    # Covariate-sensitivity and concentration-alternative LOOCV variants --
    # metrics only (no dedicated scatter figure), reported alongside the
    # primary model in the comparison table below.
    pred_sens, metrics_sens = loocv_isobole_regression(
        df=df, y_col=OUTCOME, percent_scale=100.0, degree=2,
        continuous_covariates=["Age", "Total_dose_decimal", "Z_Baseline"], binary_covariates=["Sex_bin"],
    )
    print(f"[Sensitivity: + Z_Baseline, Sex_bin] {metrics_sens}")

    pred_conc, metrics_conc = loocv_isobole_regression(
        df=df, y_col=OUTCOME, percent_scale=100.0, degree=2,
        continuous_covariates=["Age", "Conc_decimal"], binary_covariates=[],
    )
    print(f"[Concentration alternative: Age + Conc_decimal] {metrics_conc}")

    # Baseline comparison: does the SNc/VTA surface add predictive value
    # over a single fused effective-dose covariate alone (no surface)?
    # Table-only -- none of these baselines get a dedicated scatter figure.
    cov_only_rows = []
    cov_only_variants = {
        'DCI_AM_vol_overlap': 'Covariate-only baseline: Age + DCI_AM (vol_overlap, no dose weighting)',
        'DCI_AM_effdose_reached': 'Covariate-only baseline: Age + DCI_AM (effdose_reached, primary)',
        'DCI_AM_effdose_conc': 'Covariate-only baseline: Age + DCI_AM (effdose_conc, robustness)',
    }
    for dci_col, model_label in cov_only_variants.items():
        pred_cov, metrics_cov = loocv_covariate_only_regression(
            df=df, y_col=OUTCOME, continuous_covariates=["Age", dci_col], binary_covariates=[],
        )
        print(f"[{model_label}, NO SNc/VTA surface] {metrics_cov}")
        cov_only_rows.append({"model": model_label, **metrics_cov})

    comparison = pd.DataFrame([
        {"model": "SNc/VTA surface + Age + Dose", **metrics_primary},
        {"model": "SNc/VTA surface + Age + Dose + Baseline + Sex", **metrics_sens},
        {"model": "SNc/VTA surface + Age + Concentration", **metrics_conc},
        *cov_only_rows,
    ])
    comparison.to_csv(ISOBOLE_LOOCV_CSV, index=False)
    print("\n" + comparison[['model', 'n', 'rmse', 'r2_loocv', 'spearman_rho_pred_true', 'spearman_p']]
          .round(4).to_string(index=False))
    print(f"\nSaved: {ISOBOLE_LOOCV_CSV}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    progress("Generating Figure 2 (SNc/VTA dose-response, isobole, and other-nuclei analyses)...")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    sns.set_context("talk")

    _require_files([FIG1_CSV, VOL_OVERLAP_CSV, VD_CSV, DOSING_XLSX, NT_XLSX])

    progress("Running SNc/VTA overlap correlations and combined dopaminergic index (DCI_AM)...")
    print("=" * 80)
    print("COMPONENT 1+3: SNc / VTA overlap correlations + combined dopaminergic index (DCI_AM)")
    print("=" * 80)
    df_mean_fu = build_snc_vta_dataset()
    print(f"n={len(df_mean_fu)} subjects (mean of Month 6/12/24 follow-up)")
    covariates_df_full = df_mean_fu[COVARIATES]
    sens_snc_vta = run_snc_vta_and_dci(df_mean_fu, covariates_df_full)
    run_covariate_contribution(df_mean_fu)
    plot_age_moderation(df_mean_fu, 'SNc', f"{AXIS_LABEL_SHORT[PRIMARY_VARIANT]} SNc", 'snc')
    plot_age_moderation(df_mean_fu, 'VTA', f"{AXIS_LABEL_SHORT[PRIMARY_VARIANT]} VTA", 'vta')
    plot_age_moderation(df_mean_fu, 'DCI_AM', f"{AXIS_LABEL_SHORT[PRIMARY_VARIANT]} Dopaminergic system",
                         'dopaminesystem')
    df_mean_fu.rename(columns={'Subject': 'Subject_ID'}).to_csv(SNC_VTA_CSV, index=False)
    print(f"Saved: {SNC_VTA_CSV}")

    progress("Running isobole / dose-surface analysis (Figure 2 panels f-h)...")
    print("\n" + "=" * 80)
    print("COMPONENT 4: isobole / dose-surface analysis (Figure 2 panels f-h)")
    print("=" * 80)
    run_isobole_analysis(df_mean_fu)

    progress("Running sensitivity analysis across other atlas-defined nuclei...")
    print("\n" + "=" * 80)
    print("COMPONENT 2: sensitivity analysis across other atlas-defined nuclei")
    print("=" * 80)
    df_nuclei = build_other_nuclei_dataset()
    print(f"Nuclei tested (excluding SNc/VTA as the primary pair): "
          f"{sorted(set(df_nuclei['Label'].unique()) - {'SNc', 'VTA'})}")

    # SNc/VTA's already-computed primary partial correlation, passed to
    # run_other_nuclei_sensitivity as extra_bar_rows (see its docstring).
    extra_bar_rows = (
        sens_snc_vta[sens_snc_vta['component'].isin(['SNc', 'VTA']) & sens_snc_vta['is_primary']]
        [['component', 'partial_r', 'partial_p', 'n']]
        .rename(columns={'component': 'nucleus'})
        .to_dict('records')
    )
    sens_other = run_other_nuclei_sensitivity(df_nuclei, extra_bar_rows=extra_bar_rows)
    # Filename/Subject ID/Patient are exact duplicates of Subject (the same
    # subject identifier, merged in separately from the Vd, dosing, and NT
    # concentration tables); keep a single identifier column.
    (df_nuclei.drop(columns=['Filename', 'Subject ID', 'Patient'])
              .rename(columns={'Subject': 'Subject_ID'})
              .to_csv(OTHER_NUCLEI_CSV, index=False))
    print(f"Saved: {OTHER_NUCLEI_CSV}")

    # -------------------------------------------------------------------
    # COMBINED SENSITIVITY / ROBUSTNESS TABLE
    # -------------------------------------------------------------------
    sensitivity_df = pd.concat([sens_snc_vta, sens_other], ignore_index=True)
    sensitivity_df.rename(columns={'component': 'nucleus'}, inplace=True)
    sensitivity_df.to_csv(SENSITIVITY_CSV, index=False)

    pd.set_option('display.width', 160)
    progress("Building predictor-variant sensitivity table...")
    print("\n" + "=" * 80)
    print(f"PREDICTOR-VARIANT SENSITIVITY TABLE (primary = {PREDICTOR_VARIANTS[PRIMARY_VARIANT][0]!r})")
    print("=" * 80)
    print(sensitivity_df[['nucleus', 'predictor_variant', 'is_primary', 'n',
                          'bivariate_r', 'bivariate_p', 'partial_r', 'partial_p']]
          .round(4).to_string(index=False))
    print(f"\nSaved: {SENSITIVITY_CSV}")
    print(f"Figures saved to: {FIGURE_DIR}")
    progress(f"Done. Figures saved to {FIGURE_DIR}, processed data saved to {PROCESSED_DIR}.")


if __name__ == '__main__':
    main()
