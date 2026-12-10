"""
figure3.py

Figure 3 -- AHBA (Allen Human Brain Atlas) transcriptomic analysis: is the
correlation between infusion-ROI DDC expression and clinical outcome
(Z_Change) larger than would be expected from the other ~16-17k genes
measured the exact same way (same ROI masks, same extraction)?

Eight test configurations are run and reported in full regardless of
outcome: bivariate and partial-correlation models, Pearson and Spearman
methods, and a low-Vd sensitivity check. Spearman is the primary method
throughout, matching the rest of the paper; Pearson equivalents are
computed and reported alongside as a reference/sensitivity check. A single
comprehensive covariate set (`COVARIATES_ALL` = Age, Sex, Baseline, Volume,
Dose) is used for every partial-correlation configuration, stated
explicitly in each config's label. Two configurations save figures: the
Gene_Norm Spearman partial correlation adjusted for `COVARIATES_ALL`
(test 04) -- Figure 3 panels d (`panel_d_ddc_hva_partial_scatter.png`) and
e (`panel_e_ddc_genomewide_specificity_null.png`) -- and its unadjusted
counterpart, the primary bivariate Spearman configuration (test 01) --
Supplementary Figure 5. Every other configuration remains table-only.

Only one dose-weighted metric is tested here: `Gene_Norm_effective`
(Conc_decimal-weighted), matching Fig2/Fig4's concentration-based
robustness check. AHBA's DDC expression map is continuous rather than a
discrete structure with a fixed volume, so `Vd` (the per-subject
resampled-voxel-count normalizer used to build `Gene_Norm`) already serves
as the "how much of the map did the infusion reach" term; a
structure-volume-weighted variant would not be a faithful analog here.

DDC ALIGNMENT vs. ANATOMICAL COVERAGE (JOINT MODEL)
------------------------------------------------------
A separate analysis tests whether DDC expression (molecular alignment)
explains outcome variance beyond anatomical coverage (SNc+VTA volume
overlap, `DCI_AM_vol_overlap` from `figure2_snc_vta_dataset.csv`), and
vice versa, using a nested-model F-test (Gene_Norm + Coverage + Dose +
covariates vs. each one-term-removed reduced model). Both terms are
rank-transformed (matching this script's Spearman convention throughout)
before fitting, so this is a non-parametric joint test that does not
assume either predictor or the outcome is normally distributed.

Gene_Norm (Gene_Expression / Vd, mean expression per voxel inside the ROI)
is the primary metric, not raw Gene_Expression: Vd tracks native infusion
volume almost exactly (see diagnostics below), so the raw sum is dominated
by ROI size rather than tissue concentration, for every gene. Dividing by
Vd removes that confound exactly, since Vd is the same voxel count that
was summed.

Computation: every gene-vs-outcome association is computed in closed form
(Frisch-Waugh-Lovell residualization, applied to ranked variables for the
Spearman partial-correlation version), so testing ~16k genes across
several covariate models takes seconds rather than per-gene statsmodels
calls. Data-quality diagnostics on the extraction (small-ROI voxel counts,
resampling fidelity) are run before any p-value is interpreted. The script
runs as a sequential pipeline: load -> diagnostics -> derived metrics -> 8
tests -> summary; helper functions operate on module-level data (`ahba`,
`subj_meta`, `SUBJECT_SETS`, `Y_SETS`, ...) populated earlier in the
script.

DEPENDENCY
----------
Reads `data/processed/figure2_snc_vta_dataset.csv`, produced by
figure2.py -- run that script first.

INPUTS
------
    data/raw/AHBA_Overlap_w_Vds.csv   -- per-subject x per-gene
        infusion-ROI expression overlap (Allen Human Brain Atlas maps),
        long format. ~750k+ rows (43 subjects x ~17k genes).
    data/processed/figure2_snc_vta_dataset.csv -- clinical/outcome data,
        from figure2.py.

OUTPUTS
-------
    figures/figure3/panel_d_ddc_hva_partial_scatter.png        -- Figure 3d
    figures/figure3/panel_e_ddc_genomewide_specificity_null.png -- Figure 3e
    figures/supplementary/suppfig5_ddc_hva_unadjusted_scatter.png
    figures/supplementary/suppfig5_ddc_genomewide_specificity_unadjusted_null.png
                                                  -- Supplementary Figure 5
    data/processed/figure3_ahba_summary.csv      -- full sensitivity/summary
                                                     table across all 8 tests
    data/processed/figure3_joint_coverage_vs_ddc.csv -- joint rank-based
                                                     nested F-test (DDC
                                                     alignment vs. anatomical
                                                     coverage), see "DDC
                                                     ALIGNMENT vs. ANATOMICAL
                                                     COVERAGE" above
"""

import os
import re
import sys
import matplotlib
matplotlib.use('Agg')  # headless/batch: never block on plt.show() across the test sweep
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
FIGURE_DIR = os.path.join(REPO_ROOT, 'figures', 'figure3')

AHBA_CSV = os.path.join(RAW_DIR, 'AHBA_Overlap_w_Vds.csv')
CLINICAL_CSV = os.path.join(PROCESSED_DIR, 'figure2_snc_vta_dataset.csv')
OUT_DIR = FIGURE_DIR
SUPPLEMENTARY_DIR = os.path.join(REPO_ROOT, 'figures', 'supplementary')

GENE_OF_INTEREST = 'DDC'
OUTCOME = 'Z_Change'
OUTCOME_LABEL = 'ΔCSF HVA (Z_adj)'   # display label matching the rest of the paper's Z_Change plots

# Single comprehensive covariate set for every partial-correlation config:
# demographic/clinical (Age, Sex, Baseline) plus physical confounds (Volume,
# Dose). Every config using it states the full list explicitly in its label
# (see COVARIATES_ALL_LABEL below) rather than implying "confounds only."
COVARIATES_ALL = ['Age', 'Sex_bin', 'Z_Baseline', 'Volume (mm3)', 'Total_dose_decimal']
COVARIATES_ALL_LABEL = 'all covariates: Age, Sex, Baseline, Volume, Dose'

ALPHA = 0.05
LOW_VD_PERCENTILE = 10   # subjects at/below this percentile of voxel count flagged as low-quality
# One-sided hypothesis: bigger DDC overlap -> bigger (more positive) Z_Change.
# If your outcome coding means "improvement = more negative", flip TAIL to 'less'.
TAIL = 'greater'

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_context("talk")


def _require_files(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s):\n  " + "\n  ".join(missing) +
            "\n\nRun figure2.py first if figure2_snc_vta_dataset.csv is missing. "
            "See README.md for the raw AHBA data file."
        )


_require_files([AHBA_CSV, CLINICAL_CSV])

# Console output is verbose by default (every tested configuration's
# statistics, printed as this script runs) -- pass --verbose/-v to see it.
# Without that flag, only short progress messages are shown.
VERBOSE = '--verbose' in sys.argv or '-v' in sys.argv
_real_print = print


def print(*args, **kwargs):
    if VERBOSE:
        _real_print(*args, **kwargs)


def progress(msg):
    _real_print(msg)


progress("Generating Figure 3 (AHBA/DDC transcriptomic analysis)...")

VALUE_COL_LABEL = {
    'Gene_Norm': 'DDC Expression',
    'Gene_Norm_effective': 'DDC Expression x Total_dose_decimal',
}


def slugify(text, maxlen=70):
    text = re.sub(r'[^A-Za-z0-9]+', '_', text)
    return text.strip('_').lower()[:maxlen]


# ---------------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------------
ahba = pd.read_csv(AHBA_CSV)
# figure2_snc_vta_dataset.csv ships with the anonymized 'Subject_ID'
# column name; renamed to 'Subject' here to match this script's own merge
# keys below.
df_merged_mean_fu = pd.read_csv(CLINICAL_CSV).rename(columns={'Subject_ID': 'Subject'})

print(f"AHBA table: {ahba.shape[0]:,} rows | {ahba['Gene_ID'].nunique():,} genes | {ahba['ID'].nunique()} subjects")
print(f"Clinical table: {df_merged_mean_fu.shape[0]} subjects")

# Sanity: exactly one row per (ID, Gene_ID). If this fails, pivoting later
# will silently aggregate/duplicate and every downstream number is suspect.
# Warn loudly and clean up rather than hard-failing, but distinguish two very
# different situations rather than blindly averaging everything:
#   1. Exact full-row duplicates (e.g. output written twice) -- drop, no ambiguity.
#   2. Duplicate (ID, Gene_ID) pairs with genuinely DIFFERENT values. If the
#      values are close (same sign, similar magnitude) it's plausibly rounding/
#      resampling noise -- average them. If they disagree sharply (opposite
#      sign or >50% relative spread) AND it happens for essentially every
#      subject, that means two distinct source map files share one gene
#      symbol -- averaging would fabricate a number that matches neither map,
#      so that gene is dropped entirely instead.
dup_counts = ahba.groupby(['ID', 'Gene_ID']).size()
dup_pairs = dup_counts[dup_counts > 1]

if len(dup_pairs) > 0:
    dup_genes = sorted(set(g for _, g in dup_pairs.index))
    print(f"WARNING: {len(dup_pairs)} (ID, Gene_ID) pair(s) are duplicated in {AHBA_CSV}, "
          f"affecting gene(s): {dup_genes}")

    n_before = len(ahba)
    ahba = ahba.drop_duplicates()
    n_exact_removed = n_before - len(ahba)
    if n_exact_removed:
        print(f"  Removed {n_exact_removed} exact duplicate row(s) (identical across all columns).")

    remaining_dups = ahba.groupby(['ID', 'Gene_ID']).size()
    remaining_dups = remaining_dups[remaining_dups > 1]

    if len(remaining_dups) > 0:
        # Only inspect the (small) duplicated subset, not the full ~750k rows.
        dup_subset = ahba.set_index(['ID', 'Gene_ID']).loc[remaining_dups.index].reset_index()

        inconsistent_genes = set()
        for (_, gene), grp in dup_subset.groupby(['ID', 'Gene_ID']):
            vals = grp['Gene_Expression'].values
            same_sign = (vals >= 0).all() or (vals <= 0).all()
            max_abs = np.abs(vals).max()
            spread_ok = max_abs == 0 or (vals.max() - vals.min()) <= 0.5 * max_abs
            if not (same_sign and spread_ok):
                inconsistent_genes.add(gene)

        if inconsistent_genes:
            print(f"  {len(inconsistent_genes)} gene(s) have duplicate rows with SUBSTANTIALLY DIFFERING "
                  f"values (different sign / >50% relative spread) -- these look like two distinct source "
                  f"map files sharing one gene symbol, not extraction noise. Dropping entirely rather than "
                  f"averaging into a fabricated composite value: {sorted(inconsistent_genes)}")
            if GENE_OF_INTEREST in inconsistent_genes:
                raise ValueError(
                    f"{GENE_OF_INTEREST} itself has inconsistent duplicate map files -- this needs manual "
                    "resolution in the upstream AHBA extraction pipeline, it cannot be safely auto-dropped."
                )
            ahba = ahba[~ahba['Gene_ID'].isin(inconsistent_genes)]

        remaining_dups = ahba.groupby(['ID', 'Gene_ID']).size()
        remaining_dups = remaining_dups[remaining_dups > 1]
        if len(remaining_dups) > 0:
            print(f"  {len(remaining_dups)} (ID, Gene_ID) pair(s) still duplicated with minor differing "
                  "values -- averaging Gene_Expression and Vd across duplicates for these.")
            ahba = ahba.groupby(['ID', 'Gene_ID'], as_index=False).agg({'Gene_Expression': 'mean', 'Vd': 'mean'})

    dup_counts = ahba.groupby(['ID', 'Gene_ID']).size()
    assert (dup_counts == 1).all(), "De-duplication failed -- duplicates remain, investigate before proceeding."
    print(f"  Resolved. {len(ahba):,} rows, {ahba['Gene_ID'].nunique():,} genes remain.")

if GENE_OF_INTEREST not in ahba['Gene_ID'].unique():
    raise ValueError(f"'{GENE_OF_INTEREST}' not found in Gene_ID -- check gene symbol/alias in the map filenames.")

# ---------------------------------------------------------------------------
# 2. MERGE CLINICAL COVARIATES
# ---------------------------------------------------------------------------
needed_clin_cols = ['Subject', OUTCOME] + list(dict.fromkeys(COVARIATES_ALL))
clin = df_merged_mean_fu[needed_clin_cols].drop_duplicates(subset='Subject')

pre_merge_ids = set(ahba['ID'].unique())
ahba = ahba.merge(clin, left_on='ID', right_on='Subject', how='inner')
dropped_ids = pre_merge_ids - set(ahba['ID'].unique())
if dropped_ids:
    print(f"WARNING: {len(dropped_ids)} AHBA subject(s) had no clinical match and were dropped: {sorted(dropped_ids)}")

subject_order = sorted(ahba['ID'].unique())
n_subj = len(subject_order)
n_genes = ahba['Gene_ID'].nunique()
print(f"After merge: {n_subj} subjects x {n_genes:,} genes")

subj_meta = ahba.drop_duplicates(subset='ID').set_index('ID').loc[subject_order]
y_full = subj_meta[OUTCOME].astype(float)

# ---------------------------------------------------------------------------
# 3. DATA-QUALITY DIAGNOSTICS (run before trusting any p-value)
# ---------------------------------------------------------------------------
progress("Running data-quality diagnostics...")
print("\n" + "=" * 80)
print("DIAGNOSTICS")
print("=" * 80)

vd_per_subject = subj_meta[['Vd', 'Volume (mm3)']].copy() if 'Vd' in ahba.columns else None
if 'Vd' not in ahba.columns:
    # Vd lives per-row in ahba (repeated per gene); pull it once per subject instead
    vd_per_subject = ahba.drop_duplicates(subset='ID').set_index('ID').loc[subject_order, ['Vd', 'Volume (mm3)']]

low_vd_thresh = vd_per_subject['Vd'].quantile(LOW_VD_PERCENTILE / 100)
low_vd_subjects = vd_per_subject.index[vd_per_subject['Vd'] <= low_vd_thresh].tolist()

print(f"Vd (resampled voxel count) range: {vd_per_subject['Vd'].min():.0f} - {vd_per_subject['Vd'].max():.0f}")
print(f"Subjects at/below the {LOW_VD_PERCENTILE}th percentile of Vd "
      f"(<= {low_vd_thresh:.0f} voxels): {low_vd_subjects}")

# Does the coarse, nearest-neighbor-resampled voxel count still track the
# true native infusion volume? If not, resampling onto the gene-map grid is
# destroying spatial resolution and every per-voxel-mean measure downstream
# inherits that noise -- for every gene, not just DDC.
r_vd_vol, p_vd_vol = stats.pearsonr(vd_per_subject['Vd'], vd_per_subject['Volume (mm3)'])
print(f"\ncorr(Vd_resampled, native Volume mm3): r={r_vd_vol:.3f}, p={p_vd_vol:.2e}")
if r_vd_vol < 0.8:
    print("  -> WEAK agreement: resampling to the gene-map grid may be losing real spatial information.")
else:
    print("  -> Resampled voxel count tracks native volume well; the extraction grid is not the bottleneck.")


ddc_n = (ahba['Gene_ID'] == GENE_OF_INTEREST).sum()
print(f"\n{GENE_OF_INTEREST}: {ddc_n} rows (expected {n_subj})")

# Low-Vd exclusion set, computed once here and reused by the sensitivity configs below.
keep_subjects = [s for s in subject_order if s not in low_vd_subjects]
y_restricted = subj_meta.loc[keep_subjects, OUTCOME].astype(float)

SUBJECT_SETS = {'full': subject_order, 'restricted': keep_subjects}
Y_SETS = {'full': y_full, 'restricted': y_restricted}

# ---------------------------------------------------------------------------
# 4. DERIVED METRICS (same definitions used throughout the paper)
# ---------------------------------------------------------------------------
ahba['Gene_Norm'] = ahba['Gene_Expression'] / ahba['Vd']                              # per-voxel mean (size-independent by construction)
ahba['Gene_Norm_effective'] = ahba['Gene_Norm'] * ahba['Total_dose_decimal']  # dose-weighted analog of Gene_Norm, the primary analysis metric throughout

# ---------------------------------------------------------------------------
# 5. CORE STATS (vectorized across all genes at once)
# ---------------------------------------------------------------------------

_gm_cache = {}


def get_gene_matrix(value_col, subjects_key):
    """Pivot to a (n_subjects x n_genes) matrix for `value_col`, cached per
    (value_col, subjects_key) since several test configs reuse the same one."""
    cache_key = (value_col, subjects_key)
    if cache_key not in _gm_cache:
        subjects = SUBJECT_SETS[subjects_key]
        pivot = ahba.pivot(index='ID', columns='Gene_ID', values=value_col)
        _gm_cache[cache_key] = pivot.loc[subjects]
    return _gm_cache[cache_key]


def bivariate_corr_all_genes(gene_matrix, y, method='pearson'):
    """
    Vectorized Pearson (or Spearman, via ranks) correlation of every gene
    column against y. Returns (r: Series, p: Series) indexed by Gene_ID.
    """
    X = gene_matrix.values.astype(float)
    yv = np.asarray(y, dtype=float)

    if method == 'spearman':
        X = pd.DataFrame(X).rank(axis=0).values
        yv = pd.Series(yv).rank().values

    Xc = X - np.nanmean(X, axis=0, keepdims=True)
    yc = yv - np.nanmean(yv)

    num = Xc.T @ yc
    denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num / denom

    n = len(yv)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = r * np.sqrt((n - 2) / (1 - r ** 2))
    p = 2 * stats.t.sf(np.abs(t), df=n - 2)

    return (pd.Series(r, index=gene_matrix.columns, name='r'),
            pd.Series(p, index=gene_matrix.columns, name='p'))


def partial_corr_all_genes(gene_matrix, y, covariates_df, method='pearson'):
    """
    Partial correlation of every gene column with y, controlling for
    `covariates_df`, via Frisch-Waugh-Lovell: residualize y and every gene
    column on [intercept, covariates], then correlate the residuals.
    Equivalent to the coefficient/p-value on the gene term in
    y ~ gene + covariates, but computed once for all genes simultaneously.

    method='spearman' rank-transforms y, the covariates, and every gene
    column (each independently, across subjects) before doing the same
    residualization -- the standard way to get a rank/Spearman-flavored
    partial correlation (as in e.g. pingouin's partial_corr(method='spearman')).
    """
    X = gene_matrix.values.astype(float)
    Z_raw = covariates_df.values.astype(float)
    yv = np.asarray(y, dtype=float)

    if method == 'spearman':
        X = pd.DataFrame(X).rank(axis=0).values
        Z_raw = pd.DataFrame(Z_raw).rank(axis=0).values
        yv = pd.Series(yv).rank().values

    Z = np.column_stack([np.ones(len(yv)), Z_raw])
    Q, _ = np.linalg.qr(Z)

    def residualize(M):
        return M - Q @ (Q.T @ M)

    y_resid = residualize(yv.reshape(-1, 1)).ravel()
    X_resid = residualize(X)

    num = X_resid.T @ y_resid
    denom = np.sqrt((X_resid ** 2).sum(axis=0) * (y_resid ** 2).sum())
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num / denom

    n = len(y)
    k = Z.shape[1]           # intercept + covariates
    df_resid = n - k - 1     # minus 1 more for the gene term itself
    with np.errstate(divide='ignore', invalid='ignore'):
        t = r * np.sqrt(df_resid / (1 - r ** 2))
    p = 2 * stats.t.sf(np.abs(t), df=df_resid)

    return (pd.Series(r, index=gene_matrix.columns, name='partial_r'),
            pd.Series(p, index=gene_matrix.columns, name='partial_p'))


def residualize_series(series, covariates_df):
    """Residualize a single series on [intercept, covariates] via OLS (FWL).
    Used only for the DDC-specific scatter plots of partial-correlation
    configs, so the plotted relationship matches what the partial-correlation
    test actually measured."""
    Z = np.column_stack([np.ones(len(series)), covariates_df.values.astype(float)])
    Q, _ = np.linalg.qr(Z)
    v = series.values.astype(float).reshape(-1, 1)
    resid = v - Q @ (Q.T @ v)
    return pd.Series(resid.ravel(), index=series.index)


def evaluate_against_background(r_series, gene_of_interest, label, tail=TAIL):
    """
    Locate `gene_of_interest` within the empirical distribution of all other
    genes' r values. Reports both the pre-specified one-sided test (does DDC
    show a MORE POSITIVE correlation than background?) and a two-sided
    |r| version for transparency.
    """
    r_series = r_series.dropna()
    if gene_of_interest not in r_series.index:
        print(f"[{label}] {gene_of_interest} missing/NaN -- skipped")
        return None

    ddc_r = r_series[gene_of_interest]
    background = r_series.drop(index=gene_of_interest)
    n_bg = len(background)

    if tail == 'greater':
        n_exceed = int((background >= ddc_r).sum())
    else:
        n_exceed = int((background <= ddc_r).sum())
    percentile = 100 * (1 - n_exceed / n_bg)
    empirical_p = (n_exceed + 1) / (n_bg + 1)

    n_exceed_abs = int((background.abs() >= abs(ddc_r)).sum())
    empirical_p_twosided = (n_exceed_abs + 1) / (n_bg + 1)

    passed = empirical_p < ALPHA
    print(f"[{label}]")
    print(f"    {gene_of_interest} R={ddc_r:.4f} | percentile={percentile:.2f} | "
          f"one-sided empirical p={empirical_p:.4f} | two-sided empirical p={empirical_p_twosided:.4f} | "
          f"n_genes={n_bg + 1} | {'SIGNIFICANT' if passed else 'not significant'} (alpha={ALPHA})")

    return dict(label=label, ddc_r=ddc_r, percentile=percentile,
                empirical_p_one_sided=empirical_p, empirical_p_two_sided=empirical_p_twosided,
                n_genes=n_bg + 1, significant=passed, background=background)


def plot_null_distribution(result, gene_of_interest, save_name, xlabel='R (adj.)', out_dir=OUT_DIR):
    if result is None:
        return
    # seaborn's context is global, mutable state -- simple_correlation() (called
    # for the DDC scatter of the previous test) leaves it set to "poster", which
    # would otherwise bleed into this histogram's fonts/legend and make them
    # oversized. Reset explicitly every time so this plot's styling never
    # depends on call order.
    sns.set_context("talk")

    background = result['background']
    threshold = np.percentile(background, 95)

    plt.figure(figsize=(10, 6))
    ax = sns.histplot(background, kde=True, color='gray', alpha=0.6, edgecolor='black')
    ax.axvline(result['ddc_r'], color='#214e7e', linestyle='--', linewidth=3,
               label=f"{gene_of_interest} (R={result['ddc_r']:.2f})")
    ax.axvline(threshold, color='black', linestyle=':', linewidth=2,
               label=f'95th percentile (R={threshold:.2f})')
    ax.set_xlabel(xlabel)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, save_name), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# simple_correlation -- visualizes DDC's own (raw or covariate-adjusted)
# relationship with outcome for each tested configuration that gets a figure.
# ---------------------------------------------------------------------------
def simple_correlation(
    df1,
    df2,
    figsize=(12, 12),
    scatter_color='darkred',
    line_color='black',
    point_size=60,
    alpha=0.75,
    x_label=None,
    y_label=None,
    textbox_position='top_right',
    show_ci=True,
    y_break=None,   # tuple like (-2.2, -1.8, 0, 2.5)
    display_method='spearman',   # which stat to show in the textbox: 'pearson' or 'spearman'
    override_r=None,             # if given (with override_p), show these instead of a recomputed stat --
    override_p=None,             # use this to guarantee the plot matches an externally-computed test result
    label_fontsize=36,
):
    """
    Correlation plot with optional broken y-axis.

    Parameters
    ----------
    df1, df2 : pandas Series
        Input data.
    y_break : tuple or None
        If None, standard plot.
        If tuple, format must be:
            (lower_ylim_min, lower_ylim_max, upper_ylim_min, upper_ylim_max)
    display_method : 'pearson' or 'spearman'
        Which correlation is shown in the textbox (labeled 'r' or 'ρ'
        accordingly). Both are always computed on df1/df2 and returned
        regardless of this choice.
    override_r, override_p : float or None
        If both are given, these exact values are displayed instead of the
        pearson/spearman stat computed here from df1/df2. Use this when df1/df2
        have been transformed (e.g. rank-transformed for a Spearman partial
        correlation) such that a plain pearsonr/spearmanr on them would not
        reproduce the statistic actually being reported elsewhere.
    label_fontsize : axis label font size, set explicitly rather than left
        to inherit the poster context's default (36pt at font_scale=1.5) --
        at that size even a short single-line label can run wider than a
        12x12 figure and get silently clipped on save (bbox_inches='tight'
        does not reliably expand to catch this). Tick labels and the r/p
        textbox keep the full poster size.
    """

    # --- Style ---
    sns.set_context("poster", font_scale=1.5)

    # Align and drop NaNs
    mask = ~(df1.isna() | df2.isna())
    x = df1[mask]
    y = df2[mask]

    if len(x) < 2:
        raise ValueError("Need at least 2 non-NaN paired observations.")

    # Stats
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)

    if override_r is not None and override_p is not None:
        disp_r, disp_p = override_r, override_p
    elif display_method == 'pearson':
        disp_r, disp_p = pearson_r, pearson_p
    elif display_method == 'spearman':
        disp_r, disp_p = spearman_r, spearman_p
    else:
        raise ValueError("display_method must be 'pearson' or 'spearman'")
    disp_symbol = 'r' if display_method == 'pearson' else 'ρ'


    # ------------------------------------------------------------------
    # STANDARD PLOT
    # ------------------------------------------------------------------
    if y_break is None:
        plt.figure(figsize=figsize)

        ax = sns.regplot(
            x=x,
            y=y,
            ci=95 if show_ci else None, seed=42,
            scatter_kws={'s': point_size, 'alpha': alpha, 'color': scatter_color},
            line_kws={'linewidth': 3, 'color': line_color}
        )

        if x_label:
            ax.set_xlabel(x_label, fontsize=label_fontsize)
        if y_label:
            ax.set_ylabel(y_label, fontsize=label_fontsize)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_axisbelow(True)

        ax.text(
            0.98, 0.05,
            f"{disp_symbol} = {disp_r:.2f}\np = {disp_p:.3f}",
            transform=ax.transAxes,
            va='bottom',
            ha='right',
            fontsize=35,
            fontweight='bold'
        )

        plt.tight_layout()

    # ------------------------------------------------------------------
    # BROKEN Y-AXIS PLOT
    # ------------------------------------------------------------------
    else:
        if len(y_break) != 4:
            raise ValueError(
                "y_break must be a tuple of 4 values: "
                "(lower_ylim_min, lower_ylim_max, upper_ylim_min, upper_ylim_max)"
            )

        lower_ymin, lower_ymax, upper_ymin, upper_ymax = y_break

        fig, (ax_top, ax_bottom) = plt.subplots(
            2, 1,
            sharex=True,
            figsize=figsize,
            gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05}
        )

        reg_kwargs = dict(
            x=x,
            y=y,
            ci=95 if show_ci else None, seed=42,
            scatter_kws={'s': point_size, 'alpha': alpha, 'color': scatter_color},
            line_kws={'linewidth': 3, 'color': line_color}
        )

        sns.regplot(ax=ax_top, **reg_kwargs)
        sns.regplot(ax=ax_bottom, **reg_kwargs)

        ax_top.set_ylim(upper_ymin, upper_ymax)
        ax_bottom.set_ylim(lower_ymin, lower_ymax)

        if y_label:
            ax_top.set_ylabel(y_label, fontsize=label_fontsize)
            ax_bottom.set_ylabel("")
        if x_label:
            ax_bottom.set_xlabel(x_label, fontsize=label_fontsize)
        else:
            ax_bottom.set_xlabel(ax_bottom.get_xlabel())

        ax_top.set_xlabel("")

        for ax in [ax_top, ax_bottom]:
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.set_axisbelow(True)

        ax_top.spines['bottom'].set_visible(False)
        ax_bottom.spines['top'].set_visible(False)

        ax_top.tick_params(labeltop=False, bottom=False)
        ax_bottom.tick_params(top=False)

        ax_bottom.text(
            0.98, 0.05,
            f"{disp_symbol} = {disp_r:.2f}\np = {disp_p:.3f}",
            transform=ax_bottom.transAxes,
            va='bottom',
            ha='right',
            fontsize=35,
            fontweight='bold'
        )

        plt.tight_layout()

    return {
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p
    }


def plot_ddc_simple_correlation(cfg, save_name, out_dir=OUT_DIR):
    """
    DDC-only simple_correlation scatter for one test config, in the exact
    style used throughout the paper:
        simple_correlation(test['Gene_Norm'], test['Z_Change'], figsize=(12, 12),
                            scatter_color='#214e7e', line_color='black',
                            point_size=300, alpha=1, x_label='DDC Expression',
                            y_label='ΔCSF HVA', textbox_position='top_right',
                            show_ci=True)

    For bivariate configs this plots DDC's raw values vs. the raw outcome.
    For partial-correlation configs, both are first residualized on the same
    covariates used in that test (Frisch-Waugh-Lovell), so the scatter matches
    what the reported partial-correlation p-value actually measured.

    The textbox always shows the SAME method (Pearson or Spearman) as the
    underlying test, and the SAME exact number as the null-distribution plot:
    rather than letting simple_correlation recompute its own stat from the
    plotted data (which, for a Spearman partial-correlation config, is NOT a
    plain pearsonr/spearmanr on the residuals -- see partial_corr_all_genes),
    the displayed r/p is computed by feeding just the DDC column through the
    exact same bivariate_corr_all_genes / partial_corr_all_genes functions
    used for the null distribution, and passed in as an override.
    """
    subjects = SUBJECT_SETS[cfg['subjects']]
    y = Y_SETS[cfg['subjects']]

    gm = get_gene_matrix(cfg['value_col'], cfg['subjects'])
    ddc_only = gm[[GENE_OF_INTEREST]]  # single-column matrix -> reuses the exact test statistic, guaranteed match
    ddc_x = gm[GENE_OF_INTEREST]

    x_label = VALUE_COL_LABEL.get(cfg['value_col'], cfg['value_col'])
    y_label = OUTCOME_LABEL

    if cfg['covariates'] is not None:
        cov_df = subj_meta.loc[subjects, cfg['covariates']]
        r_exact, p_exact = partial_corr_all_genes(ddc_only, y.values, cov_df, method=cfg['method'])
        # Visualization: raw-value FWL residuals (consistent visual style
        # regardless of Pearson vs. Spearman method); the displayed number
        # above is overridden to the exact rank-aware statistic when needed.
        plot_x = residualize_series(ddc_x, cov_df)
        plot_y = residualize_series(y, cov_df)
        x_label += ' (adj.)'
        y_label += ' (adj.)'
    else:
        r_exact, p_exact = bivariate_corr_all_genes(ddc_only, y.values, method=cfg['method'])
        plot_x = ddc_x
        plot_y = y

    override_r = r_exact[GENE_OF_INTEREST]
    override_p = p_exact[GENE_OF_INTEREST]

    simple_correlation(
        plot_x, plot_y,
        figsize=(12, 12),
        scatter_color='#214e7e',
        line_color='black',
        point_size=300,
        alpha=1,
        x_label=x_label,
        y_label=y_label,
        textbox_position='top_right',
        show_ci=True,
        display_method=cfg['method'],
        override_r=override_r,
        override_p=override_p,
    )
    # Labels are kept short (VALUE_COL_LABEL entries + a terse " (adj.)"
    # suffix) and simple_correlation sets an explicit label_fontsize, so they
    # fit on one line at publication font sizes -- no multi-line wrapping.
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, save_name), dpi=150, bbox_inches='tight')
    plt.close(fig)


def run_test(cfg, test_idx, save_names=None, out_dir=OUT_DIR):
    """Run one (bivariate or partial) correlation test across all genes,
    evaluate DDC against the background, and (only if save_names is given)
    save the null-distribution plot and the DDC-only simple_correlation
    scatter for it.

    save_names defaults to None: every config is fully computed and
    reported in the summary table/console output, but only the configs
    that ship a figure (Figure 3d/e, Supplementary Figure 5) pass an
    explicit (scatter_filename, null_filename) pair, written to out_dir."""
    subjects_key = cfg['subjects']
    y = Y_SETS[subjects_key]
    gm = get_gene_matrix(cfg['value_col'], subjects_key)

    if cfg['covariates'] is None:
        r_series, _ = bivariate_corr_all_genes(gm, y.values, method=cfg['method'])
    else:
        cov_df = subj_meta.loc[SUBJECT_SETS[subjects_key], cfg['covariates']]
        r_series, _ = partial_corr_all_genes(gm, y.values, cov_df, method=cfg['method'])

    res = evaluate_against_background(r_series, GENE_OF_INTEREST, cfg['label'])
    if res is None:
        return None

    if save_names is not None:
        scatter_name, null_name = save_names
        os.makedirs(out_dir, exist_ok=True)
        xlabel = 'R' if cfg['covariates'] is None else 'R (adj.)'
        plot_null_distribution(res, GENE_OF_INTEREST, null_name, xlabel=xlabel, out_dir=out_dir)
        plot_ddc_simple_correlation(cfg, scatter_name, out_dir=out_dir)

    return res


# ---------------------------------------------------------------------------
# 6. TEST CONFIGURATIONS
#
# Eight configurations in total, covering bivariate and partial-correlation
# models, Pearson and Spearman methods, dose weighting, and a low-Vd
# sensitivity check. Gene_Norm (Vd-normalized) is used as the metric in
# every configuration below. COVARIATES_ALL is the only covariate set used
# in any partial-correlation configuration below (see its definition above
# for the covariate-labeling convention).
# ---------------------------------------------------------------------------
PRIMARY_CONFIGS = [
    dict(label='Gene_Norm | Spearman (Vd-normalized)',
         value_col='Gene_Norm', method='spearman', covariates=None, subjects='full'),
]

VALIDATION_BIVARIATE_CONFIGS = [
    dict(label='Gene_Norm | Pearson (Vd-normalized)',
         value_col='Gene_Norm', method='pearson', covariates=None, subjects='full'),
]

VALIDATION_PARTIAL_CONFIGS = [
    dict(label=f'Gene_Norm | partial r (Pearson), {COVARIATES_ALL_LABEL}',
         value_col='Gene_Norm', method='pearson', covariates=COVARIATES_ALL, subjects='full'),
    dict(label=f'Gene_Norm | partial rho (Spearman), {COVARIATES_ALL_LABEL}',
         value_col='Gene_Norm', method='spearman', covariates=COVARIATES_ALL, subjects='full'),
]

VALIDATION_DOSE_EFFECTIVE_CONFIGS = [
    dict(label='Gene_Norm x Total_Dose_decimal | Pearson',
         value_col='Gene_Norm_effective', method='pearson', covariates=None, subjects='full'),
    dict(label='Gene_Norm x Total_Dose_decimal | Spearman',
         value_col='Gene_Norm_effective', method='spearman', covariates=None, subjects='full'),
]

SENSITIVITY_CONFIGS = [
    dict(label='Gene_Norm | Spearman, low-Vd subjects excluded',
         value_col='Gene_Norm', method='spearman', covariates=None, subjects='restricted'),
    dict(label='Gene_Norm | Pearson, low-Vd subjects excluded',
         value_col='Gene_Norm', method='pearson', covariates=None, subjects='restricted'),
]

all_results = []
test_idx = 0

# --- PRIMARY --- (computed and reported in the summary table; its figures
# are Supplementary Figure 5, the unadjusted counterpart of Figure 3d/e)
progress("Running primary analysis...")
print("\n" + "=" * 80)
print("PRIMARY ANALYSIS")
print("=" * 80)
primary = None
for cfg in PRIMARY_CONFIGS:
    test_idx += 1
    res = run_test(cfg, test_idx,
                   save_names=('suppfig5_ddc_hva_unadjusted_scatter.png',
                               'suppfig5_ddc_genomewide_specificity_unadjusted_null.png'),
                   out_dir=SUPPLEMENTARY_DIR)
    if res:
        primary = res
        all_results.append(res)

# --- VALIDATION --- (computed and reported in the summary table; a figure
# is saved only for the Spearman partial-correlation config -- see below)
progress("Running validation analyses and generating figures...")
print("\n" + "=" * 80)
print("VALIDATION ANALYSES")
print("=" * 80)
for cfg in VALIDATION_BIVARIATE_CONFIGS:
    test_idx += 1
    res = run_test(cfg, test_idx)
    if res:
        all_results.append(res)

for cfg in VALIDATION_PARTIAL_CONFIGS:
    test_idx += 1
    # Gene_Norm's Spearman partial correlation (all covariates) is the
    # pre-specified confirmatory configuration -- Spearman is this script's
    # primary method throughout, and partial correlation with the full
    # covariate set is the most complete model -- so it is the
    # configuration that ships Figure 3 panels d/e. The Pearson
    # partial config stays table-only, matching every other reference/
    # validation config.
    save_names = ('panel_d_ddc_hva_partial_scatter.png',
                  'panel_e_ddc_genomewide_specificity_null.png') if cfg['method'] == 'spearman' else None
    res = run_test(cfg, test_idx, save_names=save_names)
    if res:
        all_results.append(res)

for cfg in VALIDATION_DOSE_EFFECTIVE_CONFIGS:
    test_idx += 1
    res = run_test(cfg, test_idx)
    if res:
        all_results.append(res)

# --- SENSITIVITY --- (computed and reported in the summary table; no figures)
progress("Running sensitivity check (low-Vd subject exclusion)...")
print("\n" + "=" * 80)
print("SENSITIVITY CHECK: low-Vd subject exclusion")
print("=" * 80)
print(f"Excluding {len(low_vd_subjects)} low-Vd subject(s), n={len(keep_subjects)} remain: {low_vd_subjects}")
for cfg in SENSITIVITY_CONFIGS:
    test_idx += 1
    res = run_test(cfg, test_idx)
    if res:
        all_results.append(res)

if primary is not None and primary['significant']:
    print("\nNote: primary result reached significance in the full sample; the sensitivity "
          "check above reports whether that holds with low-Vd subjects excluded (see 'primary, "
          "sensitivity' row), regardless of outcome.")

# ---------------------------------------------------------------------------
# 6b. JOINT MODEL: DOES DDC ALIGNMENT ADD VALUE BEYOND ANATOMICAL COVERAGE
#     (AND VICE VERSA)? -- see module docstring.
#
# Nested-model F-test on rank-transformed OLS fits (see _nested_f_test
# below), testing whether each predictor improves the model once the
# other predictor, dose, and covariates are already included.
# ---------------------------------------------------------------------------
progress("Running joint model: DDC alignment vs. anatomical coverage...")
print("\n" + "=" * 80)
print("JOINT MODEL: DDC ALIGNMENT vs. ANATOMICAL COVERAGE (SNc+VTA %overlap)")
print("=" * 80)

COVERAGE_COL = 'DCI_AM_vol_overlap'
# DDC's own Gene_Norm value per subject -- pulled from the same gene matrix
# used throughout this script (get_gene_matrix), not re-derived, so this
# joint test uses the exact same DDC values as every partial-correlation
# configuration above.
ddc_per_subject = get_gene_matrix('Gene_Norm', 'full')[[GENE_OF_INTEREST]].reset_index()
ddc_per_subject.columns = ['Subject', 'DDC_Gene_Norm']

joint_df = df_merged_mean_fu[['Subject', OUTCOME, COVERAGE_COL, 'Total_dose_decimal'] +
                             [c for c in COVARIATES_ALL if c != 'Total_dose_decimal']].drop_duplicates(subset='Subject')
joint_df = joint_df.merge(ddc_per_subject, on='Subject', how='inner')

joint_covariates = [c for c in COVARIATES_ALL if c != 'Total_dose_decimal']


def _rank_design(data, predictors, covariates):
    cols = [OUTCOME] + predictors + covariates
    d = data[cols].copy()
    continuous = [c for c in cols if c != 'Sex_bin']
    for c in continuous:
        d[c] = d[c].rank()
    X = sm.add_constant(d[predictors + covariates])
    y = d[OUTCOME]
    return y, X


def _fit_rank_ols(data, predictors, covariates):
    y, X = _rank_design(data, predictors, covariates)
    return sm.OLS(y, X).fit()


def _nested_f_test(reduced, full):
    """Classical nested-model F-test on (RSS, df_resid) -- exact at any n
    (unlike an asymptotic AIC/LRT comparison)."""
    rss_r, df_r = reduced.ssr, reduced.df_resid
    rss_f, df_f = full.ssr, full.df_resid
    df_num = df_r - df_f
    df_den = df_f
    f_stat = ((rss_r - rss_f) / df_num) / (rss_f / df_den)
    p_val = 1 - stats.f.cdf(f_stat, df_num, df_den)
    return dict(f=f_stat, p=p_val, df_num=df_num, df_den=df_den)


full_model = _fit_rank_ols(joint_df, ['DDC_Gene_Norm', COVERAGE_COL, 'Total_dose_decimal'], joint_covariates)
reduced_no_ddc = _fit_rank_ols(joint_df, [COVERAGE_COL, 'Total_dose_decimal'], joint_covariates)
reduced_no_coverage = _fit_rank_ols(joint_df, ['DDC_Gene_Norm', 'Total_dose_decimal'], joint_covariates)

res_ddc_adds = _nested_f_test(reduced_no_ddc, full_model)
res_coverage_adds = _nested_f_test(reduced_no_coverage, full_model)

print(f"n = {len(joint_df)}")
print(f"Does DDC alignment add value beyond anatomical coverage (+dose+covariates)? "
      f"F({res_ddc_adds['df_num']:.0f},{res_ddc_adds['df_den']:.0f})={res_ddc_adds['f']:.3f}, "
      f"p={res_ddc_adds['p']:.4f}, "
      f"deltaR2={full_model.rsquared - reduced_no_ddc.rsquared:+.4f}")
print(f"Does anatomical coverage add value beyond DDC alignment (+dose+covariates)? "
      f"F({res_coverage_adds['df_num']:.0f},{res_coverage_adds['df_den']:.0f})={res_coverage_adds['f']:.3f}, "
      f"p={res_coverage_adds['p']:.4f}, "
      f"deltaR2={full_model.rsquared - reduced_no_coverage.rsquared:+.4f}")

joint_results_df = pd.DataFrame([
    dict(comparison='DDC alignment beyond anatomical coverage', n=len(joint_df),
         f_stat=res_ddc_adds['f'], df_num=res_ddc_adds['df_num'], df_den=res_ddc_adds['df_den'],
         p=res_ddc_adds['p'], delta_r2=full_model.rsquared - reduced_no_ddc.rsquared),
    dict(comparison='Anatomical coverage beyond DDC alignment', n=len(joint_df),
         f_stat=res_coverage_adds['f'], df_num=res_coverage_adds['df_num'], df_den=res_coverage_adds['df_den'],
         p=res_coverage_adds['p'], delta_r2=full_model.rsquared - reduced_no_coverage.rsquared),
])
joint_results_path = os.path.join(PROCESSED_DIR, 'figure3_joint_coverage_vs_ddc.csv')
joint_results_df.to_csv(joint_results_path, index=False)
print(f"\nSaved: {joint_results_path}")

# ---------------------------------------------------------------------------
# 7. SUMMARY
# ---------------------------------------------------------------------------
progress("Building summary table...")
print("\n" + "=" * 80)
print("SUMMARY (sorted by one-sided empirical p)")
print("=" * 80)

summary_df = pd.DataFrame([
    {k: v for k, v in r.items() if k != 'background'} for r in all_results
]).sort_values('empirical_p_one_sided')

pd.set_option('display.width', 160)
pd.set_option('display.max_colwidth', 70)
print(summary_df.to_string(index=False))

summary_path = os.path.join(PROCESSED_DIR, 'figure3_ahba_summary.csv')
summary_df.to_csv(summary_path, index=False)
print(f"\nSummary table saved to: {summary_path}")
print(f"Figures saved to: {OUT_DIR} (panels d/e, from the Gene_Norm Spearman partial "
      f"correlation. All {test_idx} tested configurations are reported in the summary "
      f"table above.)")

n_significant = int(summary_df['significant'].sum())
print(f"\n{n_significant} / {len(summary_df)} tested configurations reached p < {ALPHA}.")
if n_significant == 0:
    print("None of the tested configurations support DDC standing out from the rest of the "
          "transcriptome under this ROI-extraction pipeline. This is reported directly, "
          "alongside the measurement-resolution diagnostic printed above as possible context "
          "(small-ROI effects on the Vd-vs-native-volume relationship).")

progress(f"Done. Figures saved to {OUT_DIR}, summary table saved to {summary_path}.")
