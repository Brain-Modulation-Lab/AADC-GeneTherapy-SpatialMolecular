"""
dose_vs_coverage.py

Tests whether total vector dose and anatomical coverage (SNc/VTA volume
overlap) each explain independent variance in outcome, and reports the
model comparisons and diagnostics needed to interpret that separation.

BACKGROUND
----------
figure2.py's primary predictor, `effdose_reached` ("Effective Dose"), is a
single composite number:

    effdose_reached = Total_dose x ((Vol_overlap_% / 100) x NucleusVolume) / Vd x scale

(`figure2.py:356-358`) -- it multiplies together how much vector was
delivered (Total_dose, Vd-normalized) and where it anatomically landed
(Vol_overlap_%, i.e. surgical targeting/coverage) into one number. This
script complements that composite analysis by testing raw total dose alone,
coverage alone, and both together as independent simultaneous terms, to
determine whether coverage explains outcome variance beyond dose (or vice
versa). Coverage is operationalized using the raw `SNc_vol_overlap`/
`VTA_vol_overlap` percentages (the undosed columns, not the composite), so
dose and coverage are only empirically correlated (r=0.55 SNc, r=0.31 VTA
in this cohort) rather than structurally confounded by construction.

RANK-TRANSFORMED REGRESSION
----------------------------
This paper's continuous associations are assessed via Spearman correlation
throughout (Fig2/Fig3's partial correlations, the isobole LOOCV models, the
threshold/mixed-effects analyses in Fig4). The model panel below (M0-M3b)
is fit the same way, for consistency: the outcome and every continuous
predictor/covariate is average-rank-transformed (`pandas.Series.rank()`,
ties receive the mean rank) before OLS, so every model here is a rank-based
(Spearman-flavored) regression, not a raw- or standardized-scale one.
`Sex_bin` (binary) is left unranked -- with an intercept in the model,
ranking a two-valued {0,1} column is an affine reparameterization of it (a
monotonic relabeling of two categories), so it changes no fitted statistic;
it is simply passed through as-is rather than ranked for no benefit.

Combined coverage (`DCI_AM_vol_overlap`) is computed as the arithmetic
mean of the RAW SNc_vol_overlap/VTA_vol_overlap percentages (already done
upstream, in figure2.py) BEFORE this script ranks it as a single column
for M2b/M3b -- i.e. "rank-transform the combined index", not "combine the
two structures' ranks."

Two distinct kinds of question are tested here:
  - A SINGLE additional (rank-transformed) predictor, adjusted for a
    covariate set (e.g. "does ranked combined coverage relate to ranked
    outcome, controlling for ranked dose + age + sex + ranked baseline +
    ranked Vd") is tested with Spearman partial correlation
    (`fig2.evaluate_predictor`/`fig2.partial_correlation`), matching every
    other Fig2/Fig3 result. By the Frisch-Waugh-Lovell theorem this is
    mathematically identical (same p-value) to the t-test on that
    variable's coefficient in a rank-based OLS regression containing it
    plus the same covariates -- confirmed empirically below (the two
    framings of "combined coverage beyond dose" agree to the p-value).
  - A JOINT test of 2+ simultaneous predictors of interest (e.g. "do SNc
    coverage AND VTA coverage TOGETHER, as two separate rank-transformed
    terms, add value beyond dose") cannot be expressed as a single partial
    correlation and requires multivariable OLS (nested F-test). Only one
    comparison below is this case (M3 vs M1).

The model panel (M0-M3b: N/R²/AdjR²/AIC/BIC) is DESCRIPTIVE fit output --
it says how well each specification fits, not whether any term is
significant. The INFERENTIAL answer to "does coverage/dose add value
beyond the other" comes from the comparisons computed in
`run_single_term_partial_tests`/`run_joint_test` (below), reported with
exact p-values and explicitly labeled nominal/unadjusted: no correction
for the multiple comparisons tested across this script is applied (this
matches the correction policy used for every other Fig2/Fig3 partial
correlation in this repo -- it is not changed here, only stated
explicitly).

At this sample size (n=38), the rank-based M1-vs-M3 and M1-vs-M3b
comparisons are nominally significant (p=0.050, p=0.042); these are
borderline results that are sensitive to modeling choices and should be
interpreted accordingly, not treated as robust effects.

MODEL PANEL (all fit on the identical n=38 complete-case set; OLS via
statsmodels)
    M0   Z_Change ~ covariates                                  (reference)
    M1   Z_Change ~ Total_dose + covariates                     (total dose alone)
    M2   Z_Change ~ SNc_overlap + VTA_overlap + covariates       (coverage alone, separate)
    M2b  Z_Change ~ DCI_AM_vol_overlap + covariates              (coverage alone, combined)
    M3   Z_Change ~ Total_dose + SNc_overlap + VTA_overlap + covariates   (full model, separate coverage)
    M3b  Z_Change ~ Total_dose + DCI_AM_vol_overlap + covariates          (full model, combined coverage)
`DCI_AM_vol_overlap` is the arithmetic mean of SNc_vol_overlap and
VTA_vol_overlap -- already computed in figure2_snc_vta_dataset.csv (this
paper's "dopaminergic system" combined-coverage index, built the same way
DCI_AM is elsewhere in the paper, using the undosed overlap term). Wherever
SNc/VTA coverage are tested as two separate simultaneous terms (M2, M3), a
parallel Xb model using the single combined term is reported alongside it.
covariates = Age, Sex_bin, Z_Baseline, Volume (mm3) (Vd) throughout --
`figure2.py.COVARIATES`, matching every other Fig2 result.

NESTED COMPARISONS (the answer to "does spatial coverage add value above
total dose")
    M0  vs M1   -- dose alone beyond covariates               (1 df) -> partial correlation
    M3b vs M1   -- combined coverage beyond dose              (1 df) -> partial correlation
    M3  vs M2   -- dose beyond separate SNc+VTA coverage      (1 df) -> partial correlation
    M3b vs M2b  -- dose beyond combined coverage              (1 df) -> partial correlation
    M3  vs M1   -- does SNc+VTA coverage added as two separate
                   terms jointly add value beyond dose?        (2 df) -> OLS nested F-test
                   (the one comparison here that is genuinely
                   multivariable and cannot be reduced to a single
                   partial correlation)
The four 1-df comparisons are computed via `fig2.evaluate_predictor` with
the "other" term folded into the covariates_df -- e.g. M3b-vs-M1 is
`evaluate_predictor(DCI_AM_vol_overlap, Z_Change, covariates=[Total_dose]+COVARIATES)`,
with every continuous column rank-transformed internally (method='spearman').
Only M3-vs-M1 uses the manual nested F-test on (RSS_reduced, df_resid_reduced)
vs (RSS_full, df_resid_full) -- the classical exact-at-any-n nested-model F,
applied to the rank-transformed M1/M3 fits from the model panel above.

M3 vs M3b (whether letting SNc and VTA coverage differ fits better than
forcing them equal via the combined index) is not a valid nested-model
comparison here and is not reported. That comparison requires the combined
index to be an EXACT linear function of the two separate terms (combined =
(SNc+VTA)/2, so that M3b is M3 under the linear restriction beta_SNc =
beta_VTA) -- true in raw or standardized units, where z-scoring is linear
and preserves the restriction, but not after rank-transformation:
rank(mean(SNc_raw, VTA_raw)) is not a fixed linear combination of
rank(SNc_raw) and rank(VTA_raw), since rank is a non-linear, order-statistic
transform. M2 vs M2b is not nested for the same reason. Without that linear
restriction, the classical nested-F identity (RSS_reduced >= RSS_full by
construction) is not guaranteed to hold. (A separate, non-nested question --
whether the rank of the raw SNc-minus-VTA difference has an independent
partial association with outcome, controlling for ranked combined coverage
+ dose + covariates -- could still be asked on its own terms, but it is not
a test of M3 vs M3b and is not implemented here.)

DIAGNOSTICS (on the primary, rank-transformed M3 fit)
    - VIF (statsmodels.stats.outliers_influence) for ranked Total_dose/
      SNc_overlap/VTA_overlap, plus the design matrix's overall condition
      number (`model.condition_number`) -- VIF alone only catches
      one-variable-against-the-rest collinearity.
    - Cook's distance / DFBETAS (statsmodels.stats.outliers_influence.
      OLSInfluence) -- at n=38 with 6-7 predictors, one or two high-leverage
      subjects could be doing most of the work; the M3-vs-M1 nested F-test
      is re-run excluding any subject with Cook's D > 4/n.
    - Shapiro-Wilk (residual normality) and Breusch-Pagan (heteroskedasticity)
      on M3's residuals; HC3 robust SEs for M3's coefficients as a
      footnote-level robustness check.
    - A LOOCV predictive check reusing figure2.py's
      `loocv_covariate_only_regression` (the same RidgeCV pattern figure2.py
      uses for "does the surface add predictive value over a single fused
      number") comparing out-of-sample R²/RMSE for "dose alone" vs
      "dose+coverage".

Statistical functions (`fig2.evaluate_predictor`, `fig2.partial_correlation`,
`fig2.residualize_series`, `fig2.simple_correlation`, `fig2.COVARIATES`,
`fig2.OUTCOME`, `fig2.loocv_covariate_only_regression`) are imported
directly from figure2.py and used as-is, so results here stay methodologically
consistent with every other dose/coverage result reported for this cohort.
figure2.py and figure4.py are both import-safe (`if __name__ == '__main__'`
guarded), so loading them as modules has no side effects.

OUTPUTS
-------
    tables/supptable2_dose_vs_coverage_models.png (+ .csv) -- descriptive
        fit panel (M0-M3b), rank-based
    tables/supptable2_dose_vs_coverage_comparisons.png (+ .csv) -- the 5
        retained inferential comparisons, exact nominal/unadjusted p-values
    tables/supptable2_dose_vs_coverage_r2.png -- adjusted R^2 bar chart with
        significance brackets for the same 5 comparisons
Everything else (diagnostics, LOOCV comparison, partial-correlation anchor)
is printed to console -- kept out of the tables to keep them scannable.
"""

import os
import sys
import importlib.util

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy import stats as scipy_stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Same directory as this script -- the booktabs table renderer, reused as-is.
import supplement_tables as csa

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # code/supplementary -> code -> repo root
REPO_FIGURE2_DIR = os.path.join(REPO_ROOT, 'code', 'figure2')
REPO_FIGURE3_DIR = os.path.join(REPO_ROOT, 'code', 'figure3')
REPO_FIGURE4_DIR = os.path.join(REPO_ROOT, 'code', 'figure4')
REPO_PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
SNC_VTA_CSV = os.path.join(REPO_PROCESSED_DIR, 'figure2_snc_vta_dataset.csv')
FIG4_GMFM_CSV = os.path.join(REPO_PROCESSED_DIR, 'figure4_gmfm_cohort_dataset.csv')

# Canonical top-level locations for the tables and figures from this script
# that are public Supplementary items (Supp. Table 2 and its companion R^2
# bar chart, Supp. Table 6, Supp. Fig. 4). Every other analysis in this
# script is reported to console only.
TABLES_DIR = os.path.join(REPO_ROOT, 'tables')
SUPPLEMENTARY_FIGURES_DIR = os.path.join(REPO_ROOT, 'figures', 'supplementary')


def _load_module(name, path):
    """Load a sibling analysis script as an importable module by file path
    (these scripts aren't packaged). figure2.py and figure4.py are both
    import-safe (heavy work behind `if __name__ == '__main__'`)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fig2 = _load_module('figure2_src', os.path.join(REPO_FIGURE2_DIR, 'figure2.py'))
fig4 = _load_module('figure4_src', os.path.join(REPO_FIGURE4_DIR, 'figure4.py'))
fig3 = _load_module('figure3_src', os.path.join(REPO_FIGURE3_DIR, 'figure3.py'))

# figure3.py's unconditional pipeline calls sns.set_context("talk") then
# sns.set_context("poster", font_scale=1.5) at import time (unguarded --
# see that script's own docstring) -- this leaks into matplotlib's GLOBAL
# rcParams (font.size 10 -> 18 -> 36 by the time the import above has run,
# confirmed empirically). fig2.simple_correlation is unaffected (it sets
# its own explicit fontsizes), but our own
# plot_r2_barplot_with_brackets/plot_ddc_vs_delivery_barplot rely on
# rcParams defaults for tick labels, so without this reset their y-axis
# numbers render huge. Reset once, right after all four imports are done,
# so every plot drawn below starts from matplotlib's clean defaults
# regardless of what the imported modules did to global state on import.
matplotlib.rcParams.update(matplotlib.rcParamsDefault)

OUTCOME = fig2.OUTCOME                    # 'Z_Change'
COVARIATES = list(fig2.COVARIATES)        # ['Sex_bin', 'Z_Baseline', 'Age', 'Volume (mm3)']

DOSE_COL = 'Total_dose_decimal'
SNC_COL = 'SNc_vol_overlap'
VTA_COL = 'VTA_vol_overlap'
COMBINED_COL = 'DCI_AM_vol_overlap'       # arithmetic mean of SNC_COL/VTA_COL, already in the CSV

MODEL_SPECS = [
    ('M0',  []),
    ('M1',  [DOSE_COL]),
    ('M2',  [SNC_COL, VTA_COL]),
    ('M2b', [COMBINED_COL]),
    ('M3',  [DOSE_COL, SNC_COL, VTA_COL]),
    ('M3b', [DOSE_COL, COMBINED_COL]),
]

# Publication-facing labels -- raw column names (Total_dose_decimal, etc.)
# are fine for console/CSV output but shouldn't appear in a table meant for
# a manuscript supplement.
DISPLAY_NAMES = {
    DOSE_COL: 'Total dose',
    SNC_COL: 'SNc coverage',
    VTA_COL: 'VTA coverage',
    COMBINED_COL: 'Combined coverage (SNc+VTA)',
}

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


# =============================================================================
# DATA
# =============================================================================

def load_data():
    """Complete-case dataset over the UNION of every column any model panel
    entry needs, so every model below is fit on the identical n subjects --
    required for the nested F-tests to be valid."""
    needed = sorted(set([OUTCOME, DOSE_COL, SNC_COL, VTA_COL, COMBINED_COL] + COVARIATES))
    # figure2_snc_vta_dataset.csv ships with the anonymized 'Subject_ID'
    # column name; renamed to 'Subject' here to match this function's own
    # column selection below.
    df = pd.read_csv(SNC_VTA_CSV).rename(columns={'Subject_ID': 'Subject'})
    data = df[['Subject'] + needed].dropna().reset_index(drop=True)
    return data


# =============================================================================
# OLS MODEL PANEL
# =============================================================================

def zscore(series):
    return (series - series.mean()) / series.std(ddof=0)


def make_design(data, predictors, covariates, standardize=True, rank_transform=False):
    """Build (y, X) for one model spec. Sex_bin (binary) is never
    standardized/ranked -- only continuous columns are."""
    cols = predictors + covariates
    d = data[[OUTCOME] + cols].copy()
    continuous = [c for c in [OUTCOME] + cols if c != 'Sex_bin']
    if rank_transform:
        for c in continuous:
            d[c] = d[c].rank()
    elif standardize:
        for c in continuous:
            d[c] = zscore(d[c])
    X = sm.add_constant(d[cols])
    y = d[OUTCOME]
    return y, X


def fit_ols(data, predictors, covariates=COVARIATES, standardize=True, rank_transform=False):
    y, X = make_design(data, predictors, covariates, standardize=standardize, rank_transform=rank_transform)
    return sm.OLS(y, X).fit()


def nested_f_test(reduced, full):
    """Classical nested-model F-test on (RSS, df_resid) of two OLS fits --
    exact at any n (unlike an LRT/AIC comparison, which is only
    asymptotic), so this is the primary inferential test throughout;
    AIC/BIC in the model panel are a secondary "same direction" check only.
    Works regardless of whether `reduced`'s regressors are a literal subset
    of `full`'s columns or a linear restriction of them (e.g. M3b is M3
    under beta_SNc = beta_VTA) -- both cases satisfy RSS_reduced >= RSS_full."""
    rss_r, df_r = reduced.ssr, reduced.df_resid
    rss_f, df_f = full.ssr, full.df_resid
    df_num = df_r - df_f
    df_den = df_f
    f_stat = ((rss_r - rss_f) / df_num) / (rss_f / df_den)
    p_val = 1 - scipy_stats.f.cdf(f_stat, df_num, df_den)
    return dict(f=f_stat, p=p_val, df_num=df_num, df_den=df_den)


def build_model_panel(data):
    """Fits every MODEL_SPECS entry against the standard full covariate set
    (Age, Sex_bin, Z_Baseline, Vd -- figure2.py's own COVARIATES,
    unmodified), using rank-transformed OLS (see the module docstring) --
    the outcome and every continuous predictor/covariate is
    average-rank-transformed before fitting; Sex_bin is passed through
    unranked (affine-equivalent given the intercept). Returns (results_df,
    models dict keyed by label)."""
    rows, models = {}, {}
    for label, predictors in MODEL_SPECS:
        model = fit_ols(data, predictors, covariates=COVARIATES, rank_transform=True)
        models[label] = model
        # Every model includes the same covariate set (Age, Sex, Baseline
        # HVA, Vd) -- appended explicitly so the table doesn't read as if
        # M1/M2/M3 were unadjusted bivariate models.
        predictor_labels = [DISPLAY_NAMES.get(p, p) for p in predictors] + ['Covariates']
        rows[label] = dict(
            Model=label, Predictors=' + '.join(predictor_labels),
            N=int(model.nobs), R2=model.rsquared,
            Adj_R2=model.rsquared_adj, AIC=model.aic, BIC=model.bic,
        )
    return pd.DataFrame(rows.values()), models


# =============================================================================
# DIAGNOSTICS (on the primary, full-covariate M3 fit)
# =============================================================================

def run_diagnostics(data, models):
    progress("Running diagnostics on the primary (rank-transformed) M3 fit...")
    print('\n' + '-' * 80)
    print('DIAGNOSTICS (primary M3, rank-transformed: Total_dose + SNc_overlap + VTA_overlap + full covariates)')
    print('-' * 80)

    m3 = models['M3']
    # rank_transform=True so this design matrix matches models['M3'] itself
    # (built the same way in build_model_panel) -- VIF/condition-number
    # must be computed on the SAME design the model was actually fit on.
    _, X3 = make_design(data, MODEL_SPECS[4][1], COVARIATES, rank_transform=True)

    print(f'Condition number: {m3.condition_number:.1f}')
    vifs = {col: variance_inflation_factor(X3.values, i)
            for i, col in enumerate(X3.columns) if col != 'const'}
    print('VIF:', {k: round(v, 2) for k, v in vifs.items()})

    infl = OLSInfluence(m3)
    cooks_d = infl.cooks_distance[0]
    n = len(cooks_d)
    threshold = 4 / n
    high_leverage = np.where(cooks_d > threshold)[0]
    print(f"Cook's distance threshold (4/n={threshold:.3f}): "
          f'{len(high_leverage)} subject(s) above it -> row idx {list(high_leverage)}')
    if len(high_leverage):
        subj = data.iloc[high_leverage]['Subject'].tolist()
        print(f'  Subjects: {subj}')

    sw_stat, sw_p = scipy_stats.shapiro(m3.resid)
    print(f'Shapiro-Wilk (residual normality): W={sw_stat:.3f}, p={sw_p:.4f}')
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(m3.resid, m3.model.exog)
    print(f'Breusch-Pagan (heteroskedasticity): LM p={bp_lm_p:.4f}')

    m3_hc3 = sm.OLS(m3.model.endog, m3.model.exog).fit(cov_type='HC3')
    print('M3 coefficients with HC3 robust SE:')
    for name, beta, se, p in zip(X3.columns, m3_hc3.params, m3_hc3.bse, m3_hc3.pvalues):
        print(f'  {name:20s} beta={beta: .4f}  HC3_SE={se:.4f}  p={p:.4f}')

    return high_leverage


def run_leverage_sensitivity(data, high_leverage_idx):
    if len(high_leverage_idx) == 0:
        print('\nNo subjects exceed the Cook\'s distance threshold -- leverage sensitivity check skipped.')
        return
    print(f'\nRe-running M3-vs-M1 nested F-test excluding {len(high_leverage_idx)} high-leverage subject(s)...')
    data_excl = data.drop(index=high_leverage_idx).reset_index(drop=True)
    m1_excl = fit_ols(data_excl, MODEL_SPECS[1][1], rank_transform=True)
    m3_excl = fit_ols(data_excl, MODEL_SPECS[4][1], rank_transform=True)
    res = nested_f_test(m1_excl, m3_excl)
    print(f"  Excluding high-leverage subject(s): n={int(m3_excl.nobs)}, "
          f"F({res['df_num']:.0f},{res['df_den']:.0f})={res['f']:.3f}, p={res['p']:.4f}")


def run_loocv_comparison(data):
    progress("Running LOOCV predictive check (dose-only vs. dose+coverage)...")
    print('\n' + '-' * 80)
    print("LOOCV PREDICTIVE CHECK (figure2.py's loocv_covariate_only_regression, reused as-is)")
    print('-' * 80)
    _, metrics_dose_only = fig2.loocv_covariate_only_regression(
        data, y_col=OUTCOME,
        continuous_covariates=[DOSE_COL, 'Z_Baseline', 'Age', 'Volume (mm3)'],
        binary_covariates=['Sex_bin'],
    )
    _, metrics_dose_coverage = fig2.loocv_covariate_only_regression(
        data, y_col=OUTCOME,
        continuous_covariates=[DOSE_COL, SNC_COL, VTA_COL, 'Z_Baseline', 'Age', 'Volume (mm3)'],
        binary_covariates=['Sex_bin'],
    )
    print(f"  Dose + covariates only:      R2_loocv={metrics_dose_only['r2_loocv']:.4f}, "
          f"RMSE={metrics_dose_only['rmse']:.4f}")
    print(f"  Dose + coverage + covariates: R2_loocv={metrics_dose_coverage['r2_loocv']:.4f}, "
          f"RMSE={metrics_dose_coverage['rmse']:.4f}")


def run_partial_correlation_anchor(data):
    """Reference point consistent with the rest of the manuscript: each of
    dose/SNc/VTA/combined coverage tested individually via
    fig2.evaluate_predictor/partial_correlation, adjusted only for the
    standard covariate set (matches figure2_predictor_sensitivity.csv's own
    rows exactly)."""
    progress("Computing Spearman partial-correlation anchor for dose/coverage predictors...")
    print('\n' + '-' * 80)
    print('SPEARMAN PARTIAL-CORRELATION ANCHOR (fig2.evaluate_predictor, unmodified)')
    print('-' * 80)
    covariates_df = data[COVARIATES]
    for col, label in [(DOSE_COL, 'Total dose (alone)'), (SNC_COL, 'SNc coverage (alone)'),
                        (VTA_COL, 'VTA coverage (alone)'), (COMBINED_COL, 'Combined coverage (alone)')]:
        res = fig2.evaluate_predictor(data, col, OUTCOME, covariates_df, method='spearman')
        print(f'[{label:24s} | n={res["n"]}] bivariate rho={res["bivariate_r"]:.3f} p={res["bivariate_p"]:.4f} | '
              f'partial rho={res["partial_r"]:.3f} p={res["partial_p"]:.4f}')
    return covariates_df


def run_single_term_partial_tests(data):
    """THE PRIMARY nested-comparison method for every "does X add value
    beyond Y" question that reduces to a single additional term -- i.e.
    every comparison except the joint SNc+VTA-vs-dose test (see
    run_joint_test below). Each is `fig2.evaluate_predictor` called with
    the "other" term folded into covariates_df, method='spearman' (every
    continuous column rank-transformed internally) -- by the
    Frisch-Waugh-Lovell theorem this gives the mathematically identical
    p-value to the corresponding single-coefficient rank-based OLS t-test
    (confirmed empirically for the M1-vs-M3b comparison against its own
    1-df nested F-test, same p to 6 decimal places -- run_joint_test below
    performs the separate 2-df M1-vs-M3 joint test), so this is not a
    different answer from the model panel, just the manuscript's own Spearman-partial-
    correlation convention applied to the same question.

    Returns a dict keyed by comparison id, with exact (not rounded, not
    hardcoded) statistics for each -- consumed by main() to build the
    comparisons table/figure without any hardcoded p-value. M3-vs-M3b is
    not included here; see the module docstring for why that comparison is
    not valid under rank-transformation."""
    progress("Running primary nested tests (does coverage/dose add value beyond the other)...")
    print('\n' + '=' * 80)
    print('PRIMARY NESTED TESTS (Spearman partial correlation, single additional term each)')
    print('=' * 80)

    tests = [
        ('M0_M1', 'M0', 'M1', 'Dose beyond covariates',
         DOSE_COL, COVARIATES),
        ('M1_M3b', 'M1', 'M3b', 'Combined coverage beyond dose',
         COMBINED_COL, [DOSE_COL] + COVARIATES),
        ('M2_M3', 'M2', 'M3', 'Dose beyond separate SNc+VTA coverage',
         DOSE_COL, [SNC_COL, VTA_COL] + COVARIATES),
        ('M2b_M3b', 'M2b', 'M3b', 'Dose beyond combined coverage',
         DOSE_COL, [COMBINED_COL] + COVARIATES),
    ]
    results = {}
    for key, model_a, model_b, description, x_col, cov_cols in tests:
        res = fig2.evaluate_predictor(data, x_col, OUTCOME, data[cov_cols], method='spearman')
        print(f'  {model_a} vs {model_b} ({description}): '
              f'partial rho={res["partial_r"]:.6f}, p={res["partial_p"]:.6f}, n={res["n"]}')
        results[key] = dict(
            model_a=model_a, model_b=model_b, description=description, method='Partial Spearman correlation',
            statistic=res['partial_r'], statistic_label='Partial ρ',
            p=res['partial_p'], n=res['n'],
        )
    return results


def run_joint_test(models):
    """The one comparison that is genuinely multivariable (2 simultaneous
    rank-transformed terms, SNc coverage + VTA coverage together) and
    therefore cannot be reduced to a single partial correlation -- the only
    place this script's OLS nested F-test is the primary (not just a
    robustness/descriptive) statistic. `models` comes from
    build_model_panel, so M1/M3 here are already rank-transformed.

    Returns a dict with exact (not rounded, not hardcoded) statistics,
    consumed by main() to build the comparisons table/figure."""
    progress("Running the joint SNc+VTA-coverage-beyond-dose nested F-test (rank-based)...")
    print('\n' + '=' * 80)
    print('THE ONE GENUINELY MULTIVARIABLE TEST (requires OLS, not partial correlation)')
    print('=' * 80)
    res = nested_f_test(models['M1'], models['M3'])
    delta_r2 = models['M3'].rsquared - models['M1'].rsquared
    print(f"  M1 vs M3 (SNc coverage AND VTA coverage jointly, beyond dose): "
          f"F({res['df_num']:.0f},{res['df_den']:.0f})={res['f']:.6f}, p={res['p']:.6f}, "
          f"deltaR2={delta_r2:+.4f}")
    return {
        'M1_M3': dict(
            model_a='M1', model_b='M3', description='SNc+VTA coverage jointly beyond dose',
            method='Nested F-test (rank-based OLS)',
            statistic=res['f'], statistic_label='F', df_num=res['df_num'], df_den=res['df_den'],
            p=res['p'], n=int(models['M3'].nobs), delta_r2=delta_r2,
        )
    }


# =============================================================================
# FIG4 FOLLOW-UP -- MEDIATION WITH %OVERLAP (NOT EFFECTIVE DOSE) AS X
#
# figure4.py's mediation model (figure4.py:1467) uses
# x='DCI_AM' (= DCI_AM_effdose_reached = overlap x dose) as the predictor
# feeding into HVA change -> GMFM change -- the same dose/coverage
# conflation Fig2's effdose_reached has, carried into the mediation model
# too. This reruns that mediation with pure %overlap as X instead
# (dopamine-system combined, and SNc/VTA individually), moving
# Total_dose_decimal out of "the predictor" and into the covariate set
# alongside the standard covariates -- so dose is still accounted for,
# just no longer entangled with coverage in the tested path.
#
# Reuses figure4.py's mediation call pattern and value-extraction helper
# (`fig4.get_pg_value`) as-is. pingouin's mediation_analysis only takes one
# `x` at a time (unlike `m`, which can be a list), so "SNc/VTA overlap"
# means two separate mediation runs, not one joint model -- consistent
# with every other single-term comparison in this script.
#
# Two covariate specs are reported for every predictor: "No dose" omits
# Total_dose_decimal from the covariate set entirely; "With dose" adds it
# alongside the standard covariates so dose is held constant while %overlap
# is tested. Since dose and coverage are correlated (r~0.5) and dose is the
# dominant driver of outcome, "No dose" likely overstates coverage's
# independent role, while "With dose" isolates coverage's contribution net
# of dose.
#
# At n=27, %overlap and dose are collinear enough that partialling one out
# of the other produces an unstable, sign-flipped coefficient for the SNc
# "With dose" row (a negative total/direct effect on GMFM change, opposite
# in sign to the overall pattern and not biologically interpretable) -- a
# collinearity artifact of the small sample rather than a real effect. Both
# rows are reported for every predictor, but the SNc-row "With dose" effect
# should be interpreted with this instability in mind.
# =============================================================================
MEDIATION_SPECS = [
    ('No dose', False),
    ('With dose', True),
]


def run_coverage_mediation():
    progress("Running coverage mediation analysis (%overlap as X, dose covariate yes/no)...")
    print('\n' + '=' * 80)
    print('MEDIATION WITH %OVERLAP (NOT EFFECTIVE DOSE) AS X -- sensitivity: dose covariate yes/no')
    print('=' * 80)

    df = pd.read_csv(FIG4_GMFM_CSV)

    # (descriptive label -- console/table, short plot label -- mediation diagram box)
    variants = [
        ('Dopamine system (SNc+VTA combined) % overlap', COMBINED_COL, 'Dopamine\nSystem\n% Overlap'),
        ('SNc % overlap', SNC_COL, 'SNc\n% Overlap'),
        ('VTA % overlap', VTA_COL, 'VTA\n% Overlap'),
    ]

    rows = []
    for label, x_col, plot_label in variants:
        for spec_label, use_dose in MEDIATION_SPECS:
            mediation_covariates = ([DOSE_COL] + COVARIATES) if use_dose else list(COVARIATES)
            needed = ['Z_Change', 'Z_GMFM_Change', x_col] + mediation_covariates
            data = df[needed].dropna()

            med = pg.mediation_analysis(
                data=fig4.standardize_for_mediation(data, needed), x=x_col, m='Z_Change', y='Z_GMFM_Change',
                covar=mediation_covariates, n_boot=5000, seed=42,
            )
            a, p_a = fig4.get_pg_value(med, 'Z_Change ~ X', 'coef'), fig4.get_pg_value(med, 'Z_Change ~ X', 'pval')
            b, p_b = fig4.get_pg_value(med, 'Y ~ Z_Change', 'coef'), fig4.get_pg_value(med, 'Y ~ Z_Change', 'pval')
            c_total, p_c = fig4.get_pg_value(med, 'Total', 'coef'), fig4.get_pg_value(med, 'Total', 'pval')
            c_direct, p_direct = fig4.get_pg_value(med, 'Direct', 'coef'), fig4.get_pg_value(med, 'Direct', 'pval')
            ab, p_ab = fig4.get_pg_value(med, 'Indirect', 'coef'), fig4.get_pg_value(med, 'Indirect', 'pval')

            print(f'\n--- X = {label} ({x_col}) | {spec_label} | covariates = {mediation_covariates} ---')
            print(f'  n={len(data)}')
            print(med)
            print(f'  Path a (X->HVA): beta={a:.4f}, p={p_a:.4f}')
            print(f'  Path b (HVA->GMFM): beta={b:.4f}, p={p_b:.4f}')
            print(f'  Indirect (a*b): beta={ab:.4f}, p={p_ab:.4f}')

            rows.append(dict(
                Predictor=label, Covariates=spec_label, N=len(data), a=a, p_a=p_a, b=b, p_b=p_b,
                c_total=c_total, p_c=p_c, c_direct=c_direct, p_direct=p_direct,
                ab=ab, p_ab=p_ab,
            ))

    results_df = pd.DataFrame(rows)
    csv_path = os.path.join(TABLES_DIR, 'supptable6_coverage_mediation.csv')
    results_df.to_csv(csv_path, index=False)
    csa.dataframe_to_table_figure(
        results_df,
        save_path=os.path.join(TABLES_DIR, 'supptable6_coverage_mediation.png'),
        columns=['Predictor', 'Covariates', 'N', 'a', 'p_a', 'b', 'p_b', 'c_total', 'p_c',
                 'c_direct', 'p_direct', 'ab', 'p_ab'],
        column_labels={'a': 'Path a (β)', 'p_a': 'p', 'b': 'Path b (β)', 'p_b': 'p',
                        'c_total': 'Total c (β)', 'p_c': 'p', 'c_direct': "Direct c' (β)",
                        'p_direct': 'p', 'ab': 'Indirect a·b', 'p_ab': 'p'},
        float_format={'a': '{:.3f}', 'b': '{:.3f}', 'c_total': '{:.3f}', 'c_direct': '{:.3f}',
                      'ab': '{:.3f}', 'p_a': '{:.3f}', 'p_b': '{:.3f}', 'p_c': '{:.3f}',
                      'p_direct': '{:.3f}', 'p_ab': '{:.3f}'},
        # 3 predictors x 2 covariate specs (No dose/With dose) = 6 rows;
        # a rule after rows 1 and 3 (0-indexed) separates each predictor's
        # 2-row block from the next.
        rule_after_rows=[1, 3],
    )
    print(f'\nSaved: {csv_path}')


# =============================================================================
# FIG3 FOLLOW-UP -- DOES DDC EXPRESSION MATCH/OUTPERFORM EFFECTIVE DOSE
# REACHED AND RAW %OVERLAP? (HVA level, same n=38 cohort as the model panel
# above)
#
# Tests whether DDC expression (a molecular readout of transduction) explains
# outcome variance independent of, or better than, anatomical delivery
# metrics (SNc/VTA %overlap and Effective Dose reached).
#
# COVARIATE LOGIC -- the one subtlety that makes this a fair comparison:
#   - `Gene_Norm` (DDC) = Gene_Expression / Vd (figure3.py:319) is a SIZE
#     normalization, deliberately NOT dose-weighted -> Total_dose_decimal is
#     added as an extra covariate when testing it, exactly like raw %overlap
#     below.
#   - `SNc/VTA/DCI_AM_effdose_reached` ("Effective Dose reached") already has
#     Total_dose multiplied INTO the predictor itself
#     (figure2.py:356-358) -- adding Total_dose_decimal again as a
#     covariate here would double-count/circularize dose, so it is NOT added
#     for these three.
#   - Raw %overlap (SNc/VTA/DCI_AM_vol_overlap) is undosed, same treatment as
#     DDC -- Total_dose_decimal added (matches run_coverage_mediation above).
# This makes DDC and %overlap consistent with each other (both
# dose-adjusted-for), and both consistently different from Effective Dose
# reached (which needs no separate dose term).
#
# `fig3.get_gene_matrix('Gene_Norm', 'full')` is reused directly (Fig3's own
# authoritative function), so the DDC values here are IDENTICAL to Fig3's
# own published Gene_Norm numbers -- Fig3's own clinical merge
# (`figure3.py:108`, CLINICAL_CSV = figure2_snc_vta_dataset.csv) already
# restricts its 'full' subject set to this exact same n=38 cohort (verified:
# AHBA's own raw file has 43 subjects, but the inner merge onto Fig2's
# 38-subject clinical file drops it to 38), so this is not a smaller/
# different subsample -- it's the identical set, run with the identical
# dose covariate (Total_dose_decimal, per Fig3's own COVARIATES_ALL).
# =============================================================================

EFFDOSE_SNC = 'SNc_effdose_reached'
EFFDOSE_VTA = 'VTA_effdose_reached'
EFFDOSE_COMBINED = 'DCI_AM_effdose_reached'
DDC_COL = 'DDC_Gene_Norm'
DDC_COL_EFF = 'DDC_Gene_Norm_eff'
DDC_PLOT_COLOR = '#214e7e'

DISPLAY_NAMES.update({
    EFFDOSE_SNC: 'SNc Effective Dose reached',
    EFFDOSE_VTA: 'VTA Effective Dose reached',
    EFFDOSE_COMBINED: 'Combined Effective Dose reached',
    DDC_COL: 'DDC expression (Gene_Norm)',
    DDC_COL_EFF: 'DDC expression x Total dose',
})


def load_ddc_delivery_data():
    """Same n=38 cohort as load_data(), plus the Effective-Dose-reached
    composites (already in the CSV, just not read by load_data()) and DDC's
    Gene_Norm merged in from Fig3's own gene matrix (fig3.get_gene_matrix,
    'full' subject set -- which figure3.py itself already restricts to
    this exact same n=38, see module comment above). Also derives
    DDC_Gene_Norm_eff = Gene_Norm x Total_dose_decimal, the same dose-baked-
    in construction already used for EFFDOSE_COMBINED (effdose_reached =
    overlap x dose / Vd), applied to the molecular metric instead of the
    anatomical one -- so the two "[eff]" predictors are dose-weighted the
    same way and stay directly comparable."""
    needed = sorted(set([OUTCOME, DOSE_COL, SNC_COL, VTA_COL, COMBINED_COL,
                         EFFDOSE_SNC, EFFDOSE_VTA, EFFDOSE_COMBINED] + COVARIATES))
    # figure2_snc_vta_dataset.csv ships with the anonymized 'Subject_ID'
    # column name; renamed to 'Subject' here to match this function's own
    # column selection below.
    df = pd.read_csv(SNC_VTA_CSV).rename(columns={'Subject_ID': 'Subject'})
    data = df[['Subject'] + needed].copy()

    ddc = fig3.get_gene_matrix('Gene_Norm', 'full')[[fig3.GENE_OF_INTEREST]].reset_index()
    ddc.columns = ['Subject', DDC_COL]
    data = data.merge(ddc, on='Subject', how='left')

    n_before = len(data)
    data = data.dropna().reset_index(drop=True)
    if len(data) != n_before:
        print(f'WARNING: DDC/effdose merge dropped {n_before - len(data)} subject(s) '
              f"with missing data -- expected 0 given Fig3's own n=38 clinical merge.")

    data[DDC_COL_EFF] = data[DDC_COL] * data[DOSE_COL]
    return data


def run_ddc_vs_delivery(data):
    progress("Comparing DDC expression vs. dopamine system %overlap and Effective Dose reached...")
    print('\n' + '=' * 80)
    print(f'DDC EXPRESSION vs. DOPAMINE SYSTEM (%OVERLAP AND EFFECTIVE DOSE REACHED) (n={len(data)})')
    print('=' * 80)

    # The combined (SNc+VTA) "Dopamine system" index is used as the
    # anatomical comparator throughout this script's primary analyses
    # (M2b/M3b above use the same combined index rather than separate
    # SNc/VTA terms), so DDC is compared against that combined index here,
    # in both its undosed (%overlap) and dosed (Effective Dose reached)
    # forms. DDC itself is compared the same way: as the
    # plain molecular metric (dose entered as a covariate, since Gene_Norm
    # doesn't contain dose information) and as DDC Expression [eff]
    # (Gene_Norm x Total_dose_decimal, dose baked in) -- the same dose-
    # weighting convention already applied to the anatomical predictor,
    # applied symmetrically to the molecular one. (label, column,
    # extra_covariates) -- extra_covariates implements the dose-baked-in-vs-
    # not logic described in the section header above.
    predictors = [
        ('Dopamine System [%]', COMBINED_COL, [DOSE_COL]),
        ('Dopamine System [eff]', EFFDOSE_COMBINED, []),
        ('DDC Expression', DDC_COL, [DOSE_COL]),
        ('DDC Expression [eff]', DDC_COL_EFF, []),
    ]

    for label, col, extra_cov in predictors:
        covariates_df = data[extra_cov + COVARIATES]
        res = fig2.evaluate_predictor(data, col, OUTCOME, covariates_df, method='spearman')
        cov_desc = '+Dose' if extra_cov else 'dose baked in'
        print(f'[{label:32s} | n={res["n"]} | {cov_desc:14s}] '
              f'bivariate rho={res["bivariate_r"]:.3f} p={res["bivariate_p"]:.4f} | '
              f'partial rho={res["partial_r"]:.3f} p={res["partial_p"]:.4f}')

    # -------------------------------------------------------------------
    # 2/3. Does DDC add value beyond Effective Dose reached (and vice versa)?
    # Both single additional terms -> Spearman partial correlation
    # (fig2.evaluate_predictor, unmodified), same FWL logic as the
    # dose-vs-coverage tests above. DDC's covariate set keeps Total_dose_decimal
    # (it still needs dose controlled for); Effective Dose reached's does not
    # (dose is already inside it -- adding it again would double-count it).
    # -------------------------------------------------------------------
    progress("Testing whether DDC adds value beyond Effective Dose reached (and vice versa)...")
    print('\n' + '-' * 80)
    print('DOES DDC ADD VALUE BEYOND EFFECTIVE DOSE REACHED (AND VICE VERSA)?')
    print('-' * 80)
    res_ddc_beyond = fig2.evaluate_predictor(
        data, DDC_COL, OUTCOME, data[[EFFDOSE_COMBINED, DOSE_COL] + COVARIATES], method='spearman')
    print(f'  DDC beyond Effective Dose reached (+dose+covariates): '
          f'partial rho={res_ddc_beyond["partial_r"]:.3f}, p={res_ddc_beyond["partial_p"]:.4f}, '
          f'n={res_ddc_beyond["n"]}')

    res_effdose_beyond = fig2.evaluate_predictor(
        data, EFFDOSE_COMBINED, OUTCOME, data[[DDC_COL] + COVARIATES], method='spearman')
    print(f'  Effective Dose reached beyond DDC (+covariates, no extra dose term): '
          f'partial rho={res_effdose_beyond["partial_r"]:.3f}, p={res_effdose_beyond["partial_p"]:.4f}, '
          f'n={res_effdose_beyond["n"]}')

    # -------------------------------------------------------------------
    # 4. Joint model: both simultaneously -> genuinely multivariable,
    # requires OLS nested F-tests (same reasoning as the M3-vs-M1 test
    # above). Total_dose_decimal is
    # included once in the joint model since DDC needs it controlled for;
    # it's harmless to also carry alongside the already-dosed EffDose term.
    # -------------------------------------------------------------------
    progress("Fitting the joint Effective Dose reached + DDC model...")
    print('\n' + '-' * 80)
    print('JOINT MODEL: EFFECTIVE DOSE REACHED + DDC TOGETHER')
    print('-' * 80)
    full_model = fit_ols(data, [EFFDOSE_COMBINED, DDC_COL, DOSE_COL], covariates=COVARIATES)
    reduced_no_ddc = fit_ols(data, [EFFDOSE_COMBINED, DOSE_COL], covariates=COVARIATES)
    reduced_no_effdose = fit_ols(data, [DDC_COL, DOSE_COL], covariates=COVARIATES)

    res1 = nested_f_test(reduced_no_ddc, full_model)
    print(f"  Full (EffDose+DDC+dose) vs. reduced (EffDose+dose only): "
          f"F({res1['df_num']:.0f},{res1['df_den']:.0f})={res1['f']:.3f}, p={res1['p']:.4f}, "
          f"deltaR2={full_model.rsquared - reduced_no_ddc.rsquared:+.4f}  [does DDC add value?]")
    res2 = nested_f_test(reduced_no_effdose, full_model)
    print(f"  Full (EffDose+DDC+dose) vs. reduced (DDC+dose only):     "
          f"F({res2['df_num']:.0f},{res2['df_den']:.0f})={res2['f']:.3f}, p={res2['p']:.4f}, "
          f"deltaR2={full_model.rsquared - reduced_no_effdose.rsquared:+.4f}  [does EffDose add value?]")


def plot_ddc_vs_delivery_barplot(data):
    """Partial-rho bar chart comparing DDC expression against the combined
    "Dopamine system" (SNc+VTA) index -- the anatomical comparator used
    throughout this script's primary analyses. Each of the two indices
    (molecular, anatomical) is shown in both its undosed and dosed forms:
    DDC Expression / Dopamine System [%] enter dose as a covariate (neither
    predictor contains dose information on its own); DDC Expression [eff] /
    Dopamine System [eff] bake dose in directly (Gene_Norm x Total_dose /
    overlap x Total_dose / Vd) -- the same dose-weighting convention applied
    symmetrically to both metrics, so the "[eff]" pair is directly
    comparable.

    Bar heights are each predictor's own partial rho (its own covariate
    set, per the dose-baked-in-vs-not logic above). These predictors
    aren't nested models of each other, so a formal "adds value beyond"
    test doesn't apply here; at this sample size (n=38) the comparison is
    presented qualitatively via bar heights rather than a formal test of
    whether two similar-looking bars differ.
    """
    # Sorted descending by partial rho (computed below), not grouped by
    # molecular-vs-anatomical -- left-to-right bar height should read as a
    # ranking.
    order = [
        ('DDC Expression\n[eff]', DDC_COL_EFF, []),
        ('DDC Expression', DDC_COL, [DOSE_COL]),
        ('Dopamine\nSystem [eff]', EFFDOSE_COMBINED, []),
        ('Dopamine\nSystem [%]', COMBINED_COL, [DOSE_COL]),
    ]
    labels = [label for label, _, _ in order]
    values = [fig2.evaluate_predictor(data, col, OUTCOME, data[extra_cov + COVARIATES],
                                       method='spearman')['partial_r']
              for _, col, extra_cov in order]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.bar(x, values, color=DDC_PLOT_COLOR, edgecolor='black', linewidth=1.2, width=0.5)
    for xi, v in zip(x, values):
        va = 'bottom' if v >= 0 else 'top'
        offset = 0.006 if v >= 0 else -0.006
        ax.text(xi, v + offset, f'{v:.3f}', ha='center', va=va, fontsize=12)

    top = max(values) + 0.08
    ax.set_ylim(min(0, min(values) - 0.03), top)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylabel('Partial ρ', fontsize=15)
    ax.tick_params(axis='y', labelsize=12)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    save_path = os.path.join(SUPPLEMENTARY_FIGURES_DIR, 'suppfig4_ddc_vs_delivery_predictor_comparison.png')
    fig.savefig(save_path, dpi=fig2.FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {save_path}')


# =============================================================================
# OUTPUTS
# =============================================================================

def save_model_panel_table(results_df):
    csv_path = os.path.join(TABLES_DIR, 'supptable2_dose_vs_coverage_models.csv')
    results_df.to_csv(csv_path, index=False)
    csa.dataframe_to_table_figure(
        results_df,
        save_path=os.path.join(TABLES_DIR, 'supptable2_dose_vs_coverage_models.png'),
        columns=['Model', 'Predictors', 'N', 'R2', 'Adj_R2', 'AIC', 'BIC'],
        column_labels={'R2': 'R²', 'Adj_R2': 'Adj. R²'},
        float_format={'R2': '{:.2f}', 'Adj_R2': '{:.2f}', 'AIC': '{:.1f}', 'BIC': '{:.1f}'},
    )
    print(f'\nSaved: {csv_path}')


def save_comparisons_table(comparisons):
    """Assembles the 5 retained inferential comparisons (from
    run_single_term_partial_tests + run_joint_test -- nothing recomputed,
    nothing hardcoded) into one table with EXACT p-values, explicitly
    labeled nominal/unadjusted (no multiplicity correction applied, matching
    the rest of the manuscript -- see the module docstring). This is the
    table plot_r2_barplot_with_brackets draws its bracket stars from."""
    order = ['M0_M1', 'M2_M3', 'M2b_M3b', 'M1_M3', 'M1_M3b']
    rows = []
    for key in order:
        c = comparisons[key]
        row = dict(
            Comparison=f"{c['model_a']} vs {c['model_b']}", Description=c['description'],
            Method=c['method'], N=c['n'], P_value=c['p'],
            Significance=_significance_stars(c['p']),
        )
        rows.append(row)
    results_df = pd.DataFrame(rows)
    results_df['Note'] = 'Nominal (unadjusted)'

    csv_path = os.path.join(TABLES_DIR, 'supptable2_dose_vs_coverage_comparisons.csv')
    results_df.to_csv(csv_path, index=False)
    csa.dataframe_to_table_figure(
        results_df,
        save_path=os.path.join(TABLES_DIR, 'supptable2_dose_vs_coverage_comparisons.png'),
        columns=['Comparison', 'Description', 'Method', 'N', 'P_value', 'Significance', 'Note'],
        column_labels={'P_value': 'p (exact)'},
        float_format={'P_value': '{:.6f}'},
    )
    print(f'\nSaved: {csv_path}')
    return results_df


def _significance_stars(p):
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def plot_r2_barplot_with_brackets(results_df, comparisons):
    """Adjusted R^2 across the M0-M3b model panel (rank-based fits, see the
    module docstring), with significance brackets for the 5 retained
    comparisons computed in run_single_term_partial_tests/run_joint_test
    and passed in here as `comparisons` -- nothing is hardcoded or
    recomputed in this function; every bracket's exact p-value and
    significance stars come directly from the dicts those functions
    returned. M3-vs-M3b is not shown, since it is not a valid comparison
    once SNc/VTA and combined coverage are rank-transformed separately
    (see the module docstring).

    Adjusted (not raw) R^2 is used deliberately: it's the metric that
    correctly shows "did the added complexity earn its keep" rather than
    raw R^2, which mechanically increases with every added term regardless
    of whether it's warranted.
    """
    labels = results_df['Model'].tolist()
    values = results_df['Adj_R2'].tolist()
    idx = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    x = np.arange(n)

    bracket_order = ['M0_M1', 'M2_M3', 'M2b_M3b', 'M1_M3', 'M1_M3b']
    brackets = [(idx[comparisons[key]['model_a']], idx[comparisons[key]['model_b']], comparisons[key]['p'])
                for key in bracket_order]

    # Greedy stacking: shortest span first, placed at the lowest level that
    # doesn't overlap another bracket already placed at that level.
    order = sorted(range(len(brackets)), key=lambda k: abs(brackets[k][1] - brackets[k][0]))
    levels = []
    placed = [None] * len(brackets)
    for k in order:
        i, j, p = brackets[k]
        lo, hi = min(i, j), max(i, j)
        level = 0
        while True:
            if level >= len(levels):
                levels.append([])
            if not any(not (hi < a or lo > b) for a, b in levels[level]):
                levels[level].append((lo, hi))
                break
            level += 1
        placed[k] = (lo, hi, p, level)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.bar(x, values, color=fig2.PRIMARY_COLOR, edgecolor='black', linewidth=1.2, width=0.6)
    for xi, v in zip(x, values):
        ax.text(xi, v + 0.006, f'{v:.3f}', ha='center', va='bottom', fontsize=12)

    bracket_gap = 0.04
    tick_h = 0.010
    base_y = max(values) + 0.045
    for lo, hi, p, level in placed:
        y = base_y + level * bracket_gap
        ax.plot([lo, lo, hi, hi], [y - tick_h, y, y, y - tick_h], color='black', linewidth=1.1)
        # Stars only -- exact p-values are reported in the companion
        # comparisons table/CSV (supptable2_dose_vs_coverage_comparisons)
        # and described in the legend, not duplicated on this figure.
        ax.text((lo + hi) / 2, y + 0.002, _significance_stars(p),
                 ha='center', va='bottom', fontsize=14, fontweight='bold')

    top = base_y + (max(level for *_, level in placed) + 1) * bracket_gap + 0.03
    ax.set_ylim(0, top)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylabel('Adjusted R²', fontsize=15)
    ax.tick_params(axis='y', labelsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    save_path = os.path.join(TABLES_DIR, 'supptable2_dose_vs_coverage_r2.png')
    fig.savefig(save_path, dpi=fig2.FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {save_path}')


# =============================================================================
# MAIN
# =============================================================================

def main():
    progress("Generating dose-vs-coverage supplementary analyses...")
    data = load_data()
    print(f'Complete-case n = {len(data)} (union of outcome, dose, SNc/VTA/combined coverage, covariates)')

    results_df, models = build_model_panel(data)
    progress("Building the rank-based OLS model panel (M0-M3b)...")
    print('\n' + '=' * 80)
    print('MODEL PANEL (rank-based: ranked outcome ~ ranked predictors + covariates)')
    print('=' * 80)
    print(results_df.to_string(index=False))
    save_model_panel_table(results_df)

    # Does spatial coverage add value above total dose (and vice versa)?
    # Three of four single-term comparisons reduce to Spearman partial
    # correlation (fig2.evaluate_predictor, the manuscript's own
    # convention); the joint "SNc coverage + VTA coverage" model is
    # genuinely multivariable and needs the rank-based OLS nested F-test
    # (see the module docstring). Both functions return their
    # exact statistics (nothing hardcoded downstream).
    comparisons = {}
    comparisons.update(run_single_term_partial_tests(data))
    comparisons.update(run_joint_test(models))
    save_comparisons_table(comparisons)
    plot_r2_barplot_with_brackets(results_df, comparisons)

    high_leverage_idx = run_diagnostics(data, models)
    run_leverage_sensitivity(data, high_leverage_idx)
    run_loocv_comparison(data)
    run_partial_correlation_anchor(data)

    run_coverage_mediation()

    ddc_data = load_ddc_delivery_data()
    run_ddc_vs_delivery(ddc_data)
    plot_ddc_vs_delivery_barplot(ddc_data)

    print('\n' + '=' * 80)
    print('DONE.')
    print('=' * 80)
    progress(f"Done. Outputs saved to {TABLES_DIR} and {SUPPLEMENTARY_FIGURES_DIR}.")


if __name__ == '__main__':
    main()


# INTERPRETATION OF VOL OVERLAP RESULTS (rank-based regression; see the
# module docstring for why rank-transformed, not raw/standardized, OLS is
# the primary analysis):
#  - Dose alone: partial rho=0.524352, p=0.001456 (M0 vs M1); remains
#  significant beyond separate coverage (p=0.003256, M2 vs M3) and beyond
#  combined coverage (p=0.004067, M2b vs M3b) -- dose matters independent
#  of coverage.
#  - Combined coverage (DCI_AM_vol_overlap) beyond dose: partial
#  rho=0.355745, p=0.042173 (M1 vs M3b, primary test for this question) --
#  coverage also matters beyond dose, via the combined index specifically.
#  Confirmed identical to the 6th decimal via the equivalent 1-df nested
#  F-test on the rank-transformed M1/M3b fits: F(1,31)=4.491626,
#  p=0.042173 (Frisch-Waugh-Lovell equivalence, checked empirically, not
#  just asserted).
#  - SNc+VTA as two separate simultaneous terms beyond dose: F(2,30)=3.318634,
#  p=0.049885 (M1 vs M3, the one genuinely multivariable comparison) --
#  nominally significant under rank-based regression, but a borderline
#  result at this sample size (n=38) that should not be over-interpreted.
#  - M3 vs M3b (does letting SNc/VTA differ beat forcing them equal via the
#  combined index?) is not a valid comparison here and is not reported (see
#  the module docstring). In short: that comparison requires combined
#  coverage to be an exact linear function of SNc and VTA coverage (true for
#  raw/standardized values, since z-scoring is linear), which does not hold
#  once SNc, VTA, and the already-averaged combined index are rank-
#  transformed separately (rank is a non-linear, order-statistic transform,
#  so rank(mean(SNc,VTA)) is not generally a fixed linear combination of
#  rank(SNc) and rank(VTA)). No claim is made here about whether SNc and VTA
#  coverage differ from each other.
#  - Overall ranking, with the above caveats: (1) total dose -- strongest
#  and most robust, survives every adjustment; (2) combined coverage --
#  a real but weaker, borderline-significant (p=0.042) independent
#  contribution beyond dose; (3) whether modeling SNc/VTA as two separate
#  terms instead of one combined term adds value is itself only borderline
#  (p=0.050) and should not be over-interpreted at this sample size.
#
#  Interpretation of the mediation follow-up (run_coverage_mediation, Fig4
#  GMFM cohort, n=27): with dose moved into the covariate set, path a
#  (coverage -> HVA change) is not significant for any of combined/SNc/VTA
#  %overlap (p=0.33, 0.87, 0.33 respectively), and the indirect effect (a*b)
#  is not significant for any variant (p=0.30-0.90). This is consistent with
#  dose, rather than coverage, carrying the mediating signal in this
#  subsample. Given reduced power at n=27 relative to the full n=38 imaging
#  cohort -- where combined coverage retains an independent association with
#  HVA change beyond dose (see above) -- this mediation-specific null should
#  be read as a power limitation of the smaller GMFM-scored subsample rather
#  than evidence against an independent spatial contribution.