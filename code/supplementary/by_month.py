"""
by_month.py

Recomputes the overlap/HVA-change (Figure 2), AHBA/DDC (Figure 3), and
mediation (Figure 4) analyses AT EACH INDIVIDUAL FOLLOW-UP TIMEPOINT
(6/12/24 months for HVA-based analyses; 12/24 months for GMFM-based
mediation -- GMFM was not collected at 6 months) instead of the
mean-of-follow-up value used in the main figure scripts.

Every statistical and plotting function used below (partial_correlation,
evaluate_predictor, add_dose_variants, residualize_series, simple_correlation,
build_other_nuclei_dataset from figure2.py; get_gene_matrix,
bivariate_corr_all_genes, partial_corr_all_genes, residualize_series,
simple_correlation from figure3.py; plot_mediation_from_pg, get_pg_value
from figure4.py; pingouin.mediation_analysis) is imported directly from
figure2.py, figure3.py, and figure4.py and called as-is, so the by-month
results are computed with the exact same statistics and plotting code as
the main figures. The code specific to this script is data-prep "glue":
reshaping each source file so a given follow-up timepoint's rows are kept
separate instead of being averaged together before the existing functions
are called. Where a source function already returns per-visit (not yet
averaged) data (`build_other_nuclei_dataset`), it's used unmodified; where
a source function bakes the mean-of-follow-up step in before returning
(`build_snc_vta_dataset`), its early merge steps are replicated here,
stopping short of that averaging step, so per-visit rows are available to
filter by month.

Every save path here points into OUTPUT_DIR (the repo's top-level
tables/ folder). Importing figure3.py (which is not wrapped in main() -- see
that script's own docstring) re-runs its full pipeline once as a side
effect, re-writing Fig3's own repo outputs identically to what they
already are; this is deterministic and adds only a few seconds of
redundant computation to reach its function definitions.

Each by-month analysis is repeated once more with the per-visit data
averaged across timepoints first (Month 6/12/24 for HVA-based analyses,
Month 12/24 for GMFM), reproducing the main figure scripts' own
mean-of-follow-up convention through this same by-month code path. Because
the underlying data and functions are identical, this "Avg" pass serves as
a consistency check: its results should numerically match (up to the
covariate set used, which is identical) figure2_predictor_sensitivity.csv,
figure3_ahba_summary.csv, and figure4.py's own mediation console output.

OUTPUTS
-------
    tables/supptable4_bymonth_fig2_correlations.png (+ .csv)
    tables/supptable5_bymonth_fig3_correlations.png (+ .csv)
    tables/supptable7_bymonth_mediation.png (+ .csv)
Every numeric result each section computes is collated into these three
summary tables, built with the same booktabs table renderer
`supplement_tables.dataframe_to_table_figure` uses elsewhere in the repo.
Fig2 (SNc/VTA/DS + other-nuclei sensitivity) and Fig3 (DDC) each get their
own correlations table despite sharing the same bivariate/partial r,p
schema, since they're separate source figures. Mediation gets its own
table on top of that because it reports path coefficients
(a/b/c/c'/indirect), not a bivariate/partial r pair.
"""

import os
import sys
import importlib.util

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pingouin as pg

# Same directory as this script -- the booktabs table renderer used to
# build the collated summary tables at the end.
import supplement_tables as csa

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # code/supplementary -> code -> repo root

REPO_FIGURE2_DIR = os.path.join(REPO_ROOT, 'code', 'figure2')
REPO_FIGURE3_DIR = os.path.join(REPO_ROOT, 'code', 'figure3')
REPO_FIGURE4_DIR = os.path.join(REPO_ROOT, 'code', 'figure4')
REPO_RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw')
REPO_PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')

OUTPUT_DIR = os.path.join(REPO_ROOT, 'tables')

FIGURE1_CSV = os.path.join(REPO_PROCESSED_DIR, 'figure1_dataset.csv')
SNC_VTA_CSV = os.path.join(REPO_PROCESSED_DIR, 'figure2_snc_vta_dataset.csv')
CLINICAL_CSV = os.path.join(REPO_RAW_DIR, 'ClinicalData.csv')

HVA_MONTHS = ['Month 6', 'Month 12', 'Month 24']       # + 'Avg' handled separately
GMFM_MONTHS = ['GMFM_12m', 'GMFM_24m']                  # + 'Avg' -- no 6mo GMFM data

MONTH_ORDER = {'Avg': 0, 'Month 6': 1, 'Month 12': 2, 'Month 24': 3}   # Avg first, then ascending


def _load_module(name, path):
    """Load one of the repo's figure scripts as an importable module by file
    path (these scripts aren't a package). Fig2/Fig4 are import-safe (their
    heavy work is behind `if __name__ == '__main__'`); Fig3 runs its full
    pipeline at import time regardless -- see module docstring."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


progress("Generating by-month supplementary analyses (Figures 2/3/4 recomputed per follow-up timepoint)...")

os.makedirs(OUTPUT_DIR, exist_ok=True)

progress("Loading figure2.py/figure3.py/figure4.py pipelines (this re-runs Figure 3's full pipeline once)...")
print('=' * 80)
print('Loading figure2.py, figure3.py, and figure4.py as modules (Fig3 will run its full pipeline once)')
print('=' * 80)
fig2 = _load_module('figure2_src', os.path.join(REPO_FIGURE2_DIR, 'figure2.py'))
fig4 = _load_module('figure4_src', os.path.join(REPO_FIGURE4_DIR, 'figure4.py'))
fig3 = _load_module('figure3_src', os.path.join(REPO_FIGURE3_DIR, 'figure3.py'))


# =============================================================================
# SECTION 1 -- FIGURE 2 BY MONTH: SNc/VTA/DS (Dopamine System) primary + other-nuclei
# sensitivity, partial correlation with HVA change (Z_Change)
# =============================================================================

def load_snc_vta_by_visit():
    """
    Reproduces figure2.py's build_snc_vta_dataset() up to (but not
    including) its FU-restriction + groupby('Subject').mean() step, so
    per-(Subject, FU) rows are available to filter by month instead of
    always averaging across Month 6/12/24. The merge performed here is
    identical to that function's.
    """
    # figure1_dataset.csv ships with the anonymized 'Subject_ID' column
    # name; renamed to 'Subject' here to match this function's own merge
    # keys below.
    fig1 = pd.read_csv(FIGURE1_CSV).rename(columns={'Subject_ID': 'Subject'})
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
    return df_merged


def build_month_snc_vta(df_visit, month):
    """month: 'Month 6'/'Month 12'/'Month 24' (single-timepoint rows) or
    'Avg' (mean across all three, per subject) -- exactly the aggregation
    figure2.py's build_snc_vta_dataset() itself applies."""
    if month == 'Avg':
        d = df_visit[df_visit['FU'].isin(HVA_MONTHS)].dropna(subset=[fig2.OUTCOME]).copy()
        d = d.groupby('Subject').mean(numeric_only=True).reset_index()
    else:
        d = df_visit[df_visit['FU'] == month].dropna(subset=[fig2.OUTCOME]).copy()

    fig2.add_dose_variants(d, 'SNc_Vol_overlap_perc', 'Total_dose_decimal', 'Conc_decimal',
                           fig2.NUCLEUS_VOLUMES['SNc'], 'Volume (mm3)', prefix='SNc')
    fig2.add_dose_variants(d, 'VTA_Vol_overlap_perc', 'Total_dose_decimal', 'Conc_decimal',
                           fig2.NUCLEUS_VOLUMES['VTA'], 'Volume (mm3)', prefix='VTA')
    for key in fig2.PREDICTOR_VARIANTS:
        d[f'DCI_AM_{key}'] = d[[f'SNc_{key}', f'VTA_{key}']].mean(axis=1)
    return d


def run_fig2_bymonth():
    progress("Running Figure 2 by-month analysis (SNc/VTA/DS + other-nuclei sensitivity)...")
    print('\n' + '=' * 80)
    print('FIGURE 2 BY MONTH -- SNc/VTA/DS (primary) + other-nuclei sensitivity')
    print('=' * 80)

    rows = []   # collated into table_bymonth_correlations.png at the end -- see build_summary_tables()

    df_visit = load_snc_vta_by_visit()
    df_nuclei_visit = fig2.build_other_nuclei_dataset()   # already per-visit; read-only, no side effects

    # Display label 'DS' (Dopamine System) for the combined SNc+VTA index --
    # short for figure2.py's own 'Dopaminergic system' label. The dict maps
    # display label -> actual column prefix; the underlying data column
    # built in build_month_snc_vta() stays 'DCI_AM_<variant>' (matching
    # figure2.py's own naming), only the printed/plotted/tabulated label
    # changes.
    components = {'SNc': 'SNc', 'VTA': 'VTA', 'DS': 'DCI_AM'}
    variant_key = fig2.PRIMARY_VARIANT     # 'effdose_reached' -- the predictor variant figure2.py designates as primary
    variant_label = fig2.AXIS_LABEL_SHORT[variant_key]

    for month in HVA_MONTHS + ['Avg']:
        print(f'\n--- {month} ---')
        d = build_month_snc_vta(df_visit, month)
        covariates_df = d[fig2.COVARIATES]

        for comp_key, prefix in components.items():
            x_col = f'{prefix}_{variant_key}'
            res = fig2.evaluate_predictor(d, x_col, fig2.OUTCOME, covariates_df, method='spearman')
            print(f'[{comp_key} | {variant_label} | n={res["n"]}] '
                  f'bivariate rho={res["bivariate_r"]:.3f} p={res["bivariate_p"]:.4f} | '
                  f'partial rho={res["partial_r"]:.3f} p={res["partial_p"]:.4f}')
            rows.append(dict(Figure='Fig2', Analysis=comp_key, Month=month, N=res['n'],
                              bivariate_r=res['bivariate_r'], bivariate_p=res['bivariate_p'],
                              partial_r=res['partial_r'], partial_p=res['partial_p']))

        # --- Other-nuclei sensitivity (primary variant only; printed, not plotted).
        other_labels = sorted(set(df_nuclei_visit['Label'].unique()) - {'SNc', 'VTA'})
        for label in other_labels:
            d_ncl = df_nuclei_visit[df_nuclei_visit['Label'] == label]
            if month == 'Avg':
                d_ncl = d_ncl[d_ncl['FU'].isin(HVA_MONTHS)].dropna(subset=[fig2.OUTCOME])
                d_ncl = d_ncl.groupby('Subject').mean(numeric_only=True).reset_index()
            else:
                d_ncl = d_ncl[d_ncl['FU'] == month].dropna(subset=[fig2.OUTCOME]).copy()
            if len(d_ncl) < 5:
                continue
            x_col = variant_key   # build_other_nuclei_dataset's add_dose_variants(prefix='') -> plain names
            res = fig2.evaluate_predictor(d_ncl, x_col, fig2.OUTCOME, d_ncl[fig2.COVARIATES], method='spearman')
            print(f'  [Other nucleus: {label} | n={res["n"]}] '
                  f'bivariate rho={res["bivariate_r"]:.3f} p={res["bivariate_p"]:.4f} | '
                  f'partial rho={res["partial_r"]:.3f} p={res["partial_p"]:.4f}')
            rows.append(dict(Figure='Fig2', Analysis=label, Month=month, N=res['n'],
                              bivariate_r=res['bivariate_r'], bivariate_p=res['bivariate_p'],
                              partial_r=res['partial_r'], partial_p=res['partial_p']))

    return rows


# =============================================================================
# SECTION 2 -- FIGURE 3 BY MONTH: DDC (Gene_Norm) partial correlation with
# HVA change (Z_Change), reusing figure3.py's vectorized machinery
# restricted to the single DDC gene column.
# =============================================================================

def load_hva_zchange_by_visit():
    """One row per (Subject, FU) with the HVA Z_Change value -- Label doesn't
    matter for a metabolite Z-score (it's identical across all 4 Pauli
    labels for a given Subject/FU, a side effect of how figure1_dataset.csv
    was built), so any single Label is a valid, non-duplicated source."""
    # figure1_dataset.csv ships with the anonymized 'Subject_ID' column
    # name; renamed to 'Subject' here to match this function's own filters.
    fig1 = pd.read_csv(FIGURE1_CSV).rename(columns={'Subject_ID': 'Subject'})
    d = fig1[(fig1['Group'] == 'HVA') & (fig1['Label'] == 'SNc')][['Subject', 'FU', 'Z_Change']]
    return d.drop_duplicates(subset=['Subject', 'FU'])


def run_fig3_bymonth():
    progress("Running Figure 3 by-month analysis (DDC partial correlation with HVA change)...")
    print('\n' + '=' * 80)
    print('FIGURE 3 BY MONTH -- DDC (Gene_Norm) partial correlation with HVA change')
    print('=' * 80)

    rows = []   # collated into table_bymonth_correlations.png at the end -- see build_summary_tables()

    hva_visit = load_hva_zchange_by_visit()
    gene_matrix_full = fig3.get_gene_matrix('Gene_Norm', 'full')      # (43 subjects x ~17k genes), reused as-is
    ddc_full = gene_matrix_full[[fig3.GENE_OF_INTEREST]]               # single-column matrix, DDC only
    covariates_full = fig3.subj_meta.loc[fig3.SUBJECT_SETS['full'], fig3.COVARIATES_ALL]

    for month in HVA_MONTHS + ['Avg']:
        print(f'\n--- {month} ---')

        if month == 'Avg':
            y_series = hva_visit[hva_visit['FU'].isin(HVA_MONTHS)].groupby('Subject')['Z_Change'].mean()
        else:
            y_series = hva_visit[hva_visit['FU'] == month].set_index('Subject')['Z_Change']

        subjects = [s for s in fig3.SUBJECT_SETS['full'] if s in y_series.index and pd.notna(y_series[s])]
        y = y_series.loc[subjects]
        ddc = ddc_full.loc[subjects]
        cov = covariates_full.loc[subjects]

        r_biv, p_biv = fig3.bivariate_corr_all_genes(ddc, y.values, method='spearman')
        r_part, p_part = fig3.partial_corr_all_genes(ddc, y.values, cov, method='spearman')
        gene = fig3.GENE_OF_INTEREST
        print(f'[DDC | n={len(subjects)}] bivariate rho={r_biv[gene]:.3f} p={p_biv[gene]:.4f} | '
              f'partial rho={r_part[gene]:.3f} p={p_part[gene]:.4f}')
        rows.append(dict(Figure='Fig3', Analysis='DDC (AHBA)', Month=month, N=len(subjects),
                          bivariate_r=r_biv[gene], bivariate_p=p_biv[gene],
                          partial_r=r_part[gene], partial_p=p_part[gene]))

    return rows


# =============================================================================
# SECTION 3 -- FIGURE 4 BY MONTH: mediation (DCI_AM -> HVA change -> GMFM
# change) at 12 and 24 months (no 6-month GMFM data exists).
# =============================================================================

def load_gmfm_zchange_by_visit():
    """Reproduces figure4.py main()'s df_long/df_bilat construction up to
    (not including) its final mean-of-12/24mo averaging step, so each GMFM
    timepoint's Z_GMFM_Change stays separate."""
    df_outc = pd.read_csv(CLINICAL_CSV)
    # Strips the site-code hyphen (e.g. "SITE-001" -> "SITE001") to match
    # figure1.py/figure2.py's own hyphen-free Subject convention; a no-op
    # on already-anonymized IDs, which carry no hyphen.
    df_outc['Subject ID'] = df_outc['Subject ID'].str.replace('-', '', regex=False)
    df_outc['Group'] = 'GMFM'

    df_long = pd.melt(df_outc, id_vars=['Subject ID', 'Group'], value_vars=['GMFM_BL', 'GMFM_12m', 'GMFM_24m'],
                      var_name='Timepoint', value_name='Value')
    baseline_stats = (df_long[df_long['Timepoint'] == 'GMFM_BL'].groupby(['Group'])['Value']
                      .agg(['mean', 'std']).rename(columns={'mean': 'mu', 'std': 'sigma'}).reset_index())
    df_bilat = df_long.merge(baseline_stats, on=['Group'], how='left')
    df_bilat['Z_Value'] = (df_bilat['Value'] - df_bilat['mu']) / df_bilat['sigma']
    z_baseline = (df_bilat[df_bilat['Timepoint'] == 'GMFM_BL'][['Subject ID', 'Group', 'Z_Value']]
                 .rename(columns={'Z_Value': 'Z_Baseline'}))
    df_bilat = df_bilat.merge(z_baseline, on=['Subject ID', 'Group'], how='left')
    df_bilat['Z_GMFM_Change'] = df_bilat['Z_Value'] - df_bilat['Z_Baseline']
    return df_bilat[df_bilat['Timepoint'] != 'GMFM_BL'][['Subject ID', 'Timepoint', 'Z_GMFM_Change']]


def run_fig4_bymonth():
    progress("Running Figure 4 by-month analysis (mediation: DCI_AM -> HVA change -> GMFM change)...")
    print('\n' + '=' * 80)
    print('FIGURE 4 BY MONTH -- mediation: DCI_AM -> HVA change -> GMFM change')
    print('=' * 80)

    # Z_Change here (mean of Month 6/12/24) is read straight from
    # figure2_snc_vta_dataset.csv, not recomputed -- this is the exact
    # mediator value figure4.py's own mediation model uses (df_nt =
    # pd.read_csv(SNC_VTA_CSV); Fig4 never recomputes Z_Change itself). This
    # keeps the 'Avg' pass below a faithful consistency check: the mediation
    # model always pairs the HVA mean-of-6/12/24 with the GMFM
    # mean-of-12/24, even though those two "Avg"s span different sets of
    # timepoints.
    # figure2_snc_vta_dataset.csv ships with the anonymized 'Subject_ID'
    # column name; renamed to 'Subject' here to match this function's own
    # merge keys below.
    snc_vta = pd.read_csv(SNC_VTA_CSV).rename(columns={'Subject_ID': 'Subject'})[
        ['Subject', 'Age', 'Sex_bin', 'Z_Baseline', 'Volume (mm3)', 'Z_Change', fig4.DCI_AM_COLUMN]]
    snc_vta = snc_vta.rename(columns={fig4.DCI_AM_COLUMN: 'DCI_AM', 'Z_Change': 'Z_Change_avg'})
    hva_visit = load_hva_zchange_by_visit()
    gmfm_visit = load_gmfm_zchange_by_visit()

    rows = []   # collated into table_bymonth_mediation.png at the end -- see build_summary_tables()

    timepoint_map = {'Month 12': 'GMFM_12m', 'Month 24': 'GMFM_24m'}

    # Two covariate specs per month: the primary full set, and a parsimonious
    # Age-only spec -- Age is the one covariate `run_covariate_contribution`/
    # figure2.py showed has a robust independent association with HVA
    # change across every primary predictor, so it's kept alone as a
    # degrees-of-freedom-saving check at this small per-month sample size.
    covariate_specs = [
        ('Full', ['Age', 'Sex_bin', 'Z_Baseline', 'Volume (mm3)']),
        ('Age-only', ['Age']),
    ]

    for label in ['Month 12', 'Month 24', 'Avg']:

        if label == 'Avg':
            hva = snc_vta.set_index('Subject')['Z_Change_avg']   # mean of Month 6/12/24, as in Fig2/Fig4
            gmfm = gmfm_visit.groupby('Subject ID')['Z_GMFM_Change'].mean()   # mean of Month 12/24, as in Fig4
        else:
            hva = hva_visit[hva_visit['FU'] == label].set_index('Subject')['Z_Change']
            gmfm = gmfm_visit[gmfm_visit['Timepoint'] == timepoint_map[label]].set_index('Subject ID')['Z_GMFM_Change']

        df_full = snc_vta.merge(hva.rename('Z_Change'), left_on='Subject', right_index=True)
        df_full = df_full.merge(gmfm.rename('Z_GMFM_Change'), left_on='Subject', right_index=True)

        for spec_label, bymonth_covar in covariate_specs:
            print(f'\n--- {label} | covariates = {bymonth_covar} ---')
            df = df_full.dropna(subset=['DCI_AM', 'Z_Change', 'Z_GMFM_Change'] + bymonth_covar)
            print(f'n = {len(df)}')

            med = pg.mediation_analysis(
                data=fig4.standardize_for_mediation(df, ['DCI_AM', 'Z_Change', 'Z_GMFM_Change'] + bymonth_covar),
                x='DCI_AM', m='Z_Change', y='Z_GMFM_Change',
                covar=bymonth_covar, n_boot=5000, seed=42,
            )
            print(med)

            ab, p_ab = fig4.plot_mediation_from_pg(
                med, x_label='Effective\nDose', m_label='HVA\nChange', y_label='GMFM\nChange',
                decimals=2, figsize=(20, 20), scale_multiplier=1.3,
            )
            print(f'Indirect effect (a*b) = {ab:.4f}, p = {p_ab:.4f}')

            # Re-reads the same path values plot_mediation_from_pg pulled
            # out of `med`, for the summary table.
            rows.append(dict(
                Month=label, Covariates=spec_label, N=len(df),
                a=fig4.get_pg_value(med, 'Z_Change ~ X', 'coef'), p_a=fig4.get_pg_value(med, 'Z_Change ~ X', 'pval'),
                b=fig4.get_pg_value(med, 'Y ~ Z_Change', 'coef'), p_b=fig4.get_pg_value(med, 'Y ~ Z_Change', 'pval'),
                c_total=fig4.get_pg_value(med, 'Total', 'coef'), p_c=fig4.get_pg_value(med, 'Total', 'pval'),
                c_direct=fig4.get_pg_value(med, 'Direct', 'coef'), p_direct=fig4.get_pg_value(med, 'Direct', 'pval'),
                ab=ab, p_ab=p_ab,
            ))

    return rows


# =============================================================================
# SUMMARY TABLES -- collate every by-month result above into two table
# figures (one row per analysis x month) instead of requiring the dense
# per-analysis scatter/mediation plots to be paged through one at a time.
# Rendered with supplement_tables.dataframe_to_table_figure -- the
# same booktabs renderer the demographics/sensitivity supplement tables use.
# =============================================================================

FIG2_ANALYSIS_ORDER = {'SNc': 0, 'VTA': 1, 'DS': 2, 'DR': 3, 'GPi': 4,
                        'RN': 5, 'SNr': 6, 'STN': 7, 'DDC (AHBA)': 8}


def build_summary_tables(corr_rows, mediation_rows):
    progress("Building summary tables (collated across all by-month analyses)...")
    print('\n' + '=' * 80)
    print('BUILDING SUMMARY TABLES (collated across all by-month analyses)')
    print('=' * 80)

    # --- Correlations: Fig2 and Fig3 tables (see module docstring).
    df_all = pd.DataFrame(corr_rows)
    df_all['_a'] = df_all['Analysis'].map(FIG2_ANALYSIS_ORDER).fillna(99)
    df_all['_m'] = df_all['Month'].map(MONTH_ORDER)
    # Sorted by month first, then analysis -- so each table reads as
    # "Month 6 (all analyses), Month 12 (all analyses), ..." rather than
    # grouped by analysis first.
    df_all = df_all.sort_values(['_m', '_a']).drop(columns=['_a', '_m']).reset_index(drop=True)

    corr_columns = ['Analysis', 'Month', 'N', 'bivariate_r', 'bivariate_p', 'partial_r', 'partial_p',
                    'significant_partial']
    corr_column_labels = {'bivariate_r': 'Bivariate ρ', 'bivariate_p': 'Bivariate p',
                           'partial_r': 'Partial ρ', 'partial_p': 'Partial p',
                           'significant_partial': 'Sig. (p<0.05)'}
    corr_float_format = {'bivariate_r': '{:.2f}', 'bivariate_p': '{:.3f}',
                          'partial_r': '{:.2f}', 'partial_p': '{:.3f}'}

    SUPPTABLE_NUM = {'Fig2': 4, 'Fig3': 5}
    for fig_key in ['Fig2', 'Fig3']:
        df_fig = df_all[df_all['Figure'] == fig_key].drop(columns='Figure').reset_index(drop=True)
        df_fig['significant_partial'] = np.where(df_fig['partial_p'] < fig2.ALPHA, 'Yes', 'No')
        table_name = f'supptable{SUPPTABLE_NUM[fig_key]}_bymonth_{fig_key.lower()}_correlations'
        csv_path = os.path.join(OUTPUT_DIR, f'{table_name}.csv')
        df_fig.to_csv(csv_path, index=False)
        # Fig2's 'Analysis' column is entirely nuclei (SNc/VTA/DS + the
        # other-nuclei sensitivity check), so it reads better as 'Nucleus'
        # there; Fig3's is just 'DDC (AHBA)' every row, so it keeps the
        # generic 'Analysis' label. Likewise, a rule between each month's
        # block of nucleus rows is only meaningful for Fig2 (multiple rows
        # per month) -- Fig3 already has exactly one row per month.
        column_labels = dict(corr_column_labels)
        rule_after_rows = None
        if fig_key == 'Fig2':
            column_labels['Analysis'] = 'Nucleus'
            rule_after_rows = csa.group_boundaries(df_fig['Month'])
        csa.dataframe_to_table_figure(
            df_fig,
            save_path=os.path.join(OUTPUT_DIR, f'{table_name}.png'),
            columns=corr_columns,
            column_labels=column_labels,
            float_format=corr_float_format,
            align={'significant_partial': 'right'},
            rule_after_rows=rule_after_rows,
        )
        print(f'Saved: {csv_path}')

    # --- Mediation: Fig4 path coefficients table (see module docstring).
    # Two covariate specs per month (Full, Age-only -- see run_fig4_bymonth),
    # sorted month-first with Full before Age-only within each month, so
    # each month's pair reads together (the same grouping convention used
    # for dose_vs_coverage.py's %overlap +Dose/No-dose pairing).
    COVARIATE_SPEC_ORDER = {'Full': 0, 'Age-only': 1}
    df_med = pd.DataFrame(mediation_rows)
    df_med['_m'] = df_med['Month'].map(MONTH_ORDER)
    df_med['_c'] = df_med['Covariates'].map(COVARIATE_SPEC_ORDER)
    df_med = df_med.sort_values(['_m', '_c']).drop(columns=['_m', '_c']).reset_index(drop=True)

    med_csv = os.path.join(OUTPUT_DIR, 'supptable7_bymonth_mediation.csv')
    df_med.to_csv(med_csv, index=False)
    csa.dataframe_to_table_figure(
        df_med,
        save_path=os.path.join(OUTPUT_DIR, 'supptable7_bymonth_mediation.png'),
        columns=['Month', 'Covariates', 'N', 'a', 'p_a', 'b', 'p_b', 'c_total', 'p_c',
                 'c_direct', 'p_direct', 'ab', 'p_ab'],
        column_labels={'a': 'Path a (β)', 'p_a': 'p', 'b': 'Path b (β)', 'p_b': 'p',
                        'c_total': 'Total c (β)', 'p_c': 'p', 'c_direct': "Direct c' (β)",
                        'p_direct': 'p', 'ab': 'Indirect a·b', 'p_ab': 'p'},
        float_format={'a': '{:.3f}', 'b': '{:.3f}', 'c_total': '{:.3f}', 'c_direct': '{:.3f}',
                      'ab': '{:.3f}', 'p_a': '{:.3f}', 'p_b': '{:.3f}', 'p_c': '{:.3f}',
                      'p_direct': '{:.3f}', 'p_ab': '{:.3f}'},
        rule_after_rows=csa.group_boundaries(df_med['Month']),
    )
    print(f'Saved: {med_csv}')


# =============================================================================
# MAIN
# =============================================================================

def main():
    corr_rows = run_fig2_bymonth() + run_fig3_bymonth()
    mediation_rows = run_fig4_bymonth()
    build_summary_tables(corr_rows, mediation_rows)
    print('\n' + '=' * 80)
    print('DONE.')
    print('=' * 80)
    progress(f"Done. By-month supplementary tables saved to {OUTPUT_DIR}.")


if __name__ == '__main__':
    main()
