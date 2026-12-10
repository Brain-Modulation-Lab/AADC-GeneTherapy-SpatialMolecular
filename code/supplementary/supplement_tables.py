"""
supplement_tables.py

Utilities for turning analysis output CSVs into publication-style table
FIGURES (PNG/PDF images of a nicely formatted table), for use as
supplementary tables in the manuscript. Config-driven: each entry in
TABLE_CONFIGS below is a generic, reusable "CSV -> table figure" render step.

Rendered with matplotlib directly (rules + text), not `ax.table`, for full
control over a classic LaTeX/booktabs look: serif font, no fills or
vertical grid lines, just a top rule, a rule under the header, and a bottom
rule -- text columns left-aligned, numeric columns right-aligned.

HOW TO USE
----------
1. Add an entry to TABLE_CONFIGS below with the input CSV path and the
   output image path, plus (optionally) which columns to show, how to
   relabel/format them, and a title.
2. Run the script: every configured table is rendered and saved.

Paths are defined directly in this script (TABLE_CONFIGS below) rather than
via command-line arguments.
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # code/supplementary -> code -> repo root
REPO_PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
REPO_RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw')
OUTPUT_DIR = os.path.join(REPO_ROOT, 'tables')

DOSING_XLSX = os.path.join(REPO_RAW_DIR, 'AADC_Vector_Dosing.xlsx')
NT_XLSX = os.path.join(REPO_RAW_DIR, 'AADC_NT.xlsx')
CLINICAL_CSV = os.path.join(REPO_RAW_DIR, 'ClinicalData.csv')

DEMOGRAPHICS_CSV = os.path.join(OUTPUT_DIR, 'supptable1_demographics.csv')
DEMOGRAPHICS_PNG = os.path.join(OUTPUT_DIR, 'supptable1_demographics.png')
DOSE_DISPLAY_SCALE = 1e11   # Total dose (vg) / Vector Conc (vg/mL) shown as (x 10^11)

FIGURE_DPI = 300

# ---------------------------------------------------------------------------
# Classic LaTeX/booktabs table style -- change these to reskin every table
# at once. No fills, no vertical rules -- just a top rule, a rule under the
# header, and a bottom rule, in a serif face.
# ---------------------------------------------------------------------------
STYLE = dict(
    rule_color='black',
    rule_width_thick=1.3,       # \toprule / \bottomrule
    rule_width_thin=0.8,        # \midrule (under the header)
    text_color='black',
    # Serif stack: picks the first available. "CMU Serif"/"Computer Modern"
    # give the closest match to real LaTeX output if installed; DejaVu Serif
    # (bundled with matplotlib) is the reliable fallback everywhere else.
    font_family='serif',
    font_serif=['CMU Serif', 'Computer Modern Roman', 'Times New Roman',
                'Nimbus Roman', 'DejaVu Serif'],
    header_fontsize=12,
    body_fontsize=11,
    title_fontsize=13,
    header_bold=True,
    row_height=0.27,            # inches per row -- tighter than a sans "modern" table
    header_height=0.34,         # inches
    col_padding=0.30,           # inches of horizontal padding per column
    min_col_width=0.85,         # inches
    cell_inset=0.12,            # inches of inset from a column's edge for left/right-aligned text
)

# ---------------------------------------------------------------------------
# Table definitions: one entry per table figure to generate. Add more here
# as new supplementary tables are needed.
# ---------------------------------------------------------------------------
TABLE_CONFIGS = [
    dict(
        csv_path=os.path.join(REPO_PROCESSED_DIR, 'figure2_predictor_sensitivity.csv'),
        output_path=os.path.join(OUTPUT_DIR, 'supptable3_predictor_sensitivity.png'),
        columns=['nucleus', 'predictor_variant', 'n', 'bivariate_r', 'bivariate_p',
                 'partial_r', 'partial_p', 'significant_partial'],
        column_labels={
            'nucleus': 'Nucleus',
            'predictor_variant': 'Predictor',
            'n': 'N',
            'bivariate_r': 'Bivariate ρ',
            'bivariate_p': 'Bivariate p',
            'partial_r': 'Partial ρ',
            'partial_p': 'Partial p',
            'significant_partial': 'Sig. (p<0.05)',
        },
        float_format={'bivariate_r': '{:.2f}', 'partial_r': '{:.2f}',
                      'bivariate_p': '{:.3f}', 'partial_p': '{:.3f}'},
        align={'significant_partial': 'right'},
        # Primary sort: predictor variant, Effective Dose (Volume Overlap x
        # Dose / Vd) -- the primary variant used everywhere else in the
        # paper -- on top. Secondary sort, within each predictor block:
        # DS/SNc/VTA (the 3 nuclei this paper's own analysis centers on)
        # on top, followed by the other-nuclei sensitivity check
        # (DR/GPi/RN/SNr/STN, unlisted here so they keep the CSV's original
        # relative order via the stable sort). group_by draws a rule after
        # each predictor's block of nucleus rows.
        sort_by=[
            ('predictor_key', {'effdose_reached': 0, 'vol_overlap': 1, 'effdose_conc': 2}),
            ('nucleus', {'Dopaminergic system': 0, 'SNc': 1, 'VTA': 2}),
        ],
        value_replace={'nucleus': {'Dopaminergic system': 'DS'}},
        group_by='predictor_key',
    ),
    # The actual models (linear probability, continuous logistic, step-
    # threshold; unadjusted + covariate-adjusted) behind the delta-AIC
    # values reported in the manuscript text for OGC Resolution, Insomnia,
    # and Dyskinesia. Computed and saved by figure4.py
    # (run_threshold_model_table, right after Panel 5) -- this entry only
    # renders that already-computed CSV; no analysis happens here.
    dict(
        csv_path=os.path.join(REPO_PROCESSED_DIR, 'figure4_threshold_model_comparison.csv'),
        output_path=os.path.join(OUTPUT_DIR, 'supptable8_threshold_model_comparison.png'),
        columns=['outcome', 'predictor', 'Covariates', 'model', 'AIC', 'BIC', 'pseudo_R2',
                 'n', 'events', 'nonevents', 'Delta_AIC_vs_step'],
        column_labels={'outcome': 'Outcome', 'predictor': 'Predictor', 'model': 'Model',
                        'pseudo_R2': 'Pseudo R²', 'n': 'N', 'events': 'Events', 'nonevents': 'Non-events',
                        # Per-row: AIC(this row's model) - AIC(step) -- positive
                        # means Step fits better than this row's model. Blank on
                        # the step_threshold row itself (self-comparison).
                        'Delta_AIC_vs_step': 'ΔAIC (vs. Step)'},
        float_format={'AIC': '{:.1f}', 'BIC': '{:.1f}', 'pseudo_R2': '{:.3f}',
                      'Delta_AIC_vs_step': '{:.1f}'},
        # Outcome primary, predictor secondary -- applied to the RAW (pre-
        # value_replace) column values, so e.g. OGC's two predictor blocks
        # sort the same way (Effective Dose before HVA Change) as Insomnia's
        # and Dyskinesia's, rather than each outcome keeping whatever order
        # its pairs happened to be generated in.
        sort_by=[
            ('outcome', {'OGC_Resolution': 0, 'Insomnia_event': 1, 'Dyskinesia_event': 2}),
            ('predictor', {'DCI_AM': 0, 'Z_Change': 1}),
        ],
        # Publication-facing relabeling only -- the underlying CSV keeps its
        # technical column values (Group, used for rule_after_rows below, is
        # computed from those raw values before this replacement is applied,
        # so it's unaffected).
        value_replace={
            'outcome': {'OGC_Resolution': 'OGC Resolution', 'Insomnia_event': 'Insomnia',
                        'Dyskinesia_event': 'Dyskinesia'},
            'predictor': {'Z_Change': 'HVA Change', 'DCI_AM': 'Effective Dose'},
            'model': {'linear_probability': 'Linear probability', 'logistic_sigmoid': 'Continuous logistic',
                      'step_threshold': 'Step-threshold logistic'},
        },
        group_by='Group',   # rule after each (outcome, predictor, Covariates) triplet of 3 model rows
    ),
]

# Console output is verbose by default -- pass --verbose/-v to see it.
# Without that flag, only short progress messages are shown.
VERBOSE = '--verbose' in sys.argv or '-v' in sys.argv
_real_print = print


def print(*args, **kwargs):
    if VERBOSE:
        _real_print(*args, **kwargs)


def progress(msg):
    _real_print(msg)


# =============================================================================
# DEMOGRAPHICS AND BASELINE CHARACTERISTICS TABLE
#
# Pulls together per-subject demographics/dosing (AADC_Vector_Dosing.xlsx),
# CSF HVA at Baseline/6/12/24mo (AADC_NT.xlsx), and GMFM at
# Baseline/12/24mo (ClinicalData.csv) into one
# per-subject listing, with N / Mean +/- SD / Median [Min, Max] summary rows
# appended at the bottom. Subject ID uses the same "Subject NN" format
# across all three raw files (matching figure2_snc_vta_dataset.csv's own
# Subject_ID column), so no ID reformatting is needed to merge them.
# =============================================================================

_SUPERSCRIPT = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def _superscript(n):
    return str(n).translate(_SUPERSCRIPT)


def _fmt1(value):
    return '—' if pd.isna(value) else f'{value:.1f}'


def _mean_sd(series):
    s = series.dropna()
    if len(s) == 0:
        return '—'
    return f'{s.mean():.1f} ± {s.std(ddof=1):.1f}'


def _median_range(series):
    s = series.dropna()
    if len(s) == 0:
        return '—'
    return f'{s.median():.1f} [{s.min():.1f}, {s.max():.1f}]'


def _n_available(series):
    return str(int(series.notna().sum()))


# Column headers for the two large-magnitude dosing columns, with the
# display scale spelled out (e.g. "Total dose (x10^11 vg)").
DOSE_COL = f'Total dose (×10{_superscript(11)} vg)'
CONC_COL = f'Vector Conc (×10{_superscript(11)} vg/mL)'

# Table columns actually shown: Baseline kept on its own, but the follow-up
# timepoints are compressed into a single "FU" average per outcome (mean of
# Month 6/12/24 for the CSF metabolites, Month 12/24 for GMFM) -- same
# mean-of-follow-up convention Fig1/figure2.py use throughout the repo,
# and it keeps this table from sprawling across 4 timepoints x 3 outcomes.
# All individual timepoints are still preserved in DEMOGRAPHICS_CSV; only
# the rendered table figure is compressed.
HVA_COLS = ['HVA BL', 'HVA FU']
OMD_COLS = ['3OMD BL', '3OMD FU']
GMFM_COLS = ['GMFM BL', 'GMFM FU']
HVA_FU_SOURCE = ['HVA 6mo', 'HVA 12mo', 'HVA 24mo']
OMD_FU_SOURCE = ['3OMD 6mo', '3OMD 12mo', '3OMD 24mo']
GMFM_FU_SOURCE = ['GMFM 12mo', 'GMFM 24mo']

# Shared FU-row -> column-name mapping for both CSF metabolites tracked in
# AADC_NT.xlsx -- HVA and 3OMD use identical (Group, FU) row structure.
_FU_MAP = {'Baseline_avg': 'BL', 'Month 6': '6mo', 'Month 12': '12mo', 'Month 24': '24mo'}

# Alignment for the pre-formatted display table below -- every cell is
# already a string (mixing per-subject numbers with summary-row text like
# "9.5 ± 5.1"), so dataframe_to_table_figure's automatic numeric-dtype
# detection doesn't apply here and every column's alignment must be given
# explicitly.
DEMOGRAPHICS_ALIGN = {
    'Subject ID': 'left', 'Sex': 'center', 'Age (y)': 'right',
    DOSE_COL: 'right', CONC_COL: 'right', 'Infusion Vol. (mL)': 'right',
    **{c: 'right' for c in HVA_COLS}, **{c: 'right' for c in OMD_COLS},
    **{c: 'right' for c in GMFM_COLS},
}


def build_demographics_table():
    """
    Returns (raw_df, display_df):
      raw_df     -- one row per subject, original numeric dtypes, Subject ID
                     already de-identified (saved to DEMOGRAPHICS_CSV for
                     reuse elsewhere).
      display_df -- raw_df's rows reformatted to display strings, with
                     N / Mean +/- SD / Median [Min, Max] summary rows
                     appended -- ready for dataframe_to_table_figure.
    """
    dosing = pd.read_excel(DOSING_XLSX)[
        ['Subject ID', 'Sex', 'Age (y)', 'Total dose (vg)', 'Vector Conc (vg/mL)', 'Infusion Vol. (mL)']
    ]

    def extract_nt_metabolite(nt_df, group, col_prefix):
        """Pivot one metabolite's (Group, FU) rows in the wide CSF-neurotransmitter
        sheet into a per-subject frame with columns like "HVA BL", "HVA 6mo", ..."""
        col_map = {fu: f'{col_prefix} {suffix}' for fu, suffix in _FU_MAP.items()}
        sub = nt_df[(nt_df['Group'] == group) & (nt_df['FU'].isin(col_map))].set_index('FU').drop(columns='Group')
        sub = sub.rename(index=col_map).T
        sub.index.name = 'Subject ID'
        sub = sub.reset_index()
        for col in col_map.values():
            sub[col] = pd.to_numeric(sub[col], errors='coerce')  # a stray '-' entry becomes NaN
        return sub

    nt = pd.read_excel(NT_XLSX, sheet_name='CSF neurotransmitters')
    hva = extract_nt_metabolite(nt, 'HVA', 'HVA')
    omd = extract_nt_metabolite(nt, '3OMD', '3OMD')

    clinical = pd.read_csv(CLINICAL_CSV)[['Subject ID', 'GMFM_BL', 'GMFM_12m', 'GMFM_24m']]
    clinical = clinical.rename(columns={'GMFM_BL': 'GMFM BL', 'GMFM_12m': 'GMFM 12mo', 'GMFM_24m': 'GMFM 24mo'})

    # left-merge onto dosing (the authoritative 45-subject enrollment list) --
    # missing HVA/3OMD/GMFM follow-up for a given subject/timepoint surfaces
    # as NaN (displayed as "—"), not a dropped row.
    raw_df = (dosing.merge(hva, on='Subject ID', how='left')
                    .merge(omd, on='Subject ID', how='left')
                    .merge(clinical, on='Subject ID', how='left'))

    # Mean-of-follow-up columns (Month 6/12/24 for the metabolites, 12/24 for
    # GMFM) -- computed on top of, not instead of, the individual timepoints,
    # so DEMOGRAPHICS_CSV keeps the full per-timepoint data even though the
    # rendered table only shows Baseline + this average.
    raw_df['HVA FU'] = raw_df[HVA_FU_SOURCE].mean(axis=1, skipna=True)
    raw_df['3OMD FU'] = raw_df[OMD_FU_SOURCE].mean(axis=1, skipna=True)
    raw_df['GMFM FU'] = raw_df[GMFM_FU_SOURCE].mean(axis=1, skipna=True)

    # Subject ID is already de-identified (data/raw/AADC_Vector_Dosing.xlsx
    # ships with the same "Subject NN" labels used throughout this repo),
    # so this sort is a stable, reproducible ordering.
    raw_df = raw_df.sort_values('Subject ID').reset_index(drop=True)

    os.makedirs(os.path.dirname(DEMOGRAPHICS_CSV), exist_ok=True)
    raw_df.to_csv(DEMOGRAPHICS_CSV, index=False)
    print(f'Saved: {DEMOGRAPHICS_CSV}  (n={len(raw_df)} subjects, de-identified)')

    # --- Per-subject display rows -------------------------------------------------
    display_rows = []
    for _, row in raw_df.iterrows():
        display_rows.append({
            'Subject ID': row['Subject ID'],
            'Sex': row['Sex'],
            'Age (y)': f"{row['Age (y)']:.1f}",
            DOSE_COL: f"{row['Total dose (vg)'] / DOSE_DISPLAY_SCALE:.2f}",
            CONC_COL: f"{row['Vector Conc (vg/mL)'] / DOSE_DISPLAY_SCALE:.1f}",
            'Infusion Vol. (mL)': f"{row['Infusion Vol. (mL)']:.3f}",
            **{c: _fmt1(row[c]) for c in HVA_COLS},
            **{c: _fmt1(row[c]) for c in OMD_COLS},
            **{c: _fmt1(row[c]) for c in GMFM_COLS},
        })

    # --- Summary rows ---------------------------------------------------------
    n_male = int((raw_df['Sex'] == 'M').sum())
    n_female = int((raw_df['Sex'] == 'F').sum())
    dose_scaled = raw_df['Total dose (vg)'] / DOSE_DISPLAY_SCALE
    conc_scaled = raw_df['Vector Conc (vg/mL)'] / DOSE_DISPLAY_SCALE

    def summary_row(label, sex_cell, fn):
        return {
            'Subject ID': label, 'Sex': sex_cell,
            'Age (y)': fn(raw_df['Age (y)']),
            DOSE_COL: fn(dose_scaled), CONC_COL: fn(conc_scaled),
            'Infusion Vol. (mL)': fn(raw_df['Infusion Vol. (mL)']),
            **{c: fn(raw_df[c]) for c in HVA_COLS},
            **{c: fn(raw_df[c]) for c in OMD_COLS},
            **{c: fn(raw_df[c]) for c in GMFM_COLS},
        }

    summary_rows = [
        summary_row('N', str(len(raw_df)), _n_available),
        summary_row('Mean ± SD', f'{n_male} M / {n_female} F', _mean_sd),
        summary_row('Median [Min, Max]', '—', _median_range),
    ]

    display_df = pd.DataFrame(display_rows + summary_rows)
    return raw_df, display_df


# =============================================================================
# TABLE RENDERING
# =============================================================================

def _format_value(value, fmt=None, na_rep='—'):
    if pd.isna(value):
        return na_rep
    if isinstance(value, (bool, np.bool_)):
        return 'Yes' if value else 'No'
    if fmt is not None and isinstance(value, (int, float, np.integer, np.floating)):
        return fmt.format(value)
    if isinstance(value, (float, np.floating)):
        return f'{value:.3g}'
    return str(value)


def group_boundaries(series):
    """0-indexed row positions right after each run of equal consecutive
    values in `series` ends (excluding the final row, since there's nothing
    left to separate it from) -- e.g. ['SNc','SNc','SNc','VTA','VTA'] ->
    [2, 3]. Meant to be passed straight through as `rule_after_rows` to
    dataframe_to_table_figure, so a table pre-sorted into blocks (by
    nucleus, by month, ...) gets a rule between each block without having
    to hardcode row-count boundaries by hand."""
    values = series.reset_index(drop=True)
    return [i for i in range(len(values) - 1) if values[i] != values[i + 1]]


def _infer_alignment(series):
    """Text columns left-align, numeric/boolean columns right-align --
    the standard LaTeX/booktabs convention (numbers line up on their last
    digit; labels read naturally from the left)."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return 'right'
    return 'left'


def dataframe_to_table_figure(
    df, save_path, title=None, columns=None, column_labels=None,
    float_format=None, na_rep='—', align=None, rule_after_rows=None,
    style=STYLE, dpi=FIGURE_DPI,
):
    """
    Render `df` as a classic LaTeX/booktabs-style table figure and save it.

    Parameters
    ----------
    df : pandas.DataFrame
        Source data.
    save_path : str
        Where to save the rendered table (.png or .pdf).
    title : str or None
        Optional caption drawn above the table.
    columns : list of str or None
        Which columns to include, in order. Defaults to all of `df`'s columns.
    column_labels : dict or None
        {source_column_name: display_header}. Columns not listed keep their
        original name as the header.
    float_format : dict or None
        {source_column_name: format_string}, e.g. {'partial_r': '{:.2f}'}.
        Columns not listed fall back to a generic 3-significant-figure format.
    na_rep : str
        How missing values are displayed.
    align : dict or None
        {source_column_name: 'left'|'right'|'center'}, overriding the
        automatic text-left/numeric-right alignment for specific columns.
    rule_after_rows : list of int or None
        0-indexed body-row positions after which an extra thin rule is drawn
        -- e.g. to separate a per-subject listing from summary rows appended
        at the bottom, the classic booktabs way (rather than blank space or
        a differently-styled block).
    """
    columns = columns or list(df.columns)
    column_labels = column_labels or {}
    float_format = float_format or {}
    align = align or {}

    headers = [column_labels.get(c, c) for c in columns]
    col_align = [align.get(c, _infer_alignment(df[c])) for c in columns]
    cells = [
        [_format_value(row[c], float_format.get(c), na_rep) for c in columns]
        for _, row in df.iterrows()
    ]

    # Scoped to this function via rc_context rather than a persistent
    # plt.rcParams.update() -- the latter leaks into any other plotting code
    # run afterward in the same process/kernel (e.g. figure2.py run right
    # after this script in the same IDE session would inherit this serif
    # face instead of its own default sans-serif), silently changing fonts
    # in real repo figures this script has no business touching.
    with matplotlib.rc_context({'font.family': style['font_family'],
                                 'font.serif': style['font_serif']}):
        _render_table_figure(df, save_path, title, columns, column_labels,
                              float_format, na_rep, col_align, cells, headers,
                              rule_after_rows, style, dpi)


def _render_table_figure(df, save_path, title, columns, column_labels,
                          float_format, na_rep, col_align, cells, headers,
                          rule_after_rows, style, dpi):
    n_rows = len(cells)
    n_cols = len(columns)

    # --- Column widths: sized to fit the widest cell/header in each column,
    # in a rough "inches per character" sense -- good enough for a clean,
    # non-clipping layout without needing an offscreen text-measurement pass.
    char_width = 0.10
    col_widths = []
    for j, header in enumerate(headers):
        widest = max([len(header)] + [len(cells[i][j]) for i in range(n_rows)])
        col_widths.append(max(style['min_col_width'], widest * char_width + style['col_padding']))

    fig_width = sum(col_widths)
    title_height = 0.5 if title else 0.0
    fig_height = title_height + style['header_height'] + style['row_height'] * n_rows

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.set_xlim(0, fig_width)
    ax.set_ylim(0, fig_height)
    ax.axis('off')

    if title:
        ax.text(fig_width / 2, fig_height - title_height / 2, title,
                ha='center', va='center', fontsize=style['title_fontsize'],
                color=style['text_color'])

    def draw_row(y_center, values, fontsize, bold):
        x = 0.0
        for j, val in enumerate(values):
            a = col_align[j]
            if a == 'left':
                tx, ha = x + style['cell_inset'], 'left'
            elif a == 'right':
                tx, ha = x + col_widths[j] - style['cell_inset'], 'right'
            else:
                tx, ha = x + col_widths[j] / 2, 'center'
            ax.text(tx, y_center, val, ha=ha, va='center', fontsize=fontsize,
                    fontweight='bold' if bold else 'normal', color=style['text_color'])
            x += col_widths[j]

    top_y = fig_height - title_height

    # \toprule
    ax.plot([0, fig_width], [top_y, top_y], color=style['rule_color'],
            linewidth=style['rule_width_thick'], solid_capstyle='butt')

    draw_row(top_y - style['header_height'] / 2, headers,
             style['header_fontsize'], style['header_bold'])

    # \midrule
    header_bottom = top_y - style['header_height']
    ax.plot([0, fig_width], [header_bottom, header_bottom], color=style['rule_color'],
            linewidth=style['rule_width_thin'], solid_capstyle='butt')

    rule_after_rows = set(rule_after_rows or [])
    row_top = header_bottom
    for i, row_vals in enumerate(cells):
        row_bottom = row_top - style['row_height']
        draw_row(row_bottom + style['row_height'] / 2, row_vals, style['body_fontsize'], False)
        row_top = row_bottom
        if i in rule_after_rows:
            ax.plot([0, fig_width], [row_top, row_top], color=style['rule_color'],
                    linewidth=style['rule_width_thin'], solid_capstyle='butt')

    # \bottomrule
    ax.plot([0, fig_width], [row_top, row_top], color=style['rule_color'],
            linewidth=style['rule_width_thick'], solid_capstyle='butt')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {save_path}  ({n_rows} rows x {n_cols} cols)')


# =============================================================================
# MAIN
# =============================================================================

def main():
    progress("Generating supplementary tables (demographics, predictor sensitivity, "
             "threshold model comparison)...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Demographics and baseline characteristics (built from raw data,
    # not a pre-existing CSV) -- rendered with the same table-figure code.
    # This step requires the restricted raw clinical/dosing files (see
    # README, "Data availability") and is skipped gracefully -- rather than
    # aborting the whole script -- when they aren't present, so every other
    # table below (built from already-processed, de-identified CSVs) still
    # gets regenerated.
    progress("Building demographics and baseline characteristics table...")
    try:
        raw_demo, display_demo = build_demographics_table()
        dataframe_to_table_figure(
            display_demo,
            save_path=DEMOGRAPHICS_PNG,
            align=DEMOGRAPHICS_ALIGN,
            rule_after_rows=[len(raw_demo) - 1],   # separates per-subject rows from the summary rows
        )
    except FileNotFoundError as e:
        print(f'SKIPPED demographics table (raw data not available): {e}')

    # --- Tables generated directly from an existing processed CSV.
    for cfg in TABLE_CONFIGS:
        csv_path = cfg['csv_path']
        progress(f"Building table: {os.path.basename(cfg['output_path'])}...")
        if not os.path.exists(csv_path):
            print(f'SKIPPED (file not found): {csv_path}')
            continue
        df = pd.read_csv(csv_path)
        # sort_by: list of (column, {value: rank}) pairs, MOST-significant
        # key first -- applied via a stable sort in REVERSE order (standard
        # trick for a stable multi-pass sort: sort by the least-significant
        # key first, so each subsequent, more-significant pass preserves the
        # prior pass's ordering within equal groups). Values not listed in a
        # given order dict fall back to a rank past every listed value, so
        # they keep the CSV's original relative order among themselves.
        for col, order in reversed(cfg.get('sort_by') or []):
            rank_col = f'_rank_{col}'
            df[rank_col] = df[col].map(order).fillna(len(order))
            df = df.sort_values(rank_col, kind='mergesort').drop(columns=rank_col)
        df = df.reset_index(drop=True)
        # group_by is computed from the RAW column's values (before
        # value_replace relabels them) so the boundary positions don't
        # depend on relabeling order; value_replace then only changes what's
        # displayed.
        rule_after_rows = group_boundaries(df[cfg['group_by']]) if cfg.get('group_by') else None
        for col, mapping in (cfg.get('value_replace') or {}).items():
            df[col] = df[col].replace(mapping)
        dataframe_to_table_figure(
            df,
            save_path=cfg['output_path'],
            title=cfg.get('title'),
            columns=cfg.get('columns'),
            column_labels=cfg.get('column_labels'),
            float_format=cfg.get('float_format'),
            na_rep=cfg.get('na_rep', '—'),
            align=cfg.get('align'),
            rule_after_rows=rule_after_rows,
        )

    progress(f"Done. Supplementary tables saved to {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
