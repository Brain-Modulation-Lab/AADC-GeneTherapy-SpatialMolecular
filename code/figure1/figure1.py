"""
figure1.py

Computes cohort demographics, vector dosing characteristics, and
longitudinal CSF metabolite trajectories for the AADC gene therapy
cohort, and generates the corresponding Figure 1 panels. Baseline Z-
scoring is also computed and used by the separate Age-vs-HVA-change
correlation panel.

Demographic and dosing panels (Age, Total dose) describe all enrolled
subjects with a dosing record. The Age-vs-HVA-change correlation and
metabolite trajectory panels, and the vector distribution-volume (Vd)
values merged into the processed dataset, are restricted to the subset
of subjects for whom imaging-derived overlap data is also available.

For the metabolite trajectory panel, the merged per-subject/visit
dataset carries one row per atlas label (SNc, SNr, VTA; Pauli et al.
2017) for each subject/visit, all sharing an identical metabolite
value, since the metabolite reading does not depend on brain-region
label. These are deduplicated to one row per (Subject, Group, Visit)
before computing group-mean and 95% CI trajectory statistics, so that
the standard error reflects the true per-subject sample size rather
than being inflated by the repeated atlas-label rows.

INPUTS (see README.md in this repo for what can/can't be shared)
------------------------------------------------------------------
    data/raw/Vol_overlaps_MNI.csv
        Per-subject volume-of-overlap between each infusion and each
        atlas label, wide format with a 3-level column header
        (Atlas, Label, Hemisphere).
    data/raw/Vol_distribution_MNI.csv
        Per-subject infusion volume of distribution (Vd), in mm^3.
    data/raw/AADC_Vector_Dosing.xlsx
        Per-subject demographics and AAV vector dosing record.
    data/raw/AADC_NT.xlsx
        CSF neurotransmitter metabolite concentrations (HVA, 3-OMD) by
        subject and visit, wide format (one column per subject).

OUTPUTS
-------
    figures/figure1/*.png              one file per Figure 1 panel
    data/processed/figure1_dataset.csv long-format, per-subject/visit/
                                        atlas-label dataset with every
                                        variable derived in this script
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')  # headless-safe batch run; comment out to use an interactive backend

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(REPO_ROOT, 'data', 'processed')
FIGURE_DIR = os.path.join(REPO_ROOT, 'figures', 'figure1')

VOL_OVERLAP_CSV = os.path.join(RAW_DIR, 'Vol_overlaps_MNI.csv')
VD_CSV = os.path.join(RAW_DIR, 'Vol_distribution_MNI.csv')
DOSING_XLSX = os.path.join(RAW_DIR, 'AADC_Vector_Dosing.xlsx')
NT_XLSX = os.path.join(RAW_DIR, 'AADC_NT.xlsx')

PROCESSED_CSV = os.path.join(PROCESSED_DIR, 'figure1_dataset.csv')

ATLAS_OF_INTEREST = 'Pauli2017'   # midbrain atlas used for the SNc/VTA overlap analyses

# Raw dose/concentration values are in vg and vg/mL, spanning ~1e12-1e13.
# Rescale to an order-1 decimal for readable modeling/plotting downstream.
DOSE_SCALE = 1e13

VISIT_ORDER_FULL = ['Baseline_avg', 'Month 3 ', 'Month 6', 'Month 12', 'Month 24', 'Month 48', 'Month 60+']
# Month 48 / Month 60+ are dropped for the analysis cohort: too few subjects
# have reached these visits yet to contribute a stable trajectory estimate.
VISIT_ORDER_ANALYSIS = ['Baseline_avg', 'Month 3 ', 'Month 6', 'Month 12', 'Month 24']
VISIT_LABELS_ANALYSIS = ['BL', '3', '6', '12', '24']

PUB_SCALE = 4.3          # font/line scale factor used for every Figure 1 panel
PRIMARY_COLOR = 'darkred'
FIGURE_DPI = 600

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
# PLOTTING HELPERS
# =============================================================================

def _set_pub_rcparams(scale=1.5):
    plt.rcParams.update({
        "font.size": int(np.round(13 * scale)),
        "axes.titlesize": int(np.round(15 * scale)),
        "axes.labelsize": int(np.round(14 * scale)),
        "xtick.labelsize": int(np.round(12 * scale)),
        "ytick.labelsize": int(np.round(12 * scale)),
        "legend.fontsize": int(np.round(12 * scale)),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _style_pub_axis(ax, scale=1.5):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5 * scale)
    ax.spines["bottom"].set_linewidth(1.5 * scale)
    ax.tick_params(axis="both", width=1.5 * scale, length=5 * scale)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.grid(axis="x", visible=False)


def plot_kde_distribution_pub(
    df, value_col, bins=18, x_label=None, y_label="Patient Count", title="",
    figsize=(7, 6), scale=1.5, hist_color=PRIMARY_COLOR, kde_color="black",
    edge_color="black", alpha=0.55, linewidth_kde=2.6, save_path=None,
    dpi=FIGURE_DPI,
):
    """Histogram + KDE overlay for a continuous variable (Age, Dose, ...),
    used for every continuous demographic panel in Figure 1."""
    _set_pub_rcparams(scale)
    values = df[value_col].dropna().astype(float).values

    fig, ax = plt.subplots(figsize=figsize)
    counts, bin_edges, _ = ax.hist(values, bins=bins, color=hist_color,
                                    edgecolor=edge_color, linewidth=1.0 * scale, alpha=alpha)
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(values)
        x_grid = np.linspace(values.min(), values.max(), 300)
        bin_width = bin_edges[1] - bin_edges[0]
        y_kde = kde(x_grid) * len(values) * bin_width
        ax.plot(x_grid, y_kde, color=kde_color, linewidth=linewidth_kde * scale)
    except Exception:
        pass  # KDE overlay is cosmetic; the histogram itself still renders fine without it

    ax.set_xlabel(x_label if x_label is not None else value_col)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    _style_pub_axis(ax, scale)

    ymax = max(counts) if len(counts) else 1
    ax.set_ylim(0, ymax * 1.18)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_pub(
    x, y, figsize=(14, 20), scale=1.5, scatter_color=PRIMARY_COLOR, line_color="black",
    marker_size=8, alpha=0.75, x_label=None, y_label=None, textbox_position="bottom_right",
    save_path=None, dpi=FIGURE_DPI,
):
    """Correlation scatter with a Spearman rho/p textbox (regplot + 95% CI
    band + bold rho/p textbox in a plot corner), styled with the same
    `_set_pub_rcparams`/`_style_pub_axis`/PRIMARY_COLOR conventions as
    every other Figure 1 panel."""
    _set_pub_rcparams(scale)
    mask = ~(pd.isna(x) | pd.isna(y))
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    r, p = stats.spearmanr(x, y)

    fig, ax = plt.subplots(figsize=figsize)
    sns.regplot(x=x, y=y, ci=95, seed=42, ax=ax,
               scatter_kws={"s": marker_size ** 2 * scale, "alpha": alpha, "color": scatter_color},
               line_kws={"linewidth": 2.5 * scale, "color": line_color})
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    text_x, ha = (0.03, "left") if textbox_position == "bottom_left" else (0.97, "right")
    ax.text(text_x, 0.05, f"ρ = {r:.2f}\np = {p:.3f}", transform=ax.transAxes,
           va="bottom", ha=ha, fontsize=int(np.round(13 * scale)), fontweight="bold")
    _style_pub_axis(ax, scale)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return {"spearman_r": r, "spearman_p": p, "n": len(x)}


def plot_group_trajectories_pub(
    df, value_col='Value', group_col='Group', subject_col='Subject',
    visit_num_col='Visit_num', visit_labels=None, xlabel="Visit", ylabel="Outcome",
    figsize=(14, 10), scale=1.5, individual_color=PRIMARY_COLOR, mean_color='black',
    ci_color='0.85', linewidth_individual=1.2, linewidth_mean=2.6, marker_size_mean=6,
    alpha_individual=0.6, alpha_ci=0.8, save_path=None, dpi=FIGURE_DPI,
):
    """
    Individual subject trajectories + group mean and 95% CI, one figure per
    unique value of `group_col`.

    IMPORTANT: `df` must already have exactly one row per
    (subject_col, group_col, visit_num_col) -- see the deduplication step in
    main() before this is called. If duplicate rows for the same
    subject/visit slip through, the group N (and therefore the SEM/CI band)
    will be inflated by however many duplicates exist per subject/visit.
    """
    df_sorted = df.sort_values([group_col, subject_col, visit_num_col]).copy()
    unique_groups = df_sorted[group_col].dropna().unique()

    _set_pub_rcparams(scale)

    for group in unique_groups:
        group_df = df_sorted[df_sorted[group_col] == group].copy()
        fig, ax = plt.subplots(figsize=figsize)

        # Individual trajectories
        for _, patient_df in group_df.groupby(subject_col):
            patient_df = patient_df.dropna(subset=[value_col])
            if len(patient_df) < 2:
                continue
            ax.plot(patient_df[visit_num_col], patient_df[value_col],
                    color=individual_color, linewidth=linewidth_individual * scale,
                    alpha=alpha_individual, zorder=1)
            ax.scatter(patient_df[visit_num_col], patient_df[value_col],
                       color=individual_color, s=marker_size_mean ** 2 * scale,
                       alpha=alpha_individual, zorder=1)

        # Group mean + 95% CI
        summary = (group_df.groupby(visit_num_col)[value_col]
                   .agg(['mean', 'std', 'count']).reset_index())
        summary['sem'] = summary['std'] / np.sqrt(summary['count'])
        summary['ci95'] = 1.96 * summary['sem']

        x = summary[visit_num_col].values
        y = summary['mean'].values
        yerr = summary['ci95'].values

        ax.fill_between(x, y - yerr, y + yerr, color=ci_color, alpha=alpha_ci,
                        label="95% CI", zorder=2)
        ax.plot(x, y, color=mean_color, linewidth=linewidth_mean * scale,
               label="Group mean", zorder=3)
        ax.scatter(x, y, color=mean_color, s=marker_size_mean ** 2 * scale, zorder=4)

        if visit_labels is not None:
            ax.set_xticks(x)
            ax.set_xticklabels(visit_labels)
        else:
            ax.set_xticks(x)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _style_pub_axis(ax, scale)

        y_all = group_df[value_col].dropna()
        yrange = y_all.max() - y_all.min()
        ax.set_ylim(y_all.min() - 0.08 * yrange, y_all.max() + 0.12 * yrange)

        ax.set_title(group)
        ax.legend(frameon=False)
        fig.tight_layout()

        if save_path is not None:
            stem, ext = save_path.rsplit('.', 1)
            out = f"{stem}_{group}.{ext}" if len(unique_groups) > 1 else save_path
            fig.savefig(out, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


# =============================================================================
# DATA CLEANING HELPERS
# =============================================================================

def clean_value(x):
    """
    Clean a single CSF metabolite reading.

    Values reported as below the assay's lower limit of quantification
    (recorded as e.g. "<5") are set to 0. This is a simplification relative
    to alternatives such as LLOQ/2 imputation, and affects every downstream
    Z-score and correlation that uses these metabolite values.
    """
    if isinstance(x, (int, float)):
        return x
    elif isinstance(x, str):
        x = x.strip()
        return 0 if x.startswith('<') else np.nan
    elif pd.isna(x):
        return np.nan
    else:
        return np.nan


def _require_files(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s):\n  " + "\n  ".join(missing) +
            "\n\nSee README.md for what each file is and where it comes from."
        )


# =============================================================================
# MAIN
# =============================================================================

def main():
    progress("Generating Figure 1 (cohort demographics and CSF metabolite trajectories)...")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    sns.set_context("talk")

    _require_files([VOL_OVERLAP_CSV, VD_CSV, DOSING_XLSX, NT_XLSX])

    # -------------------------------------------------------------------
    # 1. LOAD + RESHAPE
    # -------------------------------------------------------------------
    progress("Loading and reshaping input data...")
    vols = pd.read_csv(VOL_OVERLAP_CSV, header=[0, 1, 2], index_col=0)
    vols = vols.stack(level=[0, 1, 2], future_stack=True).reset_index()
    vols.columns = ['Subject', 'Atlas', 'Label', 'Hemisphere', 'Vol_overlap_perc']

    vds = pd.read_csv(VD_CSV)
    vols = vols.merge(vds, left_on='Subject', right_on='Filename')

    dosing = pd.read_excel(DOSING_XLSX)
    dosing['Subject ID'] = dosing['Subject ID'].str.replace('-', '', regex=False)

    nt_conc = pd.read_excel(NT_XLSX)
    # Strips the site-code hyphen (e.g. "SITE-001" -> "SITE001") to match
    # the hyphen-free Subject ID convention used everywhere else; a no-op
    # on already-anonymized IDs, which carry no hyphen.
    nt_conc.columns = list(nt_conc.columns[:2]) + [
        c.replace('-', '') for c in nt_conc.columns[2:]
    ]
    nt_conc = nt_conc.melt(id_vars=['Group', 'FU'], var_name='Patient', value_name='Value')

    # -------------------------------------------------------------------
    # 2. MERGE + DIAGNOSTICS
    # -------------------------------------------------------------------
    progress("Merging datasets and computing cohort diagnostics...")
    n_dosing = dosing['Subject ID'].nunique()
    n_imaging = vols['Subject'].nunique()
    dosing_only = set(dosing['Subject ID']) - set(vols['Subject'])
    print(f"Enrolled subjects (dosing record): {n_dosing}")
    print(f"Subjects with usable imaging overlap data: {n_imaging}")
    if dosing_only:
        print(f"  -> enrolled but no imaging overlap data yet: {sorted(dosing_only)}")
    print("Demographic panels below (Age/Dose) describe "
          f"all {n_dosing} enrolled subjects. The Age-vs-HVA-change correlation and "
          f"metabolite trajectory panels describe only the n={n_imaging} imaging-analysis subset.")

    df = vols.merge(dosing, left_on='Subject', right_on='Subject ID')
    df = df.merge(nt_conc, left_on='Subject', right_on='Patient')

    df_bilat = df[df['Hemisphere'] == 'bilateral'].copy()
    df_bilat['Value'] = [clean_value(v) for v in df_bilat['Value']]
    df_bilat = df_bilat[df_bilat['Atlas'] == ATLAS_OF_INTEREST].copy()

    # -------------------------------------------------------------------
    # 3. DEMOGRAPHIC / DOSING PANELS
    # -------------------------------------------------------------------
    progress("Building demographic and dosing panels...")
    # Panel d combines these two distributions with an Age-vs-HVA-change
    # correlation panel (built below, after df_trajectory exists). Age/
    # Total-dose are narrowed (figsize WIDTH only, height unchanged) to
    # leave room for that panel alongside them in panel d's layout.
    plot_kde_distribution_pub(
        df=dosing, value_col="Age (y)", bins=18, x_label="Age (years)",
        y_label="Patient Count", figsize=(14, 13.5), scale=PUB_SCALE,
        save_path=os.path.join(FIGURE_DIR, 'panel_age.png'),
    )
    plot_kde_distribution_pub(
        df=dosing, value_col="Total dose (vg)", bins=18, x_label="Total dose (vg)",
        y_label="Patient Count", figsize=(14, 13.5), scale=PUB_SCALE,
        save_path=os.path.join(FIGURE_DIR, 'panel_total_dose.png'),
    )

    # -------------------------------------------------------------------
    # 4. VISIT MAPPING
    # -------------------------------------------------------------------
    visit_map = {v: i for i, v in enumerate(VISIT_ORDER_FULL)}
    df_bilat['Visit'] = df_bilat['FU'].astype(str)
    df_bilat = df_bilat[~df_bilat['Visit'].isin(['Screening', 'Surgery'])]
    df_bilat = df_bilat[df_bilat['Visit'].isin(VISIT_ORDER_FULL)]
    df_bilat['Visit_num'] = df_bilat['Visit'].map(visit_map)

    # -------------------------------------------------------------------
    # 5. BASELINE Z-SCORING + DERIVED VARIABLES
    # -------------------------------------------------------------------
    baseline_stats = (
        df_bilat[df_bilat['Visit'] == 'Baseline_avg']
        .groupby(['Group', 'Label'])['Value']
        .agg(['mean', 'std'])
        .rename(columns={'mean': 'mu', 'std': 'sigma'})
        .reset_index()
    )
    df_bilat = df_bilat.merge(baseline_stats, on=['Group', 'Label'], how='left')
    df_bilat['Z_Value'] = (df_bilat['Value'] - df_bilat['mu']) / df_bilat['sigma']

    z_baseline = (
        df_bilat[df_bilat['Visit'] == 'Baseline_avg'][['Patient', 'Group', 'Label', 'Z_Value']]
        .rename(columns={'Z_Value': 'Z_Baseline'})
    )
    df_bilat = df_bilat.merge(z_baseline, on=['Patient', 'Group', 'Label'], how='left')
    df_bilat['Z_Change'] = df_bilat['Z_Value'] - df_bilat['Z_Baseline']

    df_bilat['Total_dose_decimal'] = df_bilat['Total dose (vg)'] / DOSE_SCALE
    df_bilat['Conc_decimal'] = df_bilat['Vector Conc (vg/mL)'] / DOSE_SCALE
    df_bilat['EffectiveDosexStructure'] = (
        df_bilat['Vol_overlap_perc'] / df_bilat['Volume (mm3)'] * df_bilat['Total_dose_decimal']
    )

    df_bilat = df_bilat[~df_bilat['Visit'].isin(['Month 48', 'Month 60+'])]
    df_bilat.drop_duplicates(inplace=True)
    df_bilat['Sex_bin'] = df_bilat['Sex'].map({'M': 1, 'F': 0})

    # -------------------------------------------------------------------
    # 6. METABOLITE TRAJECTORY PANELS
    # -------------------------------------------------------------------
    progress("Building CSF metabolite trajectory panels...")
    # Deduplicate across atlas labels before computing group summary
    # statistics: every row for a given (Subject, Group, Visit) carries an
    # identical metabolite Value (one row per Pauli2017 label), and keeping
    # all four would inflate the N used for the SEM.
    df_trajectory = df_bilat.drop_duplicates(subset=['Subject', 'Group', 'Visit_num'])

    plot_group_trajectories_pub(
        df_trajectory,
        value_col="Value",
        group_col="Group",
        subject_col="Subject",
        visit_num_col="Visit_num",
        visit_labels=VISIT_LABELS_ANALYSIS,
        linewidth_individual=2,
        marker_size_mean=8,
        figsize=(28, 20),
        scale=PUB_SCALE,
        xlabel="Month",
        ylabel="CSF Metabolite Concentration [nmol/L]",
        save_path=os.path.join(FIGURE_DIR, 'panel_metabolite_trajectory.png'),
    )

    # Panel d's correlation panel: each subject's Age against their own
    # mean HVA Z_Change across follow-up visits (Month 6/12/24).
    # Figsize height is tuned (width unchanged) so this panel's native
    # exported pixel height matches the stacked panel_age/panel_total_dose
    # column's combined height in figure1_panel_d_composite.py; width is
    # then widened to use the remaining space in that panel's slot -- see
    # that script's module docstring.
    progress("Building Age-vs-HVA-change correlation panel...")
    hva_followup = df_trajectory[(df_trajectory['Group'] == 'HVA') &
                                 (df_trajectory['Visit'] != 'Baseline_avg')]
    age_vs_hva = (hva_followup.groupby('Subject')
                  .agg(Age=('Age (y)', 'first'), Z_Change=('Z_Change', 'mean'))
                  .reset_index())

    plot_correlation_pub(
        age_vs_hva['Age'], age_vs_hva['Z_Change'],
        figsize=(18, 25.6), scale=PUB_SCALE, marker_size=8,
        x_label="Age (years)", y_label="ΔCSF HVA (Z)",
        save_path=os.path.join(FIGURE_DIR, 'panel_age_vs_hva_change.png'),
    )
    print(f"Saved Age-vs-HVA-change correlation panel (n={len(age_vs_hva)}).")

    # -------------------------------------------------------------------
    # 7. SAVE PROCESSED DATASET
    # -------------------------------------------------------------------
    progress("Saving processed dataset...")
    # Restricted to the SNc/VTA labels used by every downstream analysis;
    # the SNr rows (Pauli et al. 2017) are not carried into this processed
    # dataset (figure2.py reloads the raw SNr rows separately for its
    # other-nuclei sensitivity check).
    df_bilat = df_bilat[df_bilat['Label'].isin(['SNc', 'VTA'])].copy()
    # Filename/Subject ID/Patient are exact duplicates of Subject (the same
    # subject identifier, merged in separately from the Vd, dosing, and NT
    # concentration tables); keep a single identifier column, named to match
    # the repo-wide 'Subject_ID' convention used by every other output.
    df_out = df_bilat.drop(columns=['Filename', 'Subject ID', 'Patient']).rename(columns={'Subject': 'Subject_ID'})
    df_out.to_csv(PROCESSED_CSV, index=False)
    print(f"\nProcessed dataset saved to: {PROCESSED_CSV}")
    print(f"  {df_out.shape[0]:,} rows x {df_out.shape[1]} columns")
    print(f"  {df_bilat['Subject'].nunique()} subjects, "
          f"{df_bilat['Label'].nunique()} atlas labels ({sorted(df_bilat['Label'].unique())}), "
          f"visits: {sorted(df_bilat['Visit'].unique(), key=VISIT_ORDER_FULL.index)}")
    print(f"Figures saved to: {FIGURE_DIR}")

    progress(f"Done. Figures saved to {FIGURE_DIR}, processed data saved to {PROCESSED_CSV}.")


if __name__ == '__main__':
    main()
