"""
figure1_panel_d_composite.py

Assembles Figure 1 panel d (Age distribution, Total-dose distribution,
Age-vs-HVA-change correlation) from the 3 individual PNGs figure1.py
produces, into one aggregated image -- pure image composition (PIL), no
plot is re-rendered here.

All 3 source images are placed at their NATIVE resolution (no resizing).
Their text is already pixel-identical per inch across all three (all come
from figure1.py's _set_pub_rcparams with the same PUB_SCALE, at the same
FIGURE_DPI) -- resizing any of them independently to fit a layout would
make that text render at a different apparent size than the others, which
is the inconsistency this script avoids by construction.
panel_age_vs_hva_change.png's figsize (height, then width) is tuned
directly in figure1.py so its native exported pixel height already
matches the stacked panel_age.png/panel_total_dose.png column's combined
height almost exactly -- so no vertical centering/padding is needed here;
both columns are simply top-aligned.

Layout: left column = panel_age.png (top) + panel_total_dose.png (bottom),
stacked with a small gap; right column = panel_age_vs_hva_change.png,
top-aligned with the stacked pair.

Output:
    figures/figure1/panel_d_composite.png
"""
import os

from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
FIGURE_DIR = os.path.join(REPO_ROOT, 'figures', 'figure1')

AGE_PNG = os.path.join(FIGURE_DIR, 'panel_age.png')
DOSE_PNG = os.path.join(FIGURE_DIR, 'panel_total_dose.png')
CORR_PNG = os.path.join(FIGURE_DIR, 'panel_age_vs_hva_change.png')
OUT_PATH = os.path.join(FIGURE_DIR, 'panel_d_composite.png')

GAP = 40  # px, both between the stacked left panels and between the two columns
BG_COLOR = (255, 255, 255)


def _require_files(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s):\n  " + "\n  ".join(missing) +
            "\n\nRun figure1.py first."
        )


def main():
    _require_files([AGE_PNG, DOSE_PNG, CORR_PNG])

    age_im = Image.open(AGE_PNG).convert('RGB')
    dose_im = Image.open(DOSE_PNG).convert('RGB')
    corr_im = Image.open(CORR_PNG).convert('RGB')

    left_w = max(age_im.width, dose_im.width)
    left_h = age_im.height + GAP + dose_im.height

    total_h = max(left_h, corr_im.height)
    total_w = left_w + GAP + corr_im.width

    canvas = Image.new('RGB', (total_w, total_h), BG_COLOR)

    canvas.paste(age_im, (0, 0))
    canvas.paste(dose_im, (0, age_im.height + GAP))

    right_x0 = left_w + GAP
    canvas.paste(corr_im, (right_x0, 0))

    canvas.save(OUT_PATH, dpi=(600, 600))
    print(f"Saved: {OUT_PATH}  ({total_w}x{total_h}px)")


if __name__ == '__main__':
    main()
