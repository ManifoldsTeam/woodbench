"""Fig. 1, 14-species version: 2 rows x 7 tiles, each species name on one line.

Supervisor request (09-11-2026). Uses the images already chosen for the 17-species
figure (selected.json from figure1_species_grid.py) and drops the 3 species of
SPECIES_SETS["clean14"]. Nothing is re-selected.

The label font is the largest size up to 7 pt at which the longest name fits on
one line within one column.

Usage (from woodbench/):
  python "notebooks/phase 2/supervisor-feedback/task_12_figure1_species_grid/figure1_clean14.py"
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task_01_fivefold_cv_training"))
from origin_cv import ROOT, SPECIES_SETS  # noqa: E402

OUT = ROOT / "artifacts/phase_2/supervisor-feedback/task_12_figure1_species_grid"
TILE_ASPECT = 5 / 4  # same crop as the 17-species figure
COLUMNS = 7
WIDTH_IN = 7.0  # 178 mm, full journal page width
GAP = 0.06
MAX_FONT = 7.0


def tile(path, width):
    return ImageOps.fit(Image.open(path).convert("RGB"), (width, round(width / TILE_ASPECT)), Image.LANCZOS)


def label_font_size(names, column_in):
    """Largest size <= MAX_FONT at which every name fits on one line in column_in."""
    fig = plt.figure(figsize=(WIDTH_IN, 1))
    renderer = fig.canvas.get_renderer()
    widest = max(fig.text(0, 0, n, fontsize=MAX_FONT, style="italic").get_window_extent(renderer).width
                 for n in names) / fig.dpi
    plt.close(fig)
    return min(MAX_FONT, MAX_FONT * 0.95 * column_in / widest)


def main():
    plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42})
    selected = json.loads((OUT / "selected.json").read_text())
    names = sorted(n for n in selected if n not in SPECIES_SETS["clean14"])
    if len(names) != 14:
        raise RuntimeError(f"Expected 14 species, found {len(names)}")
    rows = -(-len(names) // COLUMNS)
    tile_w = (WIDTH_IN - GAP * (COLUMNS + 1)) / COLUMNS
    tile_h = tile_w / TILE_ASPECT
    font = label_font_size(names, tile_w + GAP)
    label_h = 2.2 * font / 72
    height_in = rows * (tile_h + label_h) + 2 * GAP

    fig = plt.figure(figsize=(WIDTH_IN, height_in))
    for index, name in enumerate(names):
        row, col = divmod(index, COLUMNS)
        left = GAP + col * (tile_w + GAP)
        bottom = height_in - GAP - (row + 1) * (tile_h + label_h)
        ax = fig.add_axes([left / WIDTH_IN, (bottom + label_h) / height_in, tile_w / WIDTH_IN, tile_h / height_in])
        ax.imshow(tile(ROOT / selected[name]["path"], 900))
        ax.set_axis_off()
        fig.text((left + tile_w / 2) / WIDTH_IN, (bottom + label_h - 1.2 * font / 72) / height_in,
                 name, ha="center", va="baseline", style="italic", fontsize=font)
    for suffix, kwargs in ((".pdf", {"dpi": 600}), (".png", {"dpi": 300})):
        fig.savefig(OUT / f"fig1_species_grid_14species{suffix}", **kwargs)
    plt.close(fig)
    print(f"{len(names)} species, {rows} rows x {COLUMNS}, label font {font:.2f} pt, "
          f"figure {WIDTH_IN * 25.4:.0f} x {height_in * 25.4:.0f} mm")


if __name__ == "__main__":
    main()
