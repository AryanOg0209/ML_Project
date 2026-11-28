"""Shared plotting style so every figure in the report looks consistent."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from src.config import FIG_DIR  # noqa: E402

PALETTE = ["#2a6fdb", "#e8833a", "#3aa57a", "#c4455a", "#8a63c9", "#b08a2e",
           "#2fa3b5", "#d4689f", "#6b7a8f", "#7fa83a"]
sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=0.95)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name: str):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(FIG_DIR.parents[1])}")
    return path
