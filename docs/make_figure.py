"""
Draw the README chart: ROUGE on the SAMSum test set, Pegasus before and after LoRA.

    python docs/make_figure.py

The numbers are the README's results table: the full 819-dialogue test set and the same
generation settings (params.yaml) for both models. The fine-tuned row is what
`python main.py --stages evaluate` writes to artifacts/model_evaluation/metrics.csv.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCORES = {  # metric: (Pegasus, not fine-tuned; LoRA, 3 epochs)
    "ROUGE-1": (0.319, 0.513),
    "ROUGE-2": (0.098, 0.265),
    "ROUGE-L": (0.245, 0.422),
}
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", muted="#59636e", grid="#d1d9e0", base="#afb8c1", lora="#257de0"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", muted="#9198a1", grid="#3d444d", base="#656c76", lora="#338ced"),
}
OUT = Path(__file__).resolve().parent / "img"


def draw(theme):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    width, gap = 0.3, 0.03
    for i, (metric, (base, lora)) in enumerate(SCORES.items()):
        for offset, value, color in ((-(width + gap) / 2, base, t["base"]), ((width + gap) / 2, lora, t["lora"])):
            ax.bar(i + offset, value, width, color=color, zorder=2)
            ax.text(i + offset, value + 0.012, f"{value:.3f}", ha="center", va="bottom", color=t["ink"], fontsize=10)
        ax.text(i + (width + gap) / 2, lora + 0.055, f"+{lora - base:.3f}", ha="center", va="bottom",
                color=t["muted"], fontsize=9.5)
    ax.set_xticks(range(len(SCORES)), list(SCORES), color=t["ink"])
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("F1, SAMSum test set", color=t["muted"])
    ax.tick_params(colors=t["muted"], length=0)
    ax.grid(axis="y", color=t["grid"], lw=0.6, alpha=0.6, zorder=0)
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=t["base"], label="Pegasus, not fine-tuned"),
               plt.Rectangle((0, 0), 1, 1, color=t["lora"], label="LoRA fine-tuned, 2.6 h on a 4 GB GTX 1650")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False,
              labelcolor=t["ink"], handlelength=1, handleheight=1, columnspacing=1.6)
    fig.suptitle("Training 1.4% of the weights lifts ROUGE-1 from 0.319 to 0.513", x=0.01, ha="left",
                 y=0.985, color=t["ink"], fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"rouge_{theme}.png"
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for theme in THEMES:
        print(draw(theme))
