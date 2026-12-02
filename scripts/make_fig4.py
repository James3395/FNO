"""Regenerate Figure 4 from the authoritative Table 5 seed-0 run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_DPI = 300


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default=str(_ROOT / "results/variant/seed0_full/history.json"))
    parser.add_argument("--run-name", default="seed0_full")
    parser.add_argument("--fig-dir", default=str(_ROOT / "paper/figure"))
    args = parser.parse_args()

    history_path = Path(args.history)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    train = np.asarray(history["train_loss"], dtype=float)
    val = np.asarray(history["val_rel_l2"], dtype=float)
    epochs = np.arange(1, len(train) + 1)
    best0 = int(val.argmin())
    best_epoch = best0 + 1
    best_val = float(val[best0])
    plateau = float(val[best0 + 1 :].mean())

    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "serif",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
        }
    )

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(epochs, train, color="#0072B2", lw=2.0, label="composite training loss")
    ax.axvline(best_epoch, color="#666666", ls=":", lw=1.2, label="retained checkpoint")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Composite training loss")
    ax.set_title("a  Training loss")
    ax.legend(frameon=False, fontsize=9)
    fig_dir = Path(args.fig_dir)
    panel1 = fig_dir / "figure4-1.png"
    _save(fig, panel1)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(epochs, val, color="#D55E00", lw=2.0, label="validation relative $L_2$")
    ax.axhline(plateau, color="#666666", ls="--", lw=1.1, label=f"mean of epochs 6–50 = {plateau:.3f}")
    ax.axvline(best_epoch, color="#666666", ls=":", lw=1.2)
    ax.plot([best_epoch], [best_val], "o", ms=6, mfc="white", mec="#CC79A7", mew=1.8)
    ax.annotate(
        f"minimum {best_val:.3f}\n(epoch {best_epoch})",
        xy=(best_epoch, best_val),
        xytext=(best_epoch + 8, best_val + 0.012),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#666666"},
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation relative $L_2$ error")
    ax.set_ylim(0.19, 0.24)
    ax.set_title("b  Airfoil-disjoint validation error")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    panel2 = fig_dir / "figure4-2.png"
    _save(fig, panel2)

    provenance = {
        "source_history": str(history_path.relative_to(_ROOT)),
        "run_name": args.run_name,
        "n_epochs": len(train),
        "epoch_indexing": "1-based in the figure; 0-based in checkpoint metadata",
        "best_epoch": best_epoch,
        "best_val_rel_l2": best_val,
        "plateau_mean_epochs_6_50": plateau,
        "train_loss_first": float(train[0]),
        "train_loss_last": float(train[-1]),
        "outputs": {str(p.relative_to(_ROOT)): _sha256(p) for p in (panel1, panel2)},
    }
    (history_path.parent / "fig4_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
