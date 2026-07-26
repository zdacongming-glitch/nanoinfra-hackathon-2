#!/usr/bin/env python3
"""Parse a Hackathon 2 training log and generate reproducible baseline plots."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


TRAIN_RE = re.compile(
    r"Step\s+(?P<step>\d+)/\d+.*?"
    r"loss:\s*(?P<loss>[-+0-9.eE]+).*?"
    r"grad_norm:\s*(?P<grad_norm>[-+0-9.eE]+).*?"
    r"lrm:\s*(?P<lrm>[-+0-9.eE]+).*?"
    r"dt:\s*(?P<dt_ms>[-+0-9.eE]+)ms.*?"
    r"tok/s:\s*(?P<tok_s>[\d,]+).*?"
    r"mfu:\s*(?P<mfu>[-+0-9.eE]+)%"
)
VAL_RE = re.compile(
    r"Step\s+(?P<step>\d+)\s+\|\s+"
    r"val/text_ce:\s*(?P<val_ce>[-+0-9.eE]+)\s+\|\s+"
    r"val/bpb:\s*(?P<val_bpb>[-+0-9.eE]+)"
)


def parse_log(path: Path) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    train_rows: list[dict[str, float]] = []
    val_rows: list[dict[str, float]] = []

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        train_match = TRAIN_RE.search(line)
        if train_match:
            values = train_match.groupdict()
            train_rows.append(
                {
                    "step": int(values["step"]),
                    "loss": float(values["loss"]),
                    "grad_norm": float(values["grad_norm"]),
                    "lrm": float(values["lrm"]),
                    "dt_ms": float(values["dt_ms"]),
                    "tok_s": float(values["tok_s"].replace(",", "")),
                    "mfu": float(values["mfu"]),
                }
            )

        val_match = VAL_RE.search(line)
        if val_match:
            values = val_match.groupdict()
            val_rows.append(
                {
                    "step": int(values["step"]),
                    "val_ce": float(values["val_ce"]),
                    "val_bpb": float(values["val_bpb"]),
                }
            )

    if not train_rows:
        raise ValueError(f"No training metrics found in {path}")
    if not val_rows:
        raise ValueError(f"No validation metrics found in {path}")
    return train_rows, val_rows


def write_csv(
    output_path: Path,
    train_rows: list[dict[str, float]],
    val_rows: list[dict[str, float]],
) -> None:
    val_by_step = {int(row["step"]): row for row in val_rows}
    fields = [
        "step",
        "loss",
        "grad_norm",
        "lrm",
        "dt_ms",
        "tok_s",
        "mfu",
        "val_ce",
        "val_bpb",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in train_rows:
            merged = dict(row)
            merged.update(val_by_step.get(int(row["step"]), {}))
            writer.writerow(merged)


def plot(
    output_dir: Path,
    train_rows: list[dict[str, float]],
    val_rows: list[dict[str, float]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "-",
            "lines.linewidth": 1.7,
        }
    )

    steps = [row["step"] for row in train_rows]
    color = "#0072B2"
    accent = "#D55E00"

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(steps, [row["loss"] for row in train_rows], color=color, label="Train loss")
    ax.scatter(
        [row["step"] for row in val_rows],
        [row["val_ce"] for row in val_rows],
        color=accent,
        marker="D",
        s=30,
        label="Validation CE",
        zorder=3,
    )
    ax.set(title="Optimization", xlabel="Training step", ylabel="Cross-entropy")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(steps, [row["tok_s"] / 1000 for row in train_rows], color=color)
    ax.set(title="Throughput", xlabel="Training step", ylabel="Tokens/s (thousands)")

    ax = axes[1, 0]
    ax.plot(steps, [row["mfu"] for row in train_rows], color="#009E73")
    ax.set(title="Model FLOPs Utilization", xlabel="Training step", ylabel="MFU (%)")

    ax = axes[1, 1]
    ax.plot(steps, [row["grad_norm"] for row in train_rows], color=color, label="Grad norm")
    ax2 = ax.twinx()
    ax2.plot(
        steps,
        [row["lrm"] for row in train_rows],
        color=accent,
        linestyle="--",
        label="LR multiplier",
    )
    ax.set(title="Training Dynamics", xlabel="Training step", ylabel="Gradient norm")
    ax2.set_ylabel("LR multiplier")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="best")

    final_val = val_rows[-1]
    fig.suptitle(
        f"Hackathon 2 MHA Baseline — final CE {final_val['val_ce']:.4f}, "
        f"BPB {final_val['val_bpb']:.4f}",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(output_dir / "baseline_training_curves.png")
    fig.savefig(output_dir / "baseline_training_curves.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True, help="Path to train.log")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows = parse_log(args.log)
    write_csv(args.output_dir / "baseline_metrics.csv", train_rows, val_rows)
    plot(args.output_dir, train_rows, val_rows)

    final_val = val_rows[-1]
    print(f"Parsed {len(train_rows)} training points and {len(val_rows)} validation points.")
    print(f"Final val CE={final_val['val_ce']:.4f}, BPB={final_val['val_bpb']:.4f}")
    print(f"Saved figures and CSV to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
