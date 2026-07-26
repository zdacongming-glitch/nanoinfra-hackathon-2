#!/usr/bin/env python3
"""Visualize A0 MHA and the kernel-matched S0/S1 Attention Sink ablation."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


TRAIN_RE = re.compile(
    r"Step\s+(?P<step>\d+)/(?P<max_steps>\d+).*?"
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
PARAM_RE = re.compile(r"Model parameters:\s*(?P<params>[-+0-9.eE]+)B")


def parse_time(path: Path) -> tuple[int, int]:
    values: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = int(float(value.strip()))
    return values["WALL_SECONDS"], values["EXIT_STATUS"]


def parse_run(
    run_dir: Path,
    method: str,
    *,
    explicit_kernel: bool,
    learnable_sink: bool,
) -> dict:
    log_path = run_dir / "train.log"
    time_path = run_dir / "time.txt"
    if not log_path.is_file() or not time_path.is_file():
        raise FileNotFoundError(f"Missing train.log or time.txt under {run_dir}")

    train_rows: list[dict[str, float]] = []
    val_rows: list[dict[str, float]] = []
    params_b = None

    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        train_match = TRAIN_RE.search(line)
        if train_match:
            raw = train_match.groupdict()
            train_rows.append(
                {
                    "step": int(raw["step"]),
                    "max_steps": int(raw["max_steps"]),
                    "loss": float(raw["loss"]),
                    "grad_norm": float(raw["grad_norm"]),
                    "lrm": float(raw["lrm"]),
                    "dt_ms": float(raw["dt_ms"]),
                    "tok_s": float(raw["tok_s"].replace(",", "")),
                    "mfu": float(raw["mfu"]),
                }
            )

        val_match = VAL_RE.search(line)
        if val_match:
            raw = val_match.groupdict()
            val_rows.append(
                {
                    "step": int(raw["step"]),
                    "val_ce": float(raw["val_ce"]),
                    "val_bpb": float(raw["val_bpb"]),
                }
            )

        param_match = PARAM_RE.search(line)
        if param_match:
            params_b = float(param_match.group("params"))

    if not train_rows:
        raise ValueError(f"No training rows found in {log_path}")
    if not val_rows:
        raise ValueError(f"No validation result found in {log_path}")

    wall_seconds, exit_status = parse_time(time_path)
    stable_rows = [row for row in train_rows if row["step"] > 0]
    final_val = val_rows[-1]
    return {
        "method": method,
        "explicit_kernel": explicit_kernel,
        "learnable_sink": learnable_sink,
        "train": train_rows,
        "steps": int(train_rows[-1]["step"]) + 1,
        "wall_seconds": wall_seconds,
        "exit_status": exit_status,
        "val_ce": final_val["val_ce"],
        "val_bpb": final_val["val_bpb"],
        "mean_tok_s": statistics.fmean(row["tok_s"] for row in stable_rows),
        "median_tok_s": statistics.median(row["tok_s"] for row in stable_rows),
        "mean_mfu": statistics.fmean(row["mfu"] for row in stable_rows),
        "median_dt_ms": statistics.median(row["dt_ms"] for row in stable_rows),
        "params_b": params_b,
    }


def write_summary(path: Path, runs: list[dict]) -> None:
    fields = [
        "method",
        "explicit_kernel",
        "learnable_sink",
        "steps",
        "wall_seconds",
        "exit_status",
        "val_ce",
        "val_bpb",
        "mean_tok_s",
        "median_tok_s",
        "mean_mfu",
        "median_dt_ms",
        "params_b",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({field: run[field] for field in fields})


def write_training_rows(path: Path, runs: list[dict]) -> None:
    fields = [
        "method",
        "step",
        "max_steps",
        "loss",
        "grad_norm",
        "lrm",
        "dt_ms",
        "tok_s",
        "mfu",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            for row in run["train"]:
                writer.writerow({"method": run["method"], **row})


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "-",
            "lines.linewidth": 1.6,
        }
    )


def plot_runs(output_dir: Path, runs: list[dict]) -> None:
    configure_style()
    colors = {
        "A0 Fused MHA": "#7A7A7A",
        "S0 Explicit MHA": "#0072B2",
        "S1 MHA + Sink": "#D55E00",
    }
    styles = {
        "A0 Fused MHA": "--",
        "S0 Explicit MHA": "-.",
        "S1 MHA + Sink": "-",
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.3), constrained_layout=True)

    ax = axes[0, 0]
    for run in runs:
        rows = run["train"]
        ax.plot(
            [row["step"] for row in rows],
            [row["loss"] for row in rows],
            color=colors[run["method"]],
            linestyle=styles[run["method"]],
            label=run["method"],
        )
    ax.set(title="Optimization", xlabel="Training step", ylabel="Train cross-entropy")
    ax.legend()

    ax = axes[0, 1]
    for run in runs:
        rows = [row for row in run["train"] if row["step"] > 0]
        ax.plot(
            [row["step"] for row in rows],
            [row["tok_s"] / 1000 for row in rows],
            color=colors[run["method"]],
            linestyle=styles[run["method"]],
        )
    ax.set(title="Throughput", xlabel="Training step", ylabel="Tokens/s (thousands)")

    ax = axes[1, 0]
    for run in runs:
        rows = [row for row in run["train"] if row["step"] > 0]
        ax.plot(
            [row["step"] for row in rows],
            [row["mfu"] for row in rows],
            color=colors[run["method"]],
            linestyle=styles[run["method"]],
        )
    ax.set(title="Model FLOPs Utilization", xlabel="Training step", ylabel="MFU (%)")

    ax = axes[1, 1]
    labels = [run["method"] for run in runs]
    values = [run["val_bpb"] for run in runs]
    bars = ax.bar(
        labels,
        values,
        color=[colors[run["method"]] for run in runs],
        width=0.62,
        edgecolor="white",
    )
    floor = max(0.0, min(values) - 0.06)
    ax.set_ylim(floor, max(values) + 0.04)
    ax.set(title="Final Validation BPB (lower is better)", ylabel="Bits per byte")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", labelrotation=9)
    for bar, run in zip(bars, runs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{run['val_bpb']:.4f}\n{run['wall_seconds']} s",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.suptitle(
        "Hackathon 2 Attention Sink: Kernel-Matched Ablation",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(output_dir / "attention_sink_comparison.png")
    fig.savefig(output_dir / "attention_sink_comparison.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--s0-dir", type=Path, required=True)
    parser.add_argument("--s1-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = [
        parse_run(
            args.baseline_dir,
            "A0 Fused MHA",
            explicit_kernel=False,
            learnable_sink=False,
        ),
        parse_run(
            args.s0_dir,
            "S0 Explicit MHA",
            explicit_kernel=True,
            learnable_sink=False,
        ),
        parse_run(
            args.s1_dir,
            "S1 MHA + Sink",
            explicit_kernel=True,
            learnable_sink=True,
        ),
    ]
    for run in runs:
        if run["exit_status"] != 0:
            raise RuntimeError(f"{run['method']} exited with status {run['exit_status']}")

    write_summary(args.output_dir / "attention_sink_summary.csv", runs)
    write_training_rows(
        args.output_dir / "attention_sink_training_metrics.csv", runs
    )
    plot_runs(args.output_dir, runs)

    a0, s0, s1 = runs
    print(f"A0 Fused MHA    BPB={a0['val_bpb']:.4f}, wall={a0['wall_seconds']} s")
    print(f"S0 Explicit MHA BPB={s0['val_bpb']:.4f}, wall={s0['wall_seconds']} s")
    print(f"S1 MHA + Sink   BPB={s1['val_bpb']:.4f}, wall={s1['wall_seconds']} s")
    print(f"Kernel drift (S0 - A0)={s0['val_bpb'] - a0['val_bpb']:+.4f} BPB")
    print(f"Sink effect  (S1 - S0)={s1['val_bpb'] - s0['val_bpb']:+.4f} BPB")
    print(f"Artifacts written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
