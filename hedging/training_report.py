"""Write per-run training metrics and hedge holding plots."""

import csv
from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


ASSETS = ("stock", "swap")
PERCENTILES = (10, 50, 90)


def _quantiles(holdings):
    holdings = holdings.float()
    return torch.quantile(holdings, holdings.new_tensor([0.10, 0.50, 0.90]), dim=0)


def _holding_columns(bands):
    return {
        f"{asset}_p{percentile}": bands[p, a].item()
        for a, asset in enumerate(ASSETS)
        for p, percentile in enumerate(PERCENTILES)
    }


def epoch_metrics(epoch, train_loss, validation, es_key, holdings):
    """Summarize holdings across the sampled validation paths and hedge steps."""
    return {
        "epoch": epoch,
        "train_mean_batch_es_over_s0": train_loss,
        "validation_es": validation[es_key],
        "validation_mean_pnl": validation["Mean P&L"],
        "validation_pnl_std": validation["P&L std"],
        "validation_mean_cost": validation["Mean cost"],
        "validation_holding_paths": holdings.shape[0],
        **_holding_columns(_quantiles(holdings.flatten(0, 1))),
    }


def _write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _save_figure(figure, path):
    temporary = path.with_suffix(".png.tmp")
    figure.savefig(temporary, dpi=150, format="png")
    temporary.replace(path)


def _style_axis(axis, xlabel):
    axis.set_xlabel(xlabel)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    axis.grid(alpha=0.18)
    axis.set_axisbelow(True)


def _plot_holdings(axis, x, rows, asset):
    color = "#176b91" if asset == "stock" else "#a15329"
    lower = [row[f"{asset}_p10"] for row in rows]
    median = [row[f"{asset}_p50"] for row in rows]
    upper = [row[f"{asset}_p90"] for row in rows]
    axis.fill_between(x, lower, upper, color=color, alpha=0.15, label="P10–P90")
    axis.plot(x, median, color=color, marker="o", markersize=3, label="P50")
    axis.set_ylabel("Shares per option" if asset == "stock" else "Swap units per option")
    axis.legend(frameon=False)


def save_training_report(run_dir, history, es_level, best_epoch):
    """Update the CSV and training plot after a completed epoch."""
    run_dir = Path(run_dir)
    _write_csv(run_dir / "training_history.csv", history)
    epochs = [row["epoch"] for row in history]
    es_label = f"ES{es_level * 100:g}"

    figure = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(figure)
    (train_axis, valid_axis), (stock_axis, swap_axis) = figure.subplots(2, 2)
    figure.suptitle("Training and validation")
    train_axis.plot(epochs, [100 * row["train_mean_batch_es_over_s0"] for row in history],
                    color="#176b91", marker="o", markersize=3)
    train_axis.set(title="Train loss before premium",
                   ylabel=f"Mean batch {es_label} (% of initial stock price)")
    valid_axis.plot(epochs, [row["validation_es"] for row in history],
                    color="#126862", marker="o", markersize=3)
    valid_axis.set(title=f"Validation {es_label} with premium", ylabel="Currency per option")
    if best_epoch is not None:
        valid_axis.axvline(best_epoch, color="#616161", linestyle="--", linewidth=1,
                          label=f"Best epoch {best_epoch}")
        valid_axis.legend(frameon=False)
    for asset, axis in zip(ASSETS, (stock_axis, swap_axis)):
        _plot_holdings(axis, epochs, history, asset)
        axis.set_title(f"Validation {asset} holdings across paths and steps")
    for axis in figure.axes:
        _style_axis(axis, "Epoch")
    _save_figure(figure, run_dir / "training.png")


def save_test_holdings(run_dir, holdings, epoch, es_key, test_es):
    """Plot the best checkpoint's holdings across sampled test paths by step."""
    run_dir = Path(run_dir)
    bands = _quantiles(holdings)
    steps = list(range(holdings.shape[1]))
    rows = [
        {"step": step, "checkpoint_epoch": epoch, "sampled_paths": len(holdings),
         **_holding_columns(bands[:, step])}
        for step in steps
    ]
    _write_csv(run_dir / "test_holdings.csv", rows)
    figure = Figure(figsize=(11, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(
        f"Best epoch {epoch} | {len(holdings):,} test paths sampled"
        f" | Full test {es_key} {test_es:.4f}"
    )
    for asset, axis in zip(ASSETS, figure.subplots(1, 2)):
        _plot_holdings(axis, steps, rows, asset)
        axis.set_title(f"Test {asset} holdings")
        _style_axis(axis, "Hedge step (zero-based)")
    _save_figure(figure, run_dir / "test_holdings.png")
