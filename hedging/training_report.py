"""학습 후 결과 시각화 함수 (자동 적용)"""

import csv
from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from hedging.rl_core import OBJECTIVE_LOSS_KEY, swap_report_multiplier

ASSETS = ("stock", "swap")
ASSET_COLORS = {"stock": "#176b91", "swap": "#a15329"}
ASSET_UNITS = {
    "stock": "Shares per option",
    "swap": "Swap units per option (notional 1)",
}
PERCENTILES = (10, 50, 90)


def _quantiles(holdings):
    holdings = holdings.float()
    return torch.quantile(holdings, holdings.new_tensor([0.10, 0.50, 0.90]), dim=0)


def _holding_columns(bands, swap_notional):
    unit_scales = (1.0, swap_report_multiplier(swap_notional))
    columns = {
        f"{asset}_p{percentile}": bands[p, a].item() * unit_scales[a]
        for a, asset in enumerate(ASSETS)
        for p, percentile in enumerate(PERCENTILES)
    }
    return {**columns, "swap_unit_notional": 1}


def validation_diagnostics(holdings, hedge_effect, *, swap_notional=1.0):
    return {
        **{
            f"validation_{name}": value
            for name, value in hedge_effect.items()
            if name not in ("es_with_both", "loss_with_both")
        },
        "validation_holding_paths": holdings.shape[0],
        **_holding_columns(_quantiles(holdings.flatten(0, 1)), swap_notional),
    }


def epoch_metrics(
    epoch,
    train_loss,
    validation,
    es_key,
    holdings,
    *,
    hedge_effect,
    swap_notional=1.0,
):
    """Summarize holdings across the sampled validation paths and hedge steps."""
    return {
        "epoch": epoch,
        "train_mean_batch_loss_over_s0": train_loss,
        "validation_loss": validation.get(OBJECTIVE_LOSS_KEY, validation[es_key]),
        "validation_es": validation[es_key],
        "validation_mean_pnl": validation["Mean P&L"],
        "validation_pnl_std": validation["P&L std"],
        "validation_mean_cost": validation["Mean cost"],
        **validation_diagnostics(holdings, hedge_effect, swap_notional=swap_notional),
    }


def step_holding_metrics(holdings, *, swap_notional=1.0, **metadata):
    """Compute quantity percentiles across paths at each hedge step."""
    bands = _quantiles(holdings)
    return [
        {
            "step": step,
            **metadata,
            "sampled_paths": len(holdings),
            **_holding_columns(bands[:, step], swap_notional),
        }
        for step in range(holdings.shape[1])
    ]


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
    color = ASSET_COLORS[asset]
    lower = [row[f"{asset}_p10"] for row in rows]
    median = [row[f"{asset}_p50"] for row in rows]
    upper = [row[f"{asset}_p90"] for row in rows]
    axis.fill_between(x, lower, upper, color=color, alpha=0.15, label="P10–P90")
    axis.plot(x, median, color=color, marker="o", markersize=3, label="P50")
    axis.set_ylabel(ASSET_UNITS[asset])
    axis.legend(frameon=False)


def save_training_report(
    run_dir,
    history,
    es_level,
    best_epoch,
    *,
    initial_stock_price,
    update_history=None,
    diagnostic_history=None,
    render_plot=True,
    best_update=None,
    mean_loss_weight=0.0,
):
    run_dir = Path(run_dir)
    if render_plot and history:
        _write_csv(run_dir / "training_history.csv", history)
    if update_history:
        _write_csv(run_dir / "training_updates.csv", update_history)
    if not render_plot:
        return

    by_update = update_history is not None
    loss_rows = update_history if by_update else history
    x_key = "update" if by_update else "epoch"
    train_key = (
        "train_batch_loss_over_s0" if by_update else "train_mean_batch_loss_over_s0"
    )
    legacy_train_key = (
        "train_batch_es_over_s0" if by_update else "train_mean_batch_es_over_s0"
    )
    loss_x = [row[x_key] for row in loss_rows]
    diagnostic_rows = history if diagnostic_history is None else diagnostic_history
    diagnostic_key = "epoch" if diagnostic_history is None else "update"
    diagnostic_x = [row[diagnostic_key] for row in diagnostic_rows]
    es_label = f"ES{es_level * 100:g}"

    figure = Figure(figsize=(11.5, 9.5), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(3, 2)
    train_axis = figure.add_subplot(grid[0, 0])
    valid_axis = figure.add_subplot(grid[0, 1], sharex=train_axis)

    stock_axis = figure.add_subplot(grid[1, 0])
    holdings_axes = (stock_axis, figure.add_subplot(grid[1, 1], sharex=stock_axis))
    effect_axis = figure.add_subplot(grid[2, :], sharex=stock_axis)
    figure.suptitle("Training and validation")

    train_axis.plot(
        loss_x,
        [100 * row.get(train_key, row.get(legacy_train_key)) for row in loss_rows],
        color="#176b91",
        marker=".",
        linewidth=1,
    )
    train_label = "Batch" if by_update else "Mean batch"
    train_axis.set(
        title="Train loss before premium",
        ylabel=f"{train_label} loss (% of initial stock price)",
    )
    valid_axis.plot(
        loss_x,
        [row.get("validation_loss", row["validation_es"]) for row in loss_rows],
        color="#126862",
        marker=".",
        linewidth=1,
        label=OBJECTIVE_LOSS_KEY,
    )
    valid_axis.set(title="Validation loss with premium", ylabel="Currency per option")
    if mean_loss_weight:
        valid_axis.plot(
            loss_x,
            [row["validation_es"] for row in loss_rows],
            color="#777777",
            linestyle=":",
            linewidth=1,
            label=es_label,
        )

    if by_update and history:
        valid_axis.scatter(
            [row["update"] for row in history],
            [row.get("validation_loss", row["validation_es"]) for row in history],
            marker="s",
            s=18,
            color="#a15329",
            zorder=3,
            label="Epoch end",
        )
    if initial_stock_price is not None:
        percent_per_currency_unit = 100 / initial_stock_price
        valid_percent_axis = valid_axis.secondary_yaxis(
            "right",
            functions=(
                lambda value: value * percent_per_currency_unit,
                lambda percent: percent / percent_per_currency_unit,
            ),
        )
        valid_percent_axis.set_ylabel("Loss (% of initial stock price)")
        valid_percent_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    for asset, quantity_axis in zip(ASSETS, holdings_axes):
        _plot_holdings(quantity_axis, diagnostic_x, diagnostic_rows, asset)
        quantity_axis.set_title(f"Validation {asset} holdings across paths and steps")

    stock_reduction = [
        row.get("validation_stock_loss_reduction", row["validation_stock_es_reduction"])
        for row in diagnostic_rows
    ]
    swap_reduction = [
        row.get("validation_swap_loss_reduction", row["validation_swap_es_reduction"])
        for row in diagnostic_rows
    ]
    effect_axis.axhline(0, color="#777777", linestyle=":", linewidth=1)
    effect_axis.set_ylabel("Objective loss reduction per option")
    effect_axis.plot(
        diagnostic_x,
        stock_reduction,
        color=ASSET_COLORS["stock"],
        marker="o",
        markersize=3,
        label="Stock",
    )
    effect_axis.plot(
        diagnostic_x,
        swap_reduction,
        color=ASSET_COLORS["swap"],
        marker="o",
        markersize=3,
        label="Variance swap",
    )
    effect_axis.set_title("Validation hedge contribution | Shared scale")
    effect_axis.legend(frameon=False)
    loss_axes = (train_axis, valid_axis)
    diagnostic_axes = (*holdings_axes, effect_axis)

    for axis in loss_axes:
        _style_axis(axis, "Training update" if by_update else "Epoch")
    for axis in diagnostic_axes:
        _style_axis(axis, "Epoch" if diagnostic_history is None else "Training update")

    if best_epoch is not None:
        best_row = {"epoch": best_epoch, "update": best_update}
        label = f"Best epoch {best_epoch}"
        if best_update is not None:
            label += f" | step {best_update:,}"
        else:
            best_row = next(
                (row for row in history if row["epoch"] == best_epoch),
                best_row,
            )
        for axes, key in ((loss_axes, x_key), (diagnostic_axes, diagnostic_key)):
            x = best_row.get(key)
            if x is None:
                continue
            for axis in axes:
                axis.axvline(
                    x,
                    color="#616161",
                    linestyle="--",
                    linewidth=1,
                    label=label,
                )
    if best_epoch is not None or (by_update and history) or mean_loss_weight:
        valid_axis.legend(frameon=False)

    _save_figure(figure, run_dir / "training.png")


def save_step_holdings(run_dir, step_history):
    """Compare median positions by hedge step at representative training epochs."""
    run_dir = Path(run_dir)
    _write_csv(
        run_dir / "validation_holdings_by_step.csv",
        [row for epoch_rows in step_history for row in epoch_rows],
    )
    displayed = step_history
    if len(step_history) > 4:
        last_index = len(step_history) - 1
        displayed = [step_history[round(last_index * index / 3)] for index in range(4)]
    paths = step_history[0][0]["sampled_paths"]
    line_styles = (
        ("#176b91", "--"),
        ("#a15329", "-."),
        ("#31815d", ":"),
        ("#714591", "-"),
    )

    figure = Figure(figsize=(11.5, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"Median holdings by hedge step | {paths:,} fixed validation paths")
    axes = figure.subplots(1, 2, sharex=True)
    for axis, asset in zip(axes, ASSETS):
        for epoch_rows, (color, linestyle) in zip(displayed, line_styles):
            steps = [row["step"] for row in epoch_rows]
            medians = [row[f"{asset}_p50"] for row in epoch_rows]
            axis.plot(
                steps,
                medians,
                color=color,
                linestyle=linestyle,
                marker="o",
                markersize=2.5,
                label=f"Epoch {epoch_rows[0]['epoch']}",
            )
        axis.set(
            title="Stock" if asset == "stock" else "Variance swap",
            ylabel=ASSET_UNITS[asset],
        )
        _style_axis(axis, "Hedge step (zero-based)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", frameon=False, ncols=len(displayed)
    )
    _save_figure(figure, run_dir / "holdings_by_step.png")


def _test_loss_label(loss, initial_stock_price, *, decimals=6):
    label = f"{loss:.{decimals}f}"
    if initial_stock_price is not None:
        label += f" ({loss / initial_stock_price:.4%})"
    return label


def _plot_test_effect(axis, es_key, hedge_effect, *, initial_stock_price=None):
    axis.set_axis_off()
    axis.set_title(f"Maturity loss per option on {hedge_effect['paths']:,} test paths")
    rows = (
        ("Stock + swap", "with_both"),
        ("Swap only (stock removed)", "without_stock"),
        ("Stock only (swap removed)", "without_swap"),
        ("No hedge", "without_both"),
    )
    full_loss = hedge_effect.get("loss_with_both", hedge_effect["es_with_both"])
    cells = []
    for label, key in rows:
        es = hedge_effect[f"es_{key}"]
        loss = hedge_effect.get(f"loss_{key}", es)
        change = loss - full_loss
        change_label = f"{change:+.6f}"
        if initial_stock_price is not None:
            change_label += f" ({100 * change / initial_stock_price:+.4f} pp)"
        cells.append(
            [
                label,
                _test_loss_label(loss, initial_stock_price),
                _test_loss_label(es, initial_stock_price),
                change_label,
            ]
        )
    table = axis.table(
        cellText=cells,
        colLabels=("Holdings used", OBJECTIVE_LOSS_KEY, es_key, "Objective change"),
        colWidths=(0.32, 0.22, 0.22, 0.24),
        bbox=(0.07, 0.02, 0.86, 0.9),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d8dfe3")
        cell.get_text().set_ha("left" if column == 0 else "right")
        if row <= 1:
            cell.set_facecolor("#edf2f5")
            cell.set_text_props(weight="bold")


def save_test_holdings(
    run_dir,
    holdings,
    epoch,
    es_key,
    test_es,
    *,
    objective_loss=None,
    hedge_effect=None,
    swap_notional=1.0,
    initial_stock_price=None,
):
    """Plot the best checkpoint's holdings across sampled test paths by step."""
    run_dir = Path(run_dir)
    rows = step_holding_metrics(
        holdings, checkpoint_epoch=epoch, swap_notional=swap_notional
    )
    steps = [row["step"] for row in rows]
    _write_csv(run_dir / "test_holdings.csv", rows)
    rows_in_figure = 2 if hedge_effect is not None else 1
    figure = Figure(
        figsize=(11.5, 6.5 if rows_in_figure == 2 else 4.5), layout="constrained"
    )
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(
        rows_in_figure, 2, height_ratios=(1.4, 1) if rows_in_figure == 2 else None
    )
    title = (
        f"Best epoch {epoch} | {len(holdings):,} test paths sampled\n"
        f"Full test {es_key} {_test_loss_label(test_es, initial_stock_price, decimals=4)}"
    )
    if objective_loss is not None:
        title += f" | {OBJECTIVE_LOSS_KEY} {_test_loss_label(objective_loss, initial_stock_price, decimals=4)}"
    if initial_stock_price is not None:
        title += f" | % of S0 ({initial_stock_price:g})"
    figure.suptitle(title)
    for column, asset in enumerate(ASSETS):
        axis = figure.add_subplot(grid[0, column])
        _plot_holdings(axis, steps, rows, asset)
        axis.set_title(f"Test {asset} holdings")
        _style_axis(axis, "Hedge step (zero-based)")
    if hedge_effect is not None:
        _write_csv(
            run_dir / "test_hedge_effect.csv",
            [{"checkpoint_epoch": epoch, **hedge_effect}],
        )
        _plot_test_effect(
            figure.add_subplot(grid[1, :]),
            es_key,
            hedge_effect,
            initial_stock_price=initial_stock_price,
        )
    _save_figure(figure, run_dir / "test_holdings.png")
