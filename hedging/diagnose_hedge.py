"""RL과 기준 헤지 전략의 수량, 거래비용, 꼬리손실을 비교합니다."""

from argparse import ArgumentParser
from inspect import signature
from math import isfinite
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch import nn
from yaml import YAMLError

from functions.data_loader import (
    MARKET_MODES,
    common_initial_stock_price,
    get_market_mode,
    load_market,
    market_premium,
    sample_market,
)
from functions.pnl import compute_pnl, summarize_pnl, validate_es_level
from hedging.baselines import bs_positions, no_hedge, no_trade_band_hedge
from hedging.evaluate_hedge import (
    DEFAULT_CONFIG,
    evaluation_fee_rates,
    load_evaluation_settings,
    validate_evaluation_terms,
)
from hedging.rl_core import (
    PATHWISE_SWAP_SCALES,
    Agent,
    HedgeEnv,
    ResBlock,
    build_dataset,
    rollout,
    swap_report_multiplier,
)
from utils.file_utils import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_COLOR = "#126862"
BS_COLOR = "#9b5a22"
HESTON_COLOR = "#4d59a8"


class Performance(NamedTuple):
    es_before_fees: float
    es_after_fees: float
    mean_loss_before_fees: float
    mean_loss_after_fees: float
    mean_stock_fee: float
    mean_swap_fee: float

    @property
    def mean_fee(self):
        return self.mean_stock_fee + self.mean_swap_fee


class _LegacyAgent(nn.Module):
    """Restore checkpoints trained with a single two-output linear head."""

    def __init__(self, input_dim, hidden_dim, block_num):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 2)
        blocks = [ResBlock(hidden_dim, drop_rate=None) for _ in range(block_num)]
        self.net = nn.Sequential(
            self.linear1,
            nn.LeakyReLU(),
            *blocks,
            self.linear2,
            nn.Softplus(),
        )

    def forward(self, market_features, holdings):
        return self.net(torch.cat((market_features, holdings), dim=-1))


def _restore_policy(weights, device, *, strike):
    """Rebuild the supported policy architecture using its saved parameter shapes."""
    hidden_dim, input_dim = weights["linear1.weight"].shape
    trunk_prefix = "mlp_block." if "mlp_block.0.weight" in weights else "net."
    # Each ResBlock in the shared trunk has one LayerNorm.
    block_num = sum(
        name.startswith(trunk_prefix) and name.endswith(".LN.weight")
        for name in weights
    )
    agent_type = Agent
    action_options = {}
    if "swap_action_scale" in weights:
        if "swap_action_scale" not in signature(Agent).parameters:
            raise RuntimeError(
                "This checkpoint uses automatic swap action scaling. "
                "Use hedging/rl_core.py with swap_action_scale support."
            )
        action_options = {
            "swap_action_scale": weights["swap_action_scale"],
            "strike": strike,
        }
    elif f"net.{block_num + 2}.weight" in weights:
        # The old net contains the output layer after its input layers and ResBlocks.
        agent_type = _LegacyAgent

    if trunk_prefix == "mlp_block.":
        action_options.update(
            stock_head_dim=weights["stock_head.0.linear1.weight"].shape[0],
            swap_head_dim=weights["swap_head.0.linear1.weight"].shape[0],
        )

    policy = agent_type(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        block_num=block_num,
        **action_options,
    ).to(device)
    policy.load_state_dict(weights)
    return policy.eval()


@torch.inference_mode()
def predict_holdings(market, checkpoint, device, swap_notional, band=None):
    policy = _restore_policy(
        checkpoint["policy_state_dict"],
        device,
        strike=market["metadata"]["config"]["market"]["K"],
    )
    env = HedgeEnv(checkpoint["stock_cost_rate"], checkpoint["swap_cost_rate"])
    batch = [
        tensor.to(device) for tensor in build_dataset(market, swap_notional).tensors
    ]
    holdings = []

    def record_action(features, previous_holdings):
        action = policy(features, previous_holdings)

        if band is not None:
            scale = env.swap_unit_scale
            if scale is None:
                scale = abs(swap_report_multiplier(swap_notional)) or float("inf")

            widths = torch.empty_like(action)
            widths[:, 0] = band[0]
            widths[:, 1] = band[1] / scale
            action = previous_holdings.clamp(
                min=action - widths, max=action + widths
            )

        holdings.append(env.executed_holdings(action))
        return action

    rollout(env, record_action, batch)
    return torch.stack(holdings, dim=1)  # [paths, hedge steps, stock/swap]


def print_summary(bands, step):
    n_steps = bands["RL stock"].shape[1]
    steps = sorted({0, n_steps // 4, n_steps // 2, 3 * n_steps // 4, n_steps - 1, step})
    print("\nAcross paths (P10 / P50 / P90)")
    print("Swap quantities are per option at notional 1.")
    print(f"{'Step':>4}  " + "  ".join(f"{name:>28}" for name in bands))
    for t in steps:
        cells = [
            " / ".join(f"{value:.5f}" for value in band[:, t])
            for band in bands.values()
        ]
        print(f"{t:>4}  " + "  ".join(f"{cell:>28}" for cell in cells))


def print_market_groups(states, holdings, step):
    print(f"\nStep {step} | Median holdings by market state")
    header = " ".join(f"{name:>12}" for name in holdings)
    print(f"{'State group':<23} {'Paths':>7} {header}")
    for name, values in states.items():
        snapshot = values[:, step]
        p20, p80 = torch.quantile(snapshot, snapshot.new_tensor([0.2, 0.8])).tolist()
        if p20 == p80:
            print(f"{name}: P20 and P80 coincide ({p20:.4f}).")
            continue
        for label, mask in (("<= P20", snapshot <= p20), (">= P80", snapshot >= p80)):
            medians = [
                torch.quantile(value[mask, step], 0.5).item()
                for value in holdings.values()
            ]
            row = " ".join(f"{value:>12.5f}" for value in medians)
            print(f"{name + ' ' + label:<23} {mask.sum().item():>7} {row}")


def comparison_positions(stock_prices, holdings, band_width, swap_band_width):
    bs_delta = holdings["BS delta"]
    strategies = {
        "No hedge": (no_hedge(stock_prices), None),
        "BS delta": (bs_delta, None),
        "BS delta (band)": (no_trade_band_hedge(bs_delta, band_width=band_width), None),
    }
    if "Heston delta" in holdings:
        delta, swap = holdings["Heston delta"], holdings["Heston swap"]
        banded_delta = no_trade_band_hedge(delta, band_width=band_width)
        banded_swap = no_trade_band_hedge(swap, band_width=swap_band_width)
        strategies.update(
            {
                "Heston stock only": (delta, None),
                "Heston stock only (band)": (banded_delta, None),
                "Heston stock + swap": (delta, swap),
                "Heston stock + swap (bands)": (banded_delta, banded_swap),
            }
        )
    strategies["RL stock + RL swap"] = (holdings["RL stock"], holdings["RL swap"])
    return strategies


def evaluate_performance(market, strategies, premium, fee_scenarios, *, es_level=0.95):
    """Evaluate fixed hedge quantities before fees and after each fee scenario."""
    payoff = market["payoff"]
    unhedged_pnl = premium - payoff
    zero = torch.zeros_like(payoff)
    results = {fees: {} for fees in fee_scenarios}

    for name, (stock_positions, swap_positions) in strategies.items():
        # At a unit fee rate, transaction cost equals traded notional.
        stock = compute_pnl(
            market["stock"],
            stock_positions,
            payoff,
            premium=premium,
            cost_rate=1.0,
        )
        gross_pnl = unhedged_pnl + stock["hedge_gain"]
        stock_notional = stock["transaction_cost"]
        swap_notional = zero
        if swap_positions is not None:
            swap = compute_pnl(
                market["variance_swap"],
                swap_positions,
                zero,
                cost_rate=1.0,
                charge_closing_cost=False,
            )
            gross_pnl = gross_pnl + swap["hedge_gain"]
            swap_notional = swap["transaction_cost"]

        mean_before, _, es_before, _ = summarize_pnl(gross_pnl, zero, es_level=es_level)
        for (stock_rate, swap_rate), scores in results.items():
            stock_fee = stock_rate * stock_notional
            swap_fee = swap_rate * swap_notional
            fees = stock_fee + swap_fee
            mean_after, _, es_after, _ = summarize_pnl(
                gross_pnl - fees, fees, es_level=es_level
            )
            scores[name] = Performance(
                es_before,
                es_after,
                -mean_before,
                -mean_after,
                stock_fee.mean().item(),
                swap_fee.mean().item(),
            )
    return results


def print_performance(results, premium, *, es_level=0.95, initial_stock_price=None):
    es_label = f"ES{es_level * 100:g}"
    width = 21 if initial_stock_price is not None else 10

    def net_amount(amount):
        label = f"{amount:.5f}"
        if initial_stock_price is not None:
            label += f" ({amount / initial_stock_price:.4%})"
        return label

    comparisons = (
        ("Add BS stock band", "BS delta", "BS delta (band)"),
        ("Add Heston stock band", "Heston stock only", "Heston stock only (band)"),
        ("Add Heston swap", "Heston stock only", "Heston stock + swap"),
        (
            "Add Heston stock and swap bands",
            "Heston stock + swap",
            "Heston stock + swap (bands)",
        ),
        (
            "Use RL instead of banded Heston",
            "Heston stock + swap (bands)",
            "RL stock + RL swap",
        ),
    )
    for (stock_rate, swap_rate), scores in results.items():
        unhedged = scores["No hedge"]
        print(
            f"\nMaturity results per option | Premium {premium:.6f} | "
            f"Stock fee {stock_rate:.3%} | Swap fee {swap_rate:.3%}"
        )
        if initial_stock_price is not None:
            print(
                f"Percentages in parentheses use the initial stock price (S0 = {initial_stock_price:g})."
            )
        print(
            f"{'Strategy':<29} {es_label + ' pre':>10} {es_label + ' net':>{width}} "
            f"{es_label + ' cut':>10} {'ES cut %':>10} "
            f"{'Mean L pre':>10} {'Mean L net':>{width}} {'Mean L cut':>10} {'Mean fee':>{width}}"
        )
        for name, score in scores.items():
            es_cut = unhedged.es_after_fees - score.es_after_fees
            es_cut_pct = (
                f"{es_cut / unhedged.es_after_fees:+.2%}"
                if unhedged.es_after_fees > 0
                else "N/A"
            )
            mean_cut = unhedged.mean_loss_after_fees - score.mean_loss_after_fees
            print(
                f"{name:<29} {score.es_before_fees:>10.5f} {net_amount(score.es_after_fees):>{width}} "
                f"{es_cut:>+10.5f} {es_cut_pct:>10} {score.mean_loss_before_fees:>10.5f} "
                f"{net_amount(score.mean_loss_after_fees):>{width}} {mean_cut:>+10.5f} "
                f"{net_amount(score.mean_fee):>{width}}"
            )
        print(
            "Cuts are reductions versus no hedge. ES cut % divides the ES cut by unhedged net ES."
        )
        print("Mean L is signed mean loss.")
        print(
            f"\n{'Change vs matching baseline':<35} {es_label + ' change':>12} "
            f"{'Mean L change':>14} {'Fee change':>12}"
        )
        for label, base, variant in comparisons:
            if base not in scores or variant not in scores:
                continue
            before, after = scores[base], scores[variant]
            print(
                f"{label:<35} {after.es_after_fees - before.es_after_fees:>+12.5f} "
                f"{after.mean_loss_after_fees - before.mean_loss_after_fees:>+14.5f} "
                f"{after.mean_fee - before.mean_fee:>+12.5f}"
            )


def label_amounts(axis, rows, amounts, *, initial_stock_price=None):
    for row, amount in zip(rows, amounts, strict=True):
        label = f"{amount:.3f}"
        if initial_stock_price is not None:
            label += f"\n({amount / initial_stock_price:.3%})"
        axis.annotate(
            label,
            (amount, row),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    axis.margins(x=0.30 if initial_stock_price is not None else 0.22)


def plot_loss_comparison(
    axis, rows, before, after, unhedged, *, initial_stock_price=None
):
    axis.axvline(
        unhedged, color="#7a828c", linestyle="--", linewidth=1.2, label="No hedge"
    )
    axis.hlines(rows, before, after, color="#9eacbe", linewidth=1.5)
    axis.scatter(
        before,
        rows,
        facecolors="white",
        edgecolors=RL_COLOR,
        s=62,
        zorder=3,
        label="Before fees",
    )
    axis.scatter(
        after, rows, color=RL_COLOR, marker="D", s=30, zorder=4, label="After fees"
    )
    label_amounts(axis, rows, after, initial_stock_price=initial_stock_price)


def save_performance_plot(
    results,
    path,
    *,
    n_paths,
    premium,
    band_width,
    swap_band_width,
    es_level=0.95,
    initial_stock_price=None,
):
    figure = Figure(figsize=(13.5, 1.5 + 3.6 * len(results)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(results), 3, sharex="col", sharey=True, squeeze=False)

    for row_axes, ((stock_rate, swap_rate), scores) in zip(
        axes, results.items(), strict=True
    ):
        es_axis, mean_axis, fee_axis = row_axes
        unhedged = scores["No hedge"]
        rows = range(len(scores))
        metrics = list(scores.values())
        plot_loss_comparison(
            es_axis,
            rows,
            [score.es_before_fees for score in metrics],
            [score.es_after_fees for score in metrics],
            unhedged.es_after_fees,
            initial_stock_price=initial_stock_price,
        )
        plot_loss_comparison(
            mean_axis,
            rows,
            [score.mean_loss_before_fees for score in metrics],
            [score.mean_loss_after_fees for score in metrics],
            unhedged.mean_loss_after_fees,
            initial_stock_price=initial_stock_price,
        )
        stock_fees = [score.mean_stock_fee for score in metrics]
        swap_fees = [score.mean_swap_fee for score in metrics]
        fee_axis.barh(rows, stock_fees, height=0.6, color="#5171a1", label="Stock fees")
        fee_axis.barh(
            rows,
            swap_fees,
            left=stock_fees,
            height=0.6,
            color="#c58b43",
            label="Swap fees",
        )
        label_amounts(
            fee_axis,
            rows,
            [score.mean_fee for score in metrics],
            initial_stock_price=initial_stock_price,
        )
        es_axis.set_title(f"Loss ES{es_level * 100:g}")
        mean_axis.set_title(
            f"Stock fee {stock_rate:.3%} · Swap fee {swap_rate:.3%}\nMean loss"
        )
        fee_axis.set_title("Mean transaction cost")
        es_axis.set_yticks(rows, list(scores))
        for axis in row_axes:
            axis.set_axisbelow(True)
            axis.grid(axis="x", alpha=0.24)
    axes[0, 0].set_ylim(len(scores) - 0.5, -0.5)
    axes[0, 2].set_xlim(left=0)

    for axis in axes[-1]:
        axis.set_xlabel("Amount per option")
    loss_handles, loss_labels = axes[0, 0].get_legend_handles_labels()
    fee_handles, fee_labels = axes[0, 2].get_legend_handles_labels()
    figure.legend(
        loss_handles + fee_handles,
        loss_labels + fee_labels,
        loc="outside lower center",
        ncols=5,
        frameon=False,
    )
    title = (
        f"Maturity hedge comparison · {n_paths:,} test paths · Premium {premium:.6f}\n"
        f"Band half-widths · Stock {band_width:g} shares · Swap {swap_band_width:g} base units"
    )
    if initial_stock_price is not None:
        title += (
            f"\nPercentages use the initial stock price (S0 = {initial_stock_price:g})"
        )
    figure.suptitle(title)
    figure.savefig(path, dpi=160)


def plot_binned_holdings(axis, state, holdings, series, cutpoints, *, show_range=False):
    """Plot per-bin medians, leaving gaps for bins with fewer than five paths."""
    cutpoints = np.unique(cutpoints)
    bins = np.searchsorted(cutpoints, state)
    centers = np.full(len(cutpoints) + 1, np.nan)
    values = np.column_stack([holdings[name] for name, _ in series])
    quantiles = np.full((3, len(centers), len(series)), np.nan)

    for index in range(len(centers)):
        mask = bins == index
        if mask.sum() < 5:
            continue
        centers[index] = np.median(state[mask])
        quantiles[:, index] = np.quantile(values[mask], [0.1, 0.5, 0.9], axis=0)

    if np.isnan(centers).all():
        axis.text(
            0.5,
            0.5,
            "Insufficient paths",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        return

    for index, (name, color) in enumerate(series):
        p10, p50, p90 = quantiles[:, :, index]
        if show_range:
            axis.fill_between(centers, p10, p90, color=color, alpha=0.12)
        axis.plot(centers, p50, marker="o", markersize=3, label=name, color=color)


def save_plot(bands, states, holdings, step, path):
    stock_series = [("BS delta", BS_COLOR), ("RL stock", RL_COLOR)]
    swap_series = [("RL swap", RL_COLOR)]
    if "Heston delta" in holdings:
        stock_series.append(("Heston delta", HESTON_COLOR))
        swap_series.append(("Heston swap", HESTON_COLOR))

    figure = Figure(figsize=(14, 7), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2)
    stock_time = figure.add_subplot(grid[0, 0])
    swap_time = figure.add_subplot(grid[0, 1])
    stock_state = figure.add_subplot(grid[1, 0])

    for axis, series in ((stock_time, stock_series), (swap_time, swap_series)):
        for name, color in series:
            p10, p50, p90 = bands[name].numpy()
            steps = range(len(p50))
            axis.fill_between(steps, p10, p90, color=color, alpha=0.15)
            axis.plot(steps, p50, label=name, color=color)

    for axis, title, ylabel in (
        (stock_time, "Stock hedge by time", "Shares per option"),
        (
            swap_time,
            "Variance-swap hedge by time",
            "Swap units per option (notional 1)",
        ),
    ):
        axis.axvline(step, color="#757575", linestyle="--", linewidth=0.8)
        axis.set(title=title, xlabel="Hedge step", ylabel=ylabel)
        axis.legend(frameon=False)

    moneyness = states["S / K"][:, step].numpy()
    volatility = states["Volatility (%)"][:, step].numpy()
    snapshot = {name: values[:, step].numpy() for name, values in holdings.items()}
    stock_cuts = np.linspace(moneyness.min(), moneyness.max(), 13)[1:-1]
    plot_binned_holdings(
        stock_state,
        moneyness,
        snapshot,
        stock_series,
        stock_cuts,
        show_range=True,
    )
    stock_state.axvline(1.0, color="#757575", linestyle="--", linewidth=0.8)
    stock_state.set(
        title=f"Stock hedge by moneyness · Step {step}",
        xlabel="Stock price / strike",
        ylabel="Shares per option",
    )

    swap_group = figure.add_subfigure(grid[1, 1])
    swap_group.suptitle(f"Variance-swap hedge by volatility · Step {step}")
    swap_axes = swap_group.subplots(1, 3, sharex=True, sharey=True)
    groups = (
        ("S/K < 0.98", moneyness < 0.98),
        ("0.98 ≤ S/K ≤ 1.02", (moneyness >= 0.98) & (moneyness <= 1.02)),
        ("S/K > 1.02", moneyness > 1.02),
    )
    # Use common volatility bins for all groups, with a bin for zero volatility.
    vol_cuts = np.linspace(0.0, volatility.max(), 9)[:-1]
    for axis, (label, mask) in zip(swap_axes, groups, strict=True):
        group_holdings = {name: snapshot[name][mask] for name, _ in swap_series}
        plot_binned_holdings(
            axis, volatility[mask], group_holdings, swap_series, vol_cuts
        )
        axis.set(title=f"{label}\n{mask.sum():,} paths", xlabel="Volatility (%)")
    swap_axes[0].set_ylabel("Swap units (notional 1)")
    swap_axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4))

    for axis in figure.axes:
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle(
        f"Hedge diagnostics on {len(moneyness):,} test paths\n"
        "Lines show medians in holdings panels; shaded areas show P10–P90"
    )
    figure.savefig(path, dpi=160)


def find_checkpoint(models_dir: Path, run_folder: Path) -> Path:
    candidates = [models_dir / run_folder / "best.pt"]
    if len(run_folder.parts) == 1:
        candidates.extend(
            models_dir / mode / run_folder / "best.pt"
            for mode in (*MARKET_MODES, "unknown")
        )
    matches = [path for path in candidates if path.is_file()]
    if not matches:
        raise FileNotFoundError(
            f"No best.pt found for {run_folder} under {models_dir}."
        )
    if len(matches) > 1:
        choices = ", ".join(
            str(path.parent.relative_to(models_dir)) for path in matches
        )
        raise ValueError(
            f"Multiple runs match {run_folder}. Specify --checkpoint as one of: {choices}."
        )
    return matches[0]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Evaluation YAML for common premium, fees and ES level.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Run name or mode/run name under models/rl_hedge (e.g. fixed/my_run)",
    )
    parser.add_argument(
        "--test-market", type=Path, help="Override the matching test market .pt file"
    )
    parser.add_argument(
        "--paths",
        type=int,
        default=10000,
        help="Number of test paths to sample (default: 10000)",
    )
    parser.add_argument(
        "--step",
        type=int,
        help="Snapshot step, starting at zero (default: middle step)",
    )
    parser.add_argument(
        "--with-heston",
        action="store_true",
        help="Include Heston delta and swap",
        default=True,
    )
    parser.add_argument("--workers", type=int, default=4, help="Heston CPU workers")
    parser.add_argument(
        "--band-width",
        type=float,
        default=0.05,
        help="BS and Heston stock band half-width in shares (default: 0.05).",
    )
    parser.add_argument(
        "--swap-band-width",
        type=float,
        default=20.0,
        help="Heston swap band half-width in base swap units (default: 20).",
    )
    parser.add_argument(
        "--cost-rates",
        type=float,
        nargs="+",
        metavar="RATE",
        help="Reprice fixed holdings at each rate, applied to both stock and swap. "
        "By default use the evaluation YAML fees.",
    )
    parser.add_argument(
        "--premium", type=float, help="Override the evaluation market premium."
    )
    parser.add_argument(
        "--es-level", type=float, help="Override the evaluation ES level."
    )
    args = parser.parse_args()
    if args.paths < 1:
        parser.error("--paths must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not isfinite(args.band_width) or args.band_width < 0:
        parser.error("--band-width must be finite and nonnegative")
    if not isfinite(args.swap_band_width) or args.swap_band_width < 0:
        parser.error("--swap-band-width must be finite and nonnegative")
    try:
        settings = load_evaluation_settings(args.config)
        premium_override = (
            args.premium if args.premium is not None else settings["premium"]
        )
        stock_rates = (
            args.cost_rates if args.cost_rates is not None else settings["cost_rates"]
        )
        swap_rates = (
            None if args.cost_rates is not None else settings["swap_cost_rates"]
        )
        es_level = args.es_level if args.es_level is not None else settings["es_level"]
        validate_evaluation_terms(premium_override, stock_rates, swap_rates)
        validate_es_level(es_level)
    except (OSError, TypeError, ValueError, YAMLError) as error:
        parser.error(str(error))

    try:
        checkpoint_path = find_checkpoint(
            REPO_ROOT / "models" / "rl_hedge", args.checkpoint
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    train_config = checkpoint.get("train_config", {})
    swap_notional = checkpoint.get("swap_notional")
    if swap_notional is None:
        swap_notional = train_config.get("market", {}).get("swap_notation_price")
    if swap_notional is None:
        config_path = REPO_ROOT / "hedging/configs/RL_hedge.yaml"
        config = load_yaml(config_path)
        swap_notional = config["market"]["swap_notation_price"]
        if swap_notional in PATHWISE_SWAP_SCALES:
            parser.error(
                "This checkpoint has no swap scale. "
                "Set swap_notation_price to its original numeric training value."
            )

    test_path = args.test_market
    if test_path is None:
        data_dir = train_config.get("data_dir")
        if data_dir is None:
            data_dir = load_yaml(REPO_ROOT / "hedging/configs/RL_hedge.yaml")[
                "data_dir"
            ]
        filename = f"market_{checkpoint['data_id']}.pt"
        test_path = REPO_ROOT / Path(data_dir).expanduser() / "test" / filename
    if not test_path.is_file():
        parser.error(
            f"Test market not found at {test_path}. Use --test-market to specify its path."
        )

    market = load_market(test_path, split="test")
    try:
        premium = market_premium(market, test_path, premium_override)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    initial_stock_price = common_initial_stock_price(market["stock"])
    market = sample_market(market, args.paths, seed=1997)
    test_mode = get_market_mode(market, test_path)
    n_paths, n_prices = market["stock"].shape
    n_steps = n_prices - 1
    if n_paths == 0 or n_steps < 1:
        parser.error(
            "The test market needs at least one path and two price observations."
        )
    step = n_steps // 2 if args.step is None else args.step
    if not 0 <= step < n_steps:
        parser.error(f"--step must be between 0 and {n_steps - 1}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    positions = predict_holdings(
        market,
        checkpoint,
        device,
        swap_notional=swap_notional,
    ).cpu()
    holdings = {
        "RL stock": positions[..., 0],
        "BS delta": bs_positions(market),
        "RL swap": positions[..., 1] * swap_report_multiplier(swap_notional),
    }
    if args.with_heston:
        from hedging.heston_hedge import heston_holdings

        print(
            f"Computing Heston holdings with up to {args.workers} CPU workers.",
            flush=True,
        )
        heston = heston_holdings(market, workers=args.workers)
        holdings["Heston delta"] = heston.delta
        holdings["Heston swap"] = heston.swap

    bands = {
        name: torch.quantile(values, values.new_tensor([0.1, 0.5, 0.9]), dim=0)
        for name, values in holdings.items()
    }
    strike = market["metadata"]["config"]["market"]["K"]
    states = {
        "S / K": market["stock"][:, :-1] / strike,
        "Volatility (%)": 100 * market["variance"][:, :-1].clamp_min(0).sqrt(),
    }

    print(
        f"Checkpoint {args.checkpoint} | {test_mode} market | {n_paths:,} test paths | {n_steps} hedge steps"
    )
    print_summary(bands, step)
    print_market_groups(states, holdings, step)

    fee_scenarios = [
        (stock_rate, swap_rate)
        for stock_rate, rates in evaluation_fee_rates(stock_rates, swap_rates)
        for swap_rate in rates
    ]
    strategies = comparison_positions(
        market["stock"],
        holdings,
        args.band_width,
        args.swap_band_width,
    )

    banded = predict_holdings(
        market, checkpoint, device, swap_notional,
        band=(args.band_width, args.swap_band_width),
    ).cpu()
    strategies["RL stock + RL swap (bands)"] = (
        banded[..., 0],
        banded[..., 1] * swap_report_multiplier(swap_notional),
    )

    performance = evaluate_performance(
        market, strategies, premium, fee_scenarios, es_level=es_level
    )
    print_performance(
        performance,
        premium,
        es_level=es_level,
        initial_stock_price=initial_stock_price,
    )

    suffix = "_with_heston" if args.with_heston else ""
    file_name = args.checkpoint.with_name(
        f"{args.checkpoint.stem}_hedge_quantities_step_{step:02d}{suffix}.png"
    )
    save_path = (
        REPO_ROOT / "diagnose_graph" / test_mode / args.checkpoint.name / test_path.stem
    )
    save_path.mkdir(parents=True, exist_ok=True)
    quantities_path = save_path / file_name.name
    save_plot(bands, states, holdings, step, quantities_path)
    print(f"Saved {quantities_path.relative_to(REPO_ROOT)}")

    performance_path = save_path / f"{args.checkpoint.name}_hedge_performance.png"
    save_performance_plot(
        performance,
        performance_path,
        n_paths=n_paths,
        premium=premium,
        band_width=args.band_width,
        swap_band_width=args.swap_band_width,
        es_level=es_level,
        initial_stock_price=initial_stock_price,
    )
    print(f"Saved {performance_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
