"""RL과 다른 Hedge들의 헤지 수량 비교 시각화"""

from argparse import ArgumentParser
from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from functions.data_loader import load_market, sample_market
from functions.pnl import compute_pnl, summarize_pnl
from hedging.baselines import bs_positions
from hedging.rl_core import Agent, HedgeEnv, build_dataset, rollout
from utils.file_utils import load_yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def predict_holdings(market, checkpoint, device, swap_notional):
    weights = checkpoint["policy_state_dict"]
    hidden_dim, input_dim = weights["linear1.weight"].shape
    block_num = checkpoint.get("train_config", {}).get("block_num")
    if block_num is None:
        # Older checkpoints may omit the depth. Each ResBlock has one LayerNorm.
        block_num = sum(
            name.startswith("net.") and name.endswith(".LN.weight") for name in weights
        )
    policy = Agent(
        input_dim=input_dim, hidden_dim=hidden_dim, block_num=block_num,
    ).to(device)
    policy.load_state_dict(weights)
    policy.eval()

    env = HedgeEnv(checkpoint["stock_cost_rate"], checkpoint["swap_cost_rate"])
    batch = [tensor.to(device) for tensor in build_dataset(market, swap_notional).tensors]
    holdings = []

    def record_action(features, previous_holdings):
        action = policy(features, previous_holdings)
        holdings.append(action)
        return action

    rollout(env, record_action, batch)
    return torch.stack(holdings, dim=1)  # [paths, hedge steps, stock/swap]


def print_summary(bands, step):
    n_steps = bands["RL stock"].shape[1]
    steps = sorted(
        {0, n_steps // 4, n_steps // 2, 3 * n_steps // 4, n_steps - 1, step}
    )
    print("\nAcross paths (P10 / P50 / P90)")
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


def print_performance(market, holdings, checkpoint):
    premium = checkpoint.get("premium", 0.0)
    stock_rate = checkpoint["stock_cost_rate"]
    swap_rate = checkpoint["swap_cost_rate"]
    payoff = market["payoff"]
    strategies = (
        ("BS delta", "BS delta", None),
        ("Heston delta + Heston swap", "Heston delta", "Heston swap"),
        ("RL stock + RL swap", "RL stock", "RL swap"),
    )

    print(
        f"\nPer-option P&L | Premium {premium:.6f} | "
        f"Stock fee {stock_rate:.3%} | Swap fee {swap_rate:.3%}"
    )
    if "premium" not in checkpoint:
        print("Premium defaults to 0 for this checkpoint.")
    print(
        f"{'Strategy':<28} {'Mean P&L':>12} {'P&L std':>12} "
        f"{'Loss ES95':>12} {'Mean cost':>12}"
    )
    for label, stock_name, swap_name in strategies:
        stock = compute_pnl(
            market["stock"], holdings[stock_name], payoff,
            premium=premium, cost_rate=stock_rate,
        )
        pnl, costs = stock["net_pnl"], stock["transaction_cost"]
        if swap_name is not None:
            swap = compute_pnl(
                market["variance_swap"], holdings[swap_name], torch.zeros_like(payoff),
                cost_rate=swap_rate, charge_closing_cost=False,
            )
            pnl = pnl + swap["net_pnl"]
            costs = costs + swap["transaction_cost"]
        metrics = summarize_pnl(pnl, costs)
        print(f"{label:<28} " + " ".join(f"{value:>12.6f}" for value in metrics))


def save_plot(bands, states, holdings, step, path):
    figure = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(figure)
    (stock_time, swap_time), (stock_state, swap_state) = figure.subplots(2, 2)
    rl_color = "#126862"
    bs_color = "#9b5a22"
    heston_color = "#4d59a8"
    stock_series = [("BS delta", bs_color), ("RL stock", rl_color)]
    swap_series = [("RL swap", rl_color)]
    if "Heston delta" in holdings:
        stock_series.append(("Heston delta", heston_color))
        swap_series.append(("Heston swap", heston_color))

    for axis, series in ((stock_time, stock_series), (swap_time, swap_series)):
        for name, color in series:
            p10, p50, p90 = bands[name].numpy()
            steps = range(len(p50))
            axis.fill_between(steps, p10, p90, color=color, alpha=0.15)
            axis.plot(steps, p50, label=name, color=color)

    for axis, title, ylabel in (
        (stock_time, "Stock hedge by time", "Shares per option"),
        (swap_time, "Variance-swap hedge by time", "Swap units per option"),
    ):
        axis.axvline(step, color="#757575", linestyle="--", linewidth=0.8)
        axis.set(title=title, xlabel="Hedge step", ylabel=ylabel)
        axis.legend(frameon=False)

    moneyness = states["S / K"][:, step]
    volatility = states["Volatility (%)"][:, step]
    for name, color in stock_series:
        stock_state.scatter(
            moneyness, holdings[name][:, step], s=10, alpha=0.25, color=color,
            label=name,
        )
    stock_state.set(
        title=f"Stock hedge at step {step}",
        xlabel="Stock price / strike",
        ylabel="Shares per option",
    )
    stock_state.legend(frameon=False)

    for name, color in swap_series:
        swap_state.scatter(
            volatility, holdings[name][:, step], s=10, alpha=0.25, color=color,
            label=name,
        )
    swap_state.set(
        title=f"Variance-swap hedge at step {step}",
        xlabel="Instantaneous volatility (%)",
        ylabel="Swap units per option",
    )
    if len(swap_series) > 1:
        swap_state.legend(frameon=False)

    for axis in figure.axes:
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Hedge quantities across test paths | P50 line and P10–P90 range")
    figure.savefig(path, dpi=160)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Run folder under models/rl_hedge"
    )
    parser.add_argument(
        "--test-market", type=Path, help="Override the matching test market .pt file"
    )
    parser.add_argument(
        "--paths", type=int, default=3000,
        help="Number of test paths to sample (default: 3000)",
    )
    parser.add_argument(
        "--step", type=int, help="Snapshot step, starting at zero (default: middle step)"
    )
    parser.add_argument(
        "--with-heston", action="store_true", help="Include Heston delta and swap", default=True,
    )
    parser.add_argument("--workers", type=int, default=4, help="Heston CPU workers")
    args = parser.parse_args()
    if args.paths < 1:
        parser.error("--paths must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")

    checkpoint = torch.load(f"models/rl_hedge/{args.checkpoint}/best.pt", map_location="cpu", weights_only=True)
    swap_notional = checkpoint.get("swap_notional")
    if swap_notional is None:
        config_path = REPO_ROOT / "hedging/configs/RL_hedge.yaml"
        config = load_yaml(config_path)
        swap_notional = config["market"]["swap_notation_price"]

    test_path = args.test_market
    if test_path is None:
        train_config = checkpoint.get("train_config", {})
        data_dir = train_config.get("data_dir")
        if data_dir is None:
            data_dir = load_yaml(REPO_ROOT / "hedging/configs/RL_hedge.yaml")["data_dir"]
        filename = f"market_{checkpoint['data_id']}.pt"
        test_path = REPO_ROOT / Path(data_dir).expanduser() / "test" / filename
    if not test_path.is_file():
        parser.error(f"Test market not found at {test_path}. Use --test-market to specify its path.")

    market = sample_market(load_market(test_path, split="test"), args.paths, seed=42)
    n_paths, n_prices = market["stock"].shape
    n_steps = n_prices - 1
    if n_paths == 0 or n_steps < 1:
        parser.error("The test market needs at least one path and two price observations.")
    step = n_steps // 2 if args.step is None else args.step
    if not 0 <= step < n_steps:
        parser.error(f"--step must be between 0 and {n_steps - 1}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    positions = predict_holdings(
        market, checkpoint, device, swap_notional=swap_notional,
    ).cpu()
    holdings = {
        "RL stock": positions[..., 0],
        "BS delta": bs_positions(market),
        "RL swap": positions[..., 1] * swap_notional,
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

    print(f"Checkpoint {args.checkpoint} | {n_paths:,} test paths | {n_steps} hedge steps")
    print_summary(bands, step)
    print_market_groups(states, holdings, step)
    if args.with_heston:
        print_performance(market, holdings, checkpoint)

    suffix = "_with_heston" if args.with_heston else ""
    file_name = args.checkpoint.with_name(
        f"{args.checkpoint.stem}_hedge_quantities_step_{step:02d}{suffix}.png"
    )
    save_path = REPO_ROOT / Path("diagnose_graph")
    save_plot(bands, states, holdings, step, save_path / file_name)
    print(f"Saved {file_name}")


if __name__ == "__main__":
    main()
