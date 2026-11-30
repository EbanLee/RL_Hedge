import math
from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch
from yaml import YAMLError

from hedging.baselines import bs_delta_hedge, no_hedge, no_trade_band_hedge
from functions.pnl import compute_pnl
from functions.data_loader import load_market
from hedging.variance_hedge import fit_swap_weights, swap_basis_gains, swap_features
from utils.file_utils import load_yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "hedging" / "configs" / "evaluate.yaml"


def summarize_pnl(
    net_pnl: torch.Tensor, transaction_cost: torch.Tensor
) -> tuple[float, float, float, float]:
    """Report mean P&L, its standard deviation, loss ES95, and mean cost."""
    # Weight the last observation by its share of the worst 5% of outcomes.
    tail_mass = net_pnl.numel() / 20
    tail_count = math.ceil(tail_mass)
    tail_losses = (-net_pnl).topk(tail_count).values
    last_weight = tail_mass - (tail_count - 1)
    es95 = (tail_losses[:-1].sum() + last_weight * tail_losses[-1]) / tail_mass
    return (
        net_pnl.mean().item(),
        net_pnl.std(unbiased=False).item(),
        es95.item(),
        transaction_cost.mean().item(),
    )


def bs_positions(market):
    stock = market["stock"]
    strike = market["metadata"]["config"]["market"]["K"]
    return bs_delta_hedge(
        stock, market["variance"], market["time_to_maturity"], strike=strike
    )


def positions_with_bands(target, widths, rule):
    yield "", target
    rules = ("edge", "reset") if rule == "both" else (rule,)
    for width in dict.fromkeys(widths):
        if width == 0:
            continue  # The unbanded target already represents width zero.
        for name in rules:
            yield f" {name} ({width:g})", no_trade_band_hedge(
                target, band_width=width, reset_to_delta=(name == "reset")
            )


def stock_candidates(market, args, heston=None):
    yield "No stock", "No stock", no_hedge(market["stock"])
    targets = {"BS Delta": bs_positions(market)}
    if heston is not None:
        targets["Heston Delta"] = heston.delta
        targets["Heston MinVar"] = heston.minimum_variance_delta

    for policy, target in targets.items():
        for suffix, positions in positions_with_bands(target, args.band_widths, args.band_rule):
            yield policy, f"{policy}{suffix}", positions


def sample_market(market, count, seed):
    if count is None or count >= len(market["stock"]):
        return market

    generator = torch.Generator().manual_seed(seed)
    index = torch.randperm(len(market["stock"]), generator=generator)[:count]
    path_keys = ("stock", "variance", "variance_swap", "integrated_variance", "payoff", "path_indices")
    selected = {key: market[key][index] for key in path_keys if key in market}
    if "params" in market:
        selected["params"] = {name: value[index] for name, value in market["params"].items()}
    return {**market, **selected}


def format_metrics(amounts, premium, width):
    columns = []
    for amount in amounts:
        percent = f"{amount / premium:.2%}" if premium > 0 else "N/A"
        value = f"{amount:>10.6f} ({percent})"
        columns.append(f"{value:<{width}}")
    return "  ".join(columns)


def print_combined_comparison(market, train, premium, args, heston):
    stocks = list(stock_candidates(market, args, heston))
    model_swaps = []
    if heston is not None:
        model_swaps = [
            (f"Heston{suffix}", positions)
            for suffix, positions in positions_with_bands(
                heston.swap, args.swap_band_widths, args.band_rule,
            )
        ]
    train_positions = {}
    if args.with_variance:
        train_positions = {name: pos for _, name, pos in stock_candidates(train, args)}
        train_gains = swap_basis_gains(swap_features(train), train["variance_swap"])
        test_features = swap_features(market)

    stock_prices = market["stock"]
    swap_prices = market["variance_swap"]
    swap_payoff = torch.zeros_like(market["payoff"])
    stock_width = max(20, max(len(name) for _, name, _ in stocks))
    swap_width = max(23, max((len(name) for name, _ in model_swaps), default=0))
    metric_width = 21
    names = ("Mean P&L", "P&L std", "Loss ES95", "Mean cost", "Mean stock cost", "Mean swap cost")
    headers = "  ".join(f"{name:^{metric_width}}" for name in names)

    for stock_rate in args.cost_rates:
        print(
            f"{'Stock strategy':<{stock_width}} {'Swap strategy':<{swap_width}} {'Stock fee':>10} "
            f"{'Swap fee':>10}  {headers}".rstrip()
        )
        swap_rates = args.swap_cost_rates if args.swap_cost_rates is not None else (stock_rate,)
        for policy, name, positions in stocks:
            stock_pnl = compute_pnl(
                stock_prices, positions, market["payoff"],
                premium=premium, cost_rate=stock_rate,
            )
            net_stock = stock_pnl["net_pnl"]
            stock_cost = stock_pnl["transaction_cost"]
            base_name = "No Hedge" if policy == "No stock" else name
            amounts = (*summarize_pnl(net_stock, stock_cost), stock_cost.mean().item(), 0.0)
            print(
                f"{base_name:<{stock_width}} {'None':<{swap_width}} "
                f"{stock_rate:>10.3%} {'-':>10}  "
                f"{format_metrics(amounts, premium, metric_width)}".rstrip()
            )

            # MinVar stock sizing already projects unhedged variance risk onto stock.
            swaps = [] if policy == "Heston MinVar" else list(model_swaps)
            if name in train_positions:
                train_stock = compute_pnl(
                    train["stock"], train_positions[name], train["payoff"],
                    premium=premium, cost_rate=stock_rate,
                )
                for swap_name, columns in (("OLS constant", 1), ("OLS dynamic", 4)):
                    weights = fit_swap_weights(train_gains[:, :columns], train_stock["net_pnl"])
                    swaps.append((swap_name, test_features[..., :columns] @ weights.to(test_features)))

            for swap_name, swap_positions in swaps:
                for swap_rate in swap_rates:
                    swap_pnl = compute_pnl(
                        swap_prices, swap_positions, swap_payoff,
                        cost_rate=swap_rate, charge_closing_cost=False,
                    )
                    swap_cost = swap_pnl["transaction_cost"]
                    net_pnl = net_stock + swap_pnl["net_pnl"]
                    amounts = (
                        *summarize_pnl(net_pnl, stock_cost + swap_cost),
                        stock_cost.mean().item(),
                        swap_cost.mean().item(),
                    )
                    print(
                        f"{name:<{stock_width}} {swap_name:<{swap_width}} "
                        f"{stock_rate:>10.3%} {swap_rate:>10.3%}  "
                        f"{format_metrics(amounts, premium, metric_width)}".rstrip()
                    )

            print()
        print("\n\n")


def read_config(path: Path) -> dict:
    settings = load_yaml(str(path))
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return settings


def validate_config(args: Namespace) -> None:
    for name in ("run_id", "data_dir"):
        value = getattr(args, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
    for name, choices in (
        ("split", ("train", "test")),
        ("band_rule", ("edge", "reset", "both")),
    ):
        if getattr(args, name) not in choices:
            raise ValueError(f"{name} must be one of {', '.join(choices)}")
    for name in ("with_heston", "with_variance"):
        if not isinstance(getattr(args, name), bool):
            raise ValueError(f"{name} must be true or false")
    if type(args.workers) is not int or args.workers < 1:
        raise ValueError("workers must be a positive integer")
    if args.max_paths is not None and (type(args.max_paths) is not int or args.max_paths < 1):
        raise ValueError("max_paths must be a positive integer or null")
    if type(args.sample_seed) is not int:
        raise ValueError("sample_seed must be an integer")
    if args.premium is not None and (
        type(args.premium) not in (int, float) or not math.isfinite(args.premium)
    ):
        raise ValueError("premium must be a finite number or null")
    for name in ("cost_rates", "swap_cost_rates", "band_widths", "swap_band_widths"):
        values = getattr(args, name)
        if name == "swap_cost_rates" and values is None:
            continue
        if not isinstance(values, list) or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in values
        ):
            raise ValueError(f"{name} must be a list of finite nonnegative numbers")
        if name in ("cost_rates", "swap_cost_rates") and not values:
            raise ValueError(f"{name} must contain at least one rate")
    if args.swap_cost_rates is not None and not (args.with_heston or args.with_variance):
        raise ValueError("swap_cost_rates requires Heston or OLS hedging")


def load_evaluation_args() -> Namespace:
    parser = ArgumentParser(description="Compare stock and variance hedges on one Heston run.")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="YAML overrides for hedging/configs/evaluate.yaml.",
    )
    parser.add_argument(
        "--all-paths", action="store_true",
        help="Evaluate every path in the selected split.",
    )
    cli = parser.parse_args()

    try:
        settings = read_config(DEFAULT_CONFIG)
        if cli.config.resolve() != DEFAULT_CONFIG:
            overrides = read_config(cli.config)
            unknown = overrides.keys() - settings.keys()
            if unknown:
                raise ValueError(f"Unknown settings in {cli.config}: {', '.join(sorted(map(str, unknown)))}")
            settings.update(overrides)
        if cli.all_paths:
            settings["max_paths"] = None
        args = Namespace(**settings)
        validate_config(args)
    except AttributeError as error:
        parser.error(f"Missing evaluation setting: {error.name}")
    except (OSError, TypeError, ValueError, YAMLError) as error:
        parser.error(str(error))

    args.data_dir = REPO_ROOT / args.data_dir
    return args


@torch.no_grad()
def main() -> None:
    args = load_evaluation_args()

    filename = f"market_{args.run_id}.pt"
    data_path = args.data_dir / args.split / filename
    market = load_market(data_path, split=args.split)
    train = market
    if args.split == "test" and (args.premium is None or args.with_variance):
        train = load_market(args.data_dir / "train" / filename, split="train")
    premium = args.premium if args.premium is not None else train["payoff"].mean().item()
    market = sample_market(market, args.max_paths, args.sample_seed)

    stock = market["stock"]
    payoff = market["payoff"]
    strike = market["metadata"]["config"]["market"]["K"]

    print(f"Run {args.run_id} | {args.split} | {len(stock):,} paths | K={strike:g}")
    print(f"Premium per option {premium:.6f}")
    if args.with_heston or args.with_variance or args.band_rule != "edge":
        print("Fees use asset trade value. Percentages in parentheses use the option premium.")
        if args.with_variance:
            print(f"OLS swap quantities fitted on {len(train['stock']):,} training paths.")
        heston = None
        if args.with_heston:
            from hedging.heston_hedge import heston_holdings

            print(f"Computing Heston model holdings with up to {args.workers} CPU processes.", flush=True)
            heston = heston_holdings(market, workers=args.workers)
        print_combined_comparison(market, train, premium, args, heston)
        return

    print("Cost Rate uses stock trade value. Percentages in parentheses use the option premium.")
    if premium <= 0:
        print("Premium-based percentages require a positive premium.")
    delta = bs_positions(market)
    positions_by_strategy = {
        "No Hedge": no_hedge(stock),
        "BS Delta Hedge": delta,
    }
    for width in args.band_widths:
        positions_by_strategy[f"No-trade Band ({width})"] = no_trade_band_hedge(
            delta, band_width=width,
        )
    strategy_width = max(16, max(map(len, positions_by_strategy)))
    metric_width = 21
    metric_names = ("Mean P&L", "P&L std", "Loss ES95", "Mean cost")
    metric_headers = "  ".join(f"{label:^{metric_width}}" for label in metric_names)
    print(f"{'Strategy':<{strategy_width}} {'Cost Rate':>10}  {metric_headers}".rstrip())
    for cost_rate in args.cost_rates:
        # print(f"[Cost Rate]: {cost_rate:>10.2%}")
        for name, positions in positions_by_strategy.items():
            pnl = compute_pnl(
                stock, positions, payoff, premium=premium, cost_rate=cost_rate
            )
            amounts = summarize_pnl(
                pnl["net_pnl"], pnl["transaction_cost"]
            )
            metrics = format_metrics(amounts, premium, metric_width)
            print(f"{name:<{strategy_width}} {cost_rate:>10.2%}  {metrics}".rstrip())
        print("\n\n")


if __name__ == "__main__":
    main()
