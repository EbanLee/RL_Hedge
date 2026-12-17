import math
from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch
from yaml import YAMLError

from functions.data_loader import (
    MARKET_MODES,
    load_market,
    market_premium,
    sample_market,
)
from functions.pnl import compute_pnl, summarize_pnl, validate_es_level
from hedging.baselines import bs_positions, no_hedge, no_trade_band_hedge
from hedging.variance_hedge import fit_swap_weights, swap_basis_gains, swap_features
from utils.file_utils import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "hedging" / "configs" / "evaluate.yaml"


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
        for suffix, positions in positions_with_bands(
            target, args.band_widths, args.band_rule
        ):
            yield policy, f"{policy}{suffix}", positions


def format_metrics(amounts, premium, width):
    columns = []
    for amount in amounts:
        percent = f"{amount / premium:.2%}" if premium > 0 else "N/A"
        value = f"{amount:>10.6f} ({percent})"
        columns.append(f"{value:<{width}}")
    return "  ".join(columns)


def evaluation_fee_rates(stock_rates, swap_rates):
    for stock_rate in stock_rates:
        yield stock_rate, swap_rates if swap_rates is not None else (stock_rate,)


def _checkpoint_path(run_folder):
    models_dir = REPO_ROOT / "models" / "rl_hedge"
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


def _restore_rl_policy(weights, device):
    from torch import nn
    from hedging.rl_core import Agent, ResBlock

    if "swap_action_scale" in weights:
        raise ValueError(
            "This checkpoint requires swap_action_scale support in the RL agent."
        )
    hidden_dim, input_dim = weights["linear1.weight"].shape
    split_head = "mlp_block.0.weight" in weights
    prefix = "mlp_block." if split_head else "net."
    block_num = sum(
        name.startswith(prefix) and name.endswith(".LN.weight") for name in weights
    )

    if split_head:
        policy = Agent(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            block_num=block_num,
            stock_head_dim=weights["stock_head.0.linear1.weight"].shape[0],
            swap_head_dim=weights["swap_head.0.linear1.weight"].shape[0],
        )
        policy.load_state_dict(weights)
        return policy.to(device).eval()

    blocks = [ResBlock(hidden_dim, drop_rate=None) for _ in range(block_num)]
    net = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LeakyReLU(),
        *blocks,
        nn.Linear(hidden_dim, 2),
        nn.Softplus(),
    )
    net.load_state_dict(
        {
            name.removeprefix(prefix): value
            for name, value in weights.items()
            if name.startswith(prefix)
        }
    )
    net.to(device).eval()
    return lambda features, holdings: net(torch.cat((features, holdings), dim=-1))


@torch.inference_mode()
def load_rl_positions(market, run_folder, band=None, rule="edge"):
    from hedging.rl_core import (
        PATHWISE_SWAP_SCALES,
        HedgeEnv,
        build_dataset,
        rollout,
        swap_report_multiplier,
    )

    path = _checkpoint_path(run_folder)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    swap_notional = checkpoint.get("swap_notional")
    if swap_notional is None:
        market_config = checkpoint.get("train_config", {}).get("market", {})
        swap_notional = market_config.get("swap_notation_price")
    if swap_notional is None:
        config = load_yaml(REPO_ROOT / "hedging/configs/RL_hedge.yaml")
        swap_notional = config["market"]["swap_notation_price"]
        if swap_notional in PATHWISE_SWAP_SCALES:
            raise ValueError(
                "Set swap_notation_price to this checkpoint's original numeric scale."
            )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = _restore_rl_policy(checkpoint["policy_state_dict"], device)
    env = HedgeEnv(checkpoint["stock_cost_rate"], checkpoint["swap_cost_rate"])
    tensors = build_dataset(market, swap_notional).tensors
    holdings = []

    def record_action(features, previous_holdings):
        action = policy(features, previous_holdings)

        if band is not None:
            scale = env.swap_unit_scale
            if scale is None:
                scale = abs(swap_report_multiplier(swap_notional)) or math.inf

            widths = torch.empty_like(action)
            widths[:, 0] = band[0]
            widths[:, 1] = band[1] / scale

            edge = previous_holdings.clamp(min=action - widths, max=action + widths)
            action = (
                torch.where(edge != previous_holdings, action, previous_holdings)
                if rule == "reset"
                else edge
            )

        holdings.append(env.executed_holdings(action))
        return action

    chunks = []
    for batch in zip(*(tensor.split(4096) for tensor in tensors), strict=True):
        rollout(env, record_action, [tensor.to(device) for tensor in batch])
        chunks.append(torch.stack(holdings, dim=1).cpu())
        holdings.clear()
    positions = torch.cat(chunks)
    return positions[..., 0], positions[..., 1] * swap_report_multiplier(swap_notional)


def print_combined_comparison(
    market, train, premium, args, heston, *, rl_positions=None
):
    stocks = list(stock_candidates(market, args, heston))
    rl_swaps = {}
    for suffix, (stock, swap) in (rl_positions or {}).items():
        stock_name = f"RL stock{suffix}"
        stocks.append(("RL", stock_name, stock))
        rl_swaps[stock_name] = (f"RL swap{suffix}", swap)

    model_swaps = []
    if heston is not None:
        model_swaps = [
            (f"Heston{suffix}", positions)
            for suffix, positions in positions_with_bands(
                heston.swap,
                args.swap_band_widths,
                args.band_rule,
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
    names = (
        "Mean P&L",
        "P&L std",
        f"Loss ES{args.es_level * 100:g}",
        "Mean cost",
        "Mean stock cost",
        "Mean swap cost",
    )
    headers = "  ".join(f"{name:^{metric_width}}" for name in names)

    for stock_rate, swap_rates in evaluation_fee_rates(
        args.cost_rates, args.swap_cost_rates
    ):
        print(
            f"{'Stock strategy':<{stock_width}} {'Swap strategy':<{swap_width}} {'Stock fee':>10} "
            f"{'Swap fee':>10}  {headers}".rstrip()
        )
        for policy, name, positions in stocks:
            stock_pnl = compute_pnl(
                stock_prices,
                positions,
                market["payoff"],
                premium=premium,
                cost_rate=stock_rate,
            )
            net_stock = stock_pnl["net_pnl"]
            stock_cost = stock_pnl["transaction_cost"]

            if policy == "RL":
                swaps = [rl_swaps[name]]
            else:
                base_name = "No Hedge" if policy == "No stock" else name
                amounts = (
                    *summarize_pnl(net_stock, stock_cost, es_level=args.es_level),
                    stock_cost.mean().item(),
                    0.0,
                )
                print(
                    f"{base_name:<{stock_width}} {'None':<{swap_width}} "
                    f"{stock_rate:>10.3%} {'-':>10}  "
                    f"{format_metrics(amounts, premium, metric_width)}".rstrip()
                )
                # MinVar stock sizing already projects unhedged variance risk onto stock.
                swaps = [] if policy == "Heston MinVar" else list(model_swaps)

            if name in train_positions:
                train_stock = compute_pnl(
                    train["stock"],
                    train_positions[name],
                    train["payoff"],
                    premium=premium,
                    cost_rate=stock_rate,
                )
                for swap_name, columns in (("OLS constant", 1), ("OLS dynamic", 4)):
                    weights = fit_swap_weights(
                        train_gains[:, :columns], train_stock["net_pnl"]
                    )
                    swaps.append(
                        (
                            swap_name,
                            test_features[..., :columns] @ weights.to(test_features),
                        )
                    )

            for swap_name, swap_positions in swaps:
                for swap_rate in swap_rates:
                    swap_pnl = compute_pnl(
                        swap_prices,
                        swap_positions,
                        swap_payoff,
                        cost_rate=swap_rate,
                        charge_closing_cost=False,
                    )
                    swap_cost = swap_pnl["transaction_cost"]
                    net_pnl = net_stock + swap_pnl["net_pnl"]
                    amounts = (
                        *summarize_pnl(
                            net_pnl, stock_cost + swap_cost, es_level=args.es_level
                        ),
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


def load_evaluation_settings(path: Path) -> dict:
    settings = read_config(DEFAULT_CONFIG)
    if path.resolve() != DEFAULT_CONFIG:
        overrides = read_config(path)
        unknown = overrides.keys() - settings.keys()
        if unknown:
            raise ValueError(
                f"Unknown settings in {path}: {', '.join(sorted(map(str, unknown)))}"
            )
        settings.update(overrides)
    return settings


def _validate_nonnegative_list(name, values, *, allow_empty=False):
    if not isinstance(values, list) or any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in values
    ):
        raise ValueError(f"{name} must be a list of finite nonnegative numbers")
    if not allow_empty and not values:
        raise ValueError(f"{name} must contain at least one rate")


def validate_evaluation_terms(premium, cost_rates, swap_cost_rates):
    if premium is not None and (
        type(premium) not in (int, float) or not math.isfinite(premium)
    ):
        raise ValueError("premium must be a finite number or null")
    _validate_nonnegative_list("cost_rates", cost_rates)
    if swap_cost_rates is not None:
        _validate_nonnegative_list("swap_cost_rates", swap_cost_rates)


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
    if args.max_paths is not None and (
        type(args.max_paths) is not int or args.max_paths < 1
    ):
        raise ValueError("max_paths must be a positive integer or null")
    if type(args.sample_seed) is not int:
        raise ValueError("sample_seed must be an integer")
    validate_es_level(args.es_level)
    validate_evaluation_terms(args.premium, args.cost_rates, args.swap_cost_rates)
    for name in ("band_widths", "swap_band_widths"):
        _validate_nonnegative_list(name, getattr(args, name), allow_empty=True)
    if args.swap_cost_rates is not None and not (
        args.with_heston or args.with_variance or getattr(args, "checkpoint", None)
    ):
        raise ValueError("swap_cost_rates requires Heston, OLS, or --checkpoint")


def load_evaluation_args() -> Namespace:
    parser = ArgumentParser(
        description="Compare stock and variance hedges on one Heston run."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML overrides for hedging/configs/evaluate.yaml.",
    )
    parser.add_argument(
        "--all-paths",
        action="store_true",
        help="Evaluate every path in the selected split.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Include an RL run under models/rl_hedge (e.g. fixed/my_run).",
    )
    cli = parser.parse_args()

    try:
        settings = load_evaluation_settings(cli.config)
        if cli.all_paths:
            settings["max_paths"] = None
        args = Namespace(**settings, checkpoint=cli.checkpoint)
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
    if args.split == "test" and args.with_variance:
        train = load_market(args.data_dir / "train" / filename, split="train")
    premium = market_premium(
        market,
        data_path,
        args.premium,
        train_market=train if args.with_variance else None,
    )
    market = sample_market(market, args.max_paths, args.sample_seed)

    stock = market["stock"]
    payoff = market["payoff"]
    strike = market["metadata"]["config"]["market"]["K"]

    print(f"Run {args.run_id} | {args.split} | {len(stock):,} paths | K={strike:g}")
    print(f"Premium per option {premium:.6f}")
    rl_positions = None
    if args.checkpoint is not None:
        try:
            rl_positions = {"": load_rl_positions(market, args.checkpoint)}
            band = (0.05, 20.0)
            rules = ("edge", "reset") if args.band_rule == "both" else (args.band_rule,)

            for rule in rules:
                rl_positions[f" {rule}"] = load_rl_positions(
                    market, args.checkpoint, band=band, rule=rule
                )
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error
        print(f"RL model {args.checkpoint}")

    if (
        rl_positions is not None
        or args.with_heston
        or args.with_variance
        or args.band_rule != "edge"
    ):
        print(
            "Fees use asset trade value. Percentages in parentheses use the option premium."
        )
        if args.with_variance:
            print(
                f"OLS swap quantities fitted on {len(train['stock']):,} training paths."
            )
        heston = None
        if args.with_heston:
            from hedging.heston_hedge import heston_holdings

            print(
                f"Computing Heston model holdings with up to {args.workers} CPU processes.",
                flush=True,
            )
            heston = heston_holdings(market, workers=args.workers)
        print_combined_comparison(
            market, train, premium, args, heston, rl_positions=rl_positions
        )
        return

    print(
        "Cost Rate uses stock trade value. Percentages in parentheses use the option premium."
    )
    if premium <= 0:
        print("Premium-based percentages require a positive premium.")
    delta = bs_positions(market)
    positions_by_strategy = {
        "No Hedge": no_hedge(stock),
        "BS Delta Hedge": delta,
    }
    for width in args.band_widths:
        positions_by_strategy[f"No-trade Band ({width})"] = no_trade_band_hedge(
            delta,
            band_width=width,
        )
    strategy_width = max(16, max(map(len, positions_by_strategy)))
    metric_width = 21
    metric_names = (
        "Mean P&L",
        "P&L std",
        f"Loss ES{args.es_level * 100:g}",
        "Mean cost",
    )
    metric_headers = "  ".join(f"{label:^{metric_width}}" for label in metric_names)
    print(
        f"{'Strategy':<{strategy_width}} {'Cost Rate':>10}  {metric_headers}".rstrip()
    )
    for cost_rate in args.cost_rates:
        for name, positions in positions_by_strategy.items():
            pnl = compute_pnl(
                stock, positions, payoff, premium=premium, cost_rate=cost_rate
            )
            amounts = summarize_pnl(
                pnl["net_pnl"],
                pnl["transaction_cost"],
                es_level=args.es_level,
            )
            metrics = format_metrics(amounts, premium, metric_width)
            print(f"{name:<{strategy_width}} {cost_rate:>10.2%}  {metrics}".rstrip())
        print("\n\n")


if __name__ == "__main__":
    main()
