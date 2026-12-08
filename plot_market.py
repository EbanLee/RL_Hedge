"""Plot Heston market paths saved by make_market.heston on a shared time axis."""

from argparse import ArgumentParser
from pathlib import Path

import torch
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from functions.data_loader import get_market_mode, sample_market, validate_market


def save_market_plot(market: dict, output: Path, *, mode: str) -> None:
    metadata = market["metadata"]
    config = metadata["config"]["market"]
    tau = market["time_to_maturity"].double()
    days = ((tau[0] - tau) * config["days_per_year"]).numpy()
    path_count = len(market["stock"])

    figure = Figure(figsize=(10.5, 9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(nrows=4, sharex=True)
    panels = (
        ("stock", r"Stock price $S_t$"),
        ("variance", r"Instantaneous variance $V_t$"),
        ("integrated_variance", r"Integrated variance $I_t$"),
        ("variance_swap", r"Variance swap price $A_t$"),
    )
    colors = colormaps["tab20"].colors
    path_colors = [*colors[::2], *colors[1::2]]
    for axis, (key, label) in zip(axes, panels):
        axis.set_prop_cycle(color=path_colors)
        axis.plot(days, market[key].numpy().T, linewidth=1.4, alpha=0.85)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)

    stock_lines = list(axes[0].lines)
    strike = config["K"]
    strike_line = axes[0].axhline(strike, color="0.35", ls="--", lw=1.1)
    if path_count <= 10:
        path_indices = market.get("path_indices", range(path_count))
        labels = [f"Path {int(index):,}" for index in path_indices]
        axes[0].legend(
            [*stock_lines, strike_line],
            [*labels, f"Strike {strike:g}"],
            ncol=min(4, path_count + 1),
            fontsize=8,
            loc="best",
        )
    else:
        axes[0].legend([strike_line], [f"Strike {strike:g}"], fontsize=8)

    axes[-1].set_xlabel("Days since inception")
    axes[-1].set_xlim(0, float(days[-1]))
    figure.suptitle(
        f"Heston market paths | {mode} | {metadata['split']} | {path_count:,} paths"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("market_file", type=Path, help="Generated train/test market .pt file")
    parser.add_argument(
        "--paths", type=int, default=10, help="Number of paths to draw (default: 10)"
    )
    parser.add_argument(
        "--seed", type=int, default=1997, help="Path sampling seed (default: 1997)"
    )
    parser.add_argument(
        "--output", type=Path, help="Output image path (default: under market_graph/)"
    )
    args = parser.parse_args()

    if args.paths < 1:
        parser.error("--paths must be positive")
    if not args.market_file.is_file():
        parser.error(f"Market file not found: {args.market_file}")

    # Current market files are torch.save archives. Map them on CPU, then
    # validate and plot the selected paths only.
    full_market = torch.load(
        args.market_file, map_location="cpu", weights_only=True, mmap=True
    )
    market = sample_market(full_market, args.paths, args.seed)
    validate_market(market)
    metadata = market["metadata"]
    output = args.output or Path("market_graph") / (
        f"market_{metadata['run_id']}_{metadata['split']}_paths.png"
    )
    save_market_plot(market, output, mode=get_market_mode(market, args.market_file))
    print(f"Saved {len(market['stock']):,} paths to {output}")


if __name__ == "__main__":
    main()
