import math
from pathlib import Path
from zipfile import is_zipfile

import torch

MARKET_MODES = ("fixed", "random")


def get_market_mode(market, data_path):
    """Read the generation mode, falling back to the standard dataset layout."""
    mode = market["metadata"].get("config", {}).get("heston", {}).get("mode")
    if mode in MARKET_MODES:
        return mode

    folder = Path(data_path).parent.parent.name
    return folder if folder in MARKET_MODES else "unknown"


def common_initial_stock_price(stock: torch.Tensor) -> float | None:
    """Read S0 from validated stock paths that share the same initial price."""
    initial_prices = stock[:, 0]
    first_price = initial_prices[0]
    return first_price.item() if (initial_prices == first_price).all() else None


def _load_market_split(data_path, split, *, mmap=False):
    data_path = Path(data_path)
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    data = torch.load(
        data_path,
        map_location="cpu",
        weights_only=True,
        mmap=mmap and is_zipfile(data_path),
    )

    # 저장된 데이터가 올바른 실험에 속하는지 확인
    metadata = data["metadata"]
    if metadata["run_id"] not in data_path.stem:
        raise ValueError("run_id mismatch")

    if metadata["split"] != split:
        raise ValueError("split mismatch")

    return data


def validate_market(data):
    """Check path shapes and values before storing or using a market."""
    S = data["stock"]
    V = data["variance"]
    A = data["variance_swap"]
    I = data["integrated_variance"]
    payoff = data["payoff"]

    if S.ndim != 2 or S.shape[0] == 0 or S.shape[1] < 2:
        raise ValueError("Market needs at least one path and two price dates")
    if not (S.shape == V.shape == A.shape == I.shape):
        raise ValueError("Market path shapes do not match")

    if payoff.shape != (S.shape[0],):
        raise ValueError("Invalid payoff shape")

    time = data["time_to_maturity"]
    if time.shape != (S.shape[1],):
        raise ValueError("Invalid maturity shape")

    values = {
        name: data[name]
        for name in (
            "stock",
            "variance",
            "variance_swap",
            "integrated_variance",
            "payoff",
            "time_to_maturity",
        )
    }
    for name, parameter in data.get("params", {}).items():
        if parameter.shape != (S.shape[0],):
            raise ValueError(f"Invalid shape for Heston parameter {name}")
        values[name] = parameter

    # Check large tensors in slices to bound the size of temporary masks.
    for name, tensor in values.items():
        for chunk in tensor.split(65_536):
            if not torch.isfinite(chunk).all():
                raise ValueError(f"Market contains non-finite {name} values")
            if name == "stock" and (chunk <= 0).any():
                raise ValueError("Stock prices must be positive")
    if time[-1] < 0 or not (time[:-1] > time[1:]).all():
        raise ValueError("Time to maturity must be nonnegative and decreasing")


def load_market(data_path, split="train"):
    data = _load_market_split(data_path, split)
    validate_market(data)
    return data


def market_premium(market, data_path, override=None, *, train_market=None):
    """Use the evaluation market's training premium for every strategy."""
    metadata = market["metadata"]
    premium = override if override is not None else metadata.get("train_premium")
    if premium is None:
        if metadata["split"] == "train":
            train_market = market
        elif train_market is None:
            train_path = (
                Path(data_path).parent.parent
                / "train"
                / f"market_{metadata['run_id']}.pt"
            )
            if not train_path.is_file():
                raise FileNotFoundError(
                    f"Missing matching training market at {train_path}. "
                    "Set the evaluation premium explicitly."
                )
            train_market = _load_market_split(train_path, "train", mmap=True)
        if train_market["metadata"]["run_id"] != metadata["run_id"]:
            raise ValueError("Premium requires the matching training market")
        premium = train_market["payoff"].mean().item()
    if type(premium) not in (int, float) or not math.isfinite(premium):
        raise ValueError("Evaluation premium must be finite")
    return premium


def sample_market(market, count, seed):
    if count is None or count >= len(market["stock"]):
        return market

    generator = torch.Generator().manual_seed(seed)
    index = torch.randperm(len(market["stock"]), generator=generator)[:count]
    path_keys = (
        "stock",
        "variance",
        "variance_swap",
        "integrated_variance",
        "payoff",
        "path_indices",
    )
    selected = {key: market[key][index] for key in path_keys if key in market}
    if "params" in market:
        selected["params"] = {
            name: value[index] for name, value in market["params"].items()
        }
    return {**market, **selected}
