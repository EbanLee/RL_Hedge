from pathlib import Path
import torch

MARKET_MODES = ("fixed", "random")


def get_market_mode(market, data_path):
    """Read the generation mode, falling back to the standard dataset layout."""
    mode = market["metadata"].get("config", {}).get("heston", {}).get("mode")
    if mode in MARKET_MODES:
        return mode

    folder = Path(data_path).parent.parent.name
    return folder if folder in MARKET_MODES else "unknown"


def load_market(data_path, split="train"):
    data_path = Path(data_path)
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    data = torch.load(
        data_path,
        map_location="cpu",
        weights_only=True,
    )

    # 저장된 데이터가 올바른 실험에 속하는지 확인
    metadata = data["metadata"]
    if metadata["run_id"] not in data_path.stem:
        raise ValueError("run_id mismatch")

    if metadata["split"] != split:
        raise ValueError("split mismatch")

    # 시장 데이터의 기본 구조 검증
    S = data["stock"]
    V = data["variance"]
    A = data["variance_swap"]
    I = data["integrated_variance"]
    payoff = data["payoff"]

    if not (S.shape == V.shape == A.shape == I.shape):
        raise ValueError("Market path shapes do not match")

    if payoff.shape != (S.shape[0],):
        raise ValueError("Invalid payoff shape")

    if data["time_to_maturity"].shape != (S.shape[1],):
        raise ValueError("Invalid maturity shape")

    return data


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
