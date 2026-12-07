import math

import torch


def validate_es_level(es_level: float) -> None:
    if type(es_level) not in (int, float) or not 0 <= es_level < 1:
        raise ValueError("ES level must be a number in [0, 1)")


def expected_shortfall(losses: torch.Tensor, es_level: float = 0.95) -> torch.Tensor:
    """Average the worst tail along the path axis, including fractional mass."""
    validate_es_level(es_level)
    if losses.ndim == 0 or losses.shape[0] == 0:
        raise ValueError("Expected shortfall requires at least one path")

    path_count = losses.shape[0]
    tail_mass = path_count - es_level * path_count
    tail_count = math.ceil(tail_mass)
    tail_losses = losses.topk(tail_count, dim=0).values
    last_weight = tail_mass - (tail_count - 1)
    return (tail_losses[:-1].sum(dim=0) + last_weight * tail_losses[-1]) / tail_mass


def compute_pnl(
    stock: torch.Tensor,
    positions: torch.Tensor,
    payoff: torch.Tensor,
    *,
    premium: float = 0.0,
    cost_rate: float = 0.0,
    charge_closing_cost: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Hedge 자산 수익과 거래비용을 고려하여 전체 PnL 계산.

    Args:
        stock: Hedge 자산의 가격
        positions: Hedge 자산의 보유량
        payoff: 만기에 지급할 금액
        premium: 옵션 판매한 금액 (수익)
        cost_rate: 거래 수수료 비율
        charge_closing_cost: 만기 보유분의 청산 비용 차감 여부

    Returns:
        다음 dict 반환:
            - hedge_gain: hedge 자산의 총 수익
            - transaction_cost: 총 거래비용
            - net_pnl: 총 수익 (옵션 판매 비용 - 만기 지급 금액 + Hedge 수익 - 총 거래비용)
    """
    if stock.ndim != 2 or stock.shape[0] == 0 or stock.shape[1] < 2:
        raise ValueError("stock must have at least one path and two prices per path")
    trade_prices = stock[:, :-1]
    if positions.shape != trade_prices.shape:
        raise ValueError("positions must have one holding per path and price interval")
    if payoff.shape != (stock.shape[0],):
        raise ValueError("payoff must have one value per path")
    if not math.isfinite(premium):
        raise ValueError("premium must be finite")
    if not math.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("cost_rate must be finite and nonnegative")

    price_changes = stock[:, 1:] - trade_prices  # 각 시차별 주가의 변화
    hedge_gain = (positions * price_changes).sum(
        dim=1
    )  # 내가 가진 헤지 주식의 시점별 수익의 총합

    # 시점별 헤지 자산의 포지션 변화
    position_changes = torch.cat(
        (positions[:, :1], positions[:, 1:] - positions[:, :-1]), dim=1
    )
    traded_notional = (trade_prices.abs() * position_changes.abs()).sum(
        dim=1
    )  # 각 시점별 거래대금 (가격 절댓값 * 보유량 변화 절댓값)
    if charge_closing_cost:
        traded_notional = traded_notional + stock[:, -1].abs() * positions[:, -1].abs()
    transaction_cost = cost_rate * traded_notional

    return {
        "hedge_gain": hedge_gain,
        "transaction_cost": transaction_cost,
        "net_pnl": premium - payoff + hedge_gain - transaction_cost,
    }


def summarize_pnl(
    net_pnl: torch.Tensor,
    transaction_cost: torch.Tensor,
    *,
    es_level: float = 0.95,
) -> tuple[float, float, float, float]:
    """Report mean P&L, its standard deviation, loss ES, and mean cost."""
    return (
        net_pnl.mean().item(),
        net_pnl.std(unbiased=False).item(),
        expected_shortfall(-net_pnl, es_level).item(),
        transaction_cost.mean().item(),
    )
