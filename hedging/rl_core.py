"""RL policy, market environment, and batch training and evaluation."""

from collections.abc import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from functions.pnl import expected_shortfall

OBJECTIVE_LOSS_KEY = "Objective loss"
INITIAL_PRICE_RATIO = "initial_price_ratio"
INITIAL_SQRT_PRICE_RATIO = "initial_sqrt_price_ratio"
PATHWISE_SWAP_SCALES = (INITIAL_PRICE_RATIO, INITIAL_SQRT_PRICE_RATIO)


def swap_report_multiplier(swap_notional: float | str) -> float:
    """Pathwise-mode holdings are already in notional-1 units."""
    return 1.0 if swap_notional in PATHWISE_SWAP_SCALES else float(swap_notional)


def _objective_loss(es, mean_loss, mean_loss_weight):
    if not 0.0 <= mean_loss_weight <= 1.0:
        raise ValueError("mean_loss_weight must be between 0 and 1")
    return (1.0 - mean_loss_weight) * es + mean_loss_weight * mean_loss


class HedgeEnv:
    """
    필요한 변수들(주가, 누적분산 등)과 연산 수행하는 Environment
    """

    def __init__(self, stock_cost_rate: float, swap_cost_rate: float):
        self.stock_cost_rate = stock_cost_rate
        self.swap_cost_rate = swap_cost_rate

    def reset(self, features, prices, payoff, swap_unit_scale=None):
        self.features = features
        self.prices = prices
        self.payoff = payoff
        self.swap_unit_scale = swap_unit_scale
        self.cost_per_unit = prices.abs() * prices.new_tensor(
            (self.stock_cost_rate, self.swap_cost_rate)
        )

        self.t = 0
        self.holdings = torch.zeros_like(prices[:, 0])
        return features[:, 0], self.holdings

    def executed_holdings(self, actions):
        """Convert a batch of policy outputs to the units of self.prices."""
        if self.swap_unit_scale is None:
            return actions
        return torch.stack(
            (actions[:, 0], actions[:, 1] * self.swap_unit_scale), dim=-1
        )

    def step(self, action):
        self.t += 1
        if self.t >= self.prices.shape[1]:
            raise RuntimeError("Episode has finished. Call reset().")

        price_change = self.prices[:, self.t] - self.prices[:, self.t - 1]
        hedge_gain = (self.executed_holdings(action) * price_change).sum(dim=-1)
        holding_change = self.executed_holdings(action - self.holdings)
        cost = (holding_change.abs() * self.cost_per_unit[:, self.t - 1]).sum(dim=-1)

        self.holdings = action
        done = self.t == self.prices.shape[1] - 1

        if done:
            # 주식은 만기에 청산하고 스왑은 마지막 가격 변화로 정산합니다.
            cost = cost + self.holdings[:, 0].abs() * self.cost_per_unit[:, self.t, 0]
            reward = hedge_gain - cost - self.payoff
            next_observation = None
        else:
            reward = hedge_gain - cost
            next_observation = (self.features[:, self.t], self.holdings)

        return next_observation, reward, done, cost


class ResBlock(nn.Module):
    """
    입력 값들의 특징을 뽑아주는 Block
    """

    def __init__(self, hidden_dim, drop_rate):
        super().__init__()

        self.LN = nn.LayerNorm(hidden_dim)
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.activation_fn = nn.LeakyReLU()
        self.dropout = nn.Dropout(drop_rate) if drop_rate is not None else None

    def forward(self, x):
        output = self.activation_fn(self.linear(self.LN(x)))
        if self.dropout is not None:
            output = self.dropout(output)
        return x + output


class FFNNBlock(nn.Module):
    """
    벡터로 변환된 입력 특징들을 각 output에 따른 특징으로 변환하는 Block
    """

    def __init__(self, hidden_dim, head_dim=None):
        super().__init__()
        head_dim = head_dim if head_dim is not None else hidden_dim * 4

        self.LN = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, head_dim)
        self.act_fn = nn.LeakyReLU()
        self.linear2 = nn.Linear(head_dim, hidden_dim)

    def forward(self, x):
        output = self.linear2(self.act_fn(self.linear1(self.LN(x))))
        residual_result = x + output
        return residual_result


class Agent(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        block_num=2,
        drop_rate=0.1,
        *,
        stock_head_dim: int | None = None,
        swap_head_dim: int | None = None,
    ):
        super().__init__()

        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 2)

        self.activation_fn = nn.LeakyReLU()
        self.soft_plus = nn.Softplus()

        self.res_blocks = [ResBlock(hidden_dim, drop_rate) for _ in range(block_num)]

        # 한번에 2가지 헤지 수량 다 출력
        # self.total_haed = nn.Sequential(nn.Linear(hidden_dim, 2), self.soft_plus)

        # 2가지 헤지 수량 신경망 분리
        self.stock_head = nn.Sequential(
            FFNNBlock(hidden_dim, head_dim=stock_head_dim),
            nn.Linear(hidden_dim, 1),
            self.soft_plus,
        )
        self.swap_head = nn.Sequential(
            FFNNBlock(hidden_dim, head_dim=swap_head_dim),
            nn.Linear(hidden_dim, 1),
            self.soft_plus,
        )

        self.mlp_block = nn.Sequential(
            self.linear1,
            self.activation_fn,
            *self.res_blocks,
        )

    def forward(self, market_features, holdings):
        """
        새로운 Hedge 수량 (주식 수량, swap 수량) 반환
        """

        inputs = torch.cat((market_features, holdings), dim=-1)  # [B, 6]
        mlp_output = self.mlp_block(inputs)

        # total_output = self.total_haed(mlp_output)      # hedge자산 2개의 수량 한번에 출력

        stock_quantity = self.stock_head(mlp_output)
        swap_quantity = self.swap_head(mlp_output)
        total_output = torch.cat((stock_quantity, swap_quantity), dim=-1)

        return total_output  # [B, 2]


def build_dataset(market: dict, swap_notional: float | str = 1) -> TensorDataset:
    """
    market data를 받아서 한 경로에 대한
    (행사가 대비 현재가격 비율, 표준편차, swap가격, 잔여기간)과
    가격, 만기 지급액 반환

    returns:
        TensorDataset:
            - features: (t+1, 4) 행렬 (가격/행사가, std, swap_price, 남은 기간)
            - prices: (t+1, 2) 행렬 (주식 가격, swap 가격)
            - payoff: (1,1) 텐서  (경로의 만기 지급액)
            - swap_unit_scale: 경로별 배율 모드에서만 반환하는 초기 배율
    """

    stock = market["stock"].float()
    swap = market["variance_swap"].float()
    swap_unit_scale = None
    if swap_notional in PATHWISE_SWAP_SCALES:
        initial_swap = swap[:, 0]
        denominator = (
            initial_swap.sqrt()
            if swap_notional == INITIAL_SQRT_PRICE_RATIO
            else initial_swap
        )
        swap_unit_scale = stock[:, 0] / denominator
        valid_scale = (initial_swap > 0) & initial_swap.isfinite()
        valid_scale = valid_scale & (swap_unit_scale > 0) & swap_unit_scale.isfinite()
        if not valid_scale.all():
            raise ValueError(
                f"{swap_notional} requires positive finite initial prices and ratios."
            )
    else:
        swap = swap * swap_notional
    strike = market["metadata"]["config"]["market"]["K"]

    spot = stock[:, :-1]
    root_v = market["variance"][:, :-1].float().clamp_min(0).sqrt_()
    remaining_years = market["time_to_maturity"][:-1].float().expand_as(spot)

    # features [경로 수, 거래 구간 수, 4], prices [경로 수, 가격 시점 수, 2]
    features = torch.stack(
        ((spot / strike), root_v, swap[:, :-1], remaining_years), dim=-1
    )
    prices = torch.stack((stock, swap), dim=-1)
    tensors = (features, prices, market["payoff"].float())
    if swap_unit_scale is not None:
        return TensorDataset(*tensors, swap_unit_scale)
    return TensorDataset(*tensors)


def rollout(env, policy, batch):
    """
    policy가 뽑은 action(Hedge 수량)에 따라 batch화 된 Episode진행하여 경로별 손익과 거래비용 반환
    """
    obs = env.reset(*batch)
    rewards, costs = [], []

    while True:
        action = policy(*obs)
        obs, reward, done, trade_cost = env.step(action)
        rewards.append(reward)
        costs.append(trade_cost)
        if done:
            break

    # 시간 축만 합산합니다. 결과는 경로별 순손익과 비용입니다.
    return torch.stack(rewards).sum(dim=0), torch.stack(costs).sum(dim=0)


def train(
    env,
    policy: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device,
    es_level: float,
    *,
    mean_loss_weight: float = 0.0,
    scheduler=None,
    update_offset: int = 0,
    on_log_step: Callable[[int, float], None] | None = None,
) -> float:
    """Train for one epoch and report the objective loss used for each update."""
    policy.train()
    batch_losses = []

    for batch_index, batch in enumerate(
        tqdm(loader, desc="Iteraion", position=1, leave=False), start=1
    ):
        batch = [tensor.to(device) for tensor in batch]
        optimizer.zero_grad()

        initial_stock_prices = batch[1][:, 0, 0]
        rewards, costs = rollout(env, policy, batch)
        path_losses = -rewards / initial_stock_prices

        # Mean Loss와 ES Loss의 비율 지정 (mean_loss_weight=0 이면 ES만 사용)
        batch_es = expected_shortfall(path_losses, es_level)
        loss = _objective_loss(batch_es, path_losses.mean(), mean_loss_weight)
        batch_losses.append(loss.detach())

        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        update = update_offset + batch_index
        if update % 200 == 0:
            batch_es_value = batch_es.item()
            batch_loss_value = loss.item()
            tqdm.write(
                f"step {update:,}:\n Train |\n"
                f"ES{es_level * 100:g} = {batch_es_value:.4%}|\t"
                f"TrainLoss (ratio per S0) = {batch_loss_value:.4%} | Cost = {costs.mean().item():.4f}"
            )
            if on_log_step is not None:
                on_log_step(update, batch_loss_value)

    return torch.stack(batch_losses).mean().item()


def _pnl_with_hedges_removed(actions, prices, unit_cost, full_pnl, no_hedge_pnl):
    """Path P&L without stock, without swap, and without either hedge."""
    position_change = actions.diff(dim=1, prepend=torch.zeros_like(actions[:, :1]))
    gains = (actions * prices.diff(dim=1)).sum(dim=1)
    fees = (position_change.abs() * unit_cost[:, :-1]).sum(dim=1)
    # HedgeEnv sells the stock at maturity and settles the swap through its last price change.
    fees[:, 0] += actions[:, -1, 0].abs() * unit_cost[:, -1, 0]
    # Keep the other asset's recorded positions, including later hedge steps.
    pnl_without_one = full_pnl[:, None] - (gains - fees)
    return torch.column_stack((pnl_without_one, no_hedge_pnl))


def evaluate(
    env,
    policy: nn.Module,
    loader: DataLoader,
    device,
    premium: float,
    es_level: float,
    *,
    mean_loss_weight: float = 0.0,
    holding_batches: list[torch.Tensor] | None = None,
    hedge_effect: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    전체 평가 경로에서 프리미엄을 포함한 만기 순손익과 평균 거래비용을 집계합니다.
    hedge_effect를 전달하면 각 헤지를 제외했을 때의 ES와 목적함수 손실을 기록합니다.
    """

    was_training = policy.training
    policy.eval()

    pnl_batches, cost_batches, pnl_with_hedges_removed = [], [], []
    paths_to_record = 2048 if holding_batches is not None else 0
    recorded_actions = []

    def record_action(*observation):
        action = policy(*observation)
        executed = env.executed_holdings(action)
        recorded_actions.append(
            executed if hedge_effect is not None else executed[:paths_to_record]
        )
        return action

    with torch.no_grad():
        for batch in loader:
            batch = [tensor.to(device) for tensor in batch]
            capture_actions = paths_to_record > 0 or hedge_effect is not None
            acting_policy = record_action if capture_actions else policy
            rewards, costs = rollout(env, acting_policy, batch)

            # rewards에는 거래비용과 옵션 지급액이 이미 반영되어 있음
            batch_pnl = rewards + premium
            pnl_batches.append(batch_pnl.cpu())
            cost_batches.append(costs.cpu())

            if capture_actions:
                actions = torch.stack(recorded_actions, dim=1)
                recorded_actions.clear()
                if holding_batches is not None and paths_to_record:
                    sampled = actions[:paths_to_record].cpu()
                    holding_batches.append(sampled)
                    paths_to_record -= len(sampled)
                if hedge_effect is not None:
                    alternative_pnl = _pnl_with_hedges_removed(
                        actions,
                        batch[1],
                        env.cost_per_unit,
                        batch_pnl,
                        premium - batch[2],
                    )
                    pnl_with_hedges_removed.append(alternative_pnl.cpu())

    policy.train(was_training)

    net_pnl = torch.cat(pnl_batches)
    total_costs = torch.cat(cost_batches)

    mean_pnl = net_pnl.mean()
    es = expected_shortfall(-net_pnl, es_level)
    loss_es = es.item()
    objective_loss = _objective_loss(es, -mean_pnl, mean_loss_weight).item()

    if hedge_effect is not None:
        alternative_losses = -torch.cat(pnl_with_hedges_removed)
        alternative_es = expected_shortfall(alternative_losses, es_level)
        without_stock, without_swap, without_both = alternative_es.tolist()
        alternative_loss = _objective_loss(
            alternative_es,
            alternative_losses.mean(dim=0),
            mean_loss_weight,
        )
        loss_without_stock, loss_without_swap, loss_without_both = (
            alternative_loss.tolist()
        )
        hedge_effect.update(
            es_with_both=loss_es,
            es_without_stock=without_stock,
            es_without_swap=without_swap,
            es_without_both=without_both,
            stock_es_reduction=without_stock - loss_es,
            swap_es_reduction=without_swap - loss_es,
            combined_es_reduction=without_both - loss_es,
            loss_with_both=objective_loss,
            loss_without_stock=loss_without_stock,
            loss_without_swap=loss_without_swap,
            loss_without_both=loss_without_both,
            stock_loss_reduction=loss_without_stock - objective_loss,
            swap_loss_reduction=loss_without_swap - objective_loss,
        )

    return {
        OBJECTIVE_LOSS_KEY: objective_loss,
        "Mean P&L": mean_pnl.item(),
        "P&L std": net_pnl.std(unbiased=False).item(),
        f"Loss ES{es_level * 100:g}": loss_es,
        "Mean cost": total_costs.mean().item(),
    }
