import math
import os
from collections.abc import Callable
from uuid import uuid4

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from tqdm import tqdm

from utils.file_utils import load_yaml
from functions.data_loader import load_market


class HedgeEnv:
    """
    필요한 변수들(주가, 누적분산 등)과 연산 수행하는 Environment
    """

    def __init__(self, stock_cost_rate: float, swap_cost_rate: float):
        self.stock_cost_rate = stock_cost_rate
        self.swap_cost_rate = swap_cost_rate

    def reset(self, features, prices, payoff):
        self.features = features
        self.prices = prices
        self.payoff = payoff
        self.cost_per_unit = prices.abs() * prices.new_tensor(
            (self.stock_cost_rate, self.swap_cost_rate)
        )

        self.t = 0
        self.holdings = torch.zeros_like(prices[:, 0])
        return features[:, 0], self.holdings

    def step(self, action):
        self.t += 1
        if self.t >= self.prices.shape[1]:
            raise RuntimeError("Episode has finished. Call reset().")

        price_change = self.prices[:, self.t] - self.prices[:, self.t - 1]
        hedge_gain = (action * price_change).sum(dim=-1)
        holding_change = action - self.holdings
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
    def __init__(self, hidden_dim, drop_rate):
        super().__init__()
    
        self.LN = nn.LayerNorm(hidden_dim)
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.activation_fn = nn.LeakyReLU()
        # self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        output = self.activation_fn(self.linear(self.LN(x)))
        # output = self.dropout(output)
        return x + output


class Agent(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, block_num=1, drop_rate=0.2):
        super().__init__()

        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, 2)

        self.activation_fn = nn.LeakyReLU()
        self.soft_plus = nn.Softplus()

        mlp_blocks = [ResBlock(hidden_dim, drop_rate) for _ in range(block_num)]

        self.net = nn.Sequential(
            self.linear1,
            self.activation_fn,
            *mlp_blocks,
            self.linear2,
            self.soft_plus,
        )

    def forward(self, market_features, holdings):
        """
        새로운 Hedge 수량 (주식 수량, swap 수량) 반환
        """
        inputs = torch.cat((market_features, holdings), dim=-1)  # [B, 6]
        output = self.net(inputs)

        return output  # [B, 2]


def build_dataset(market: dict) -> TensorDataset:
    """
    market data를 받아서 한 경로에 대한
    (행사가 대비 현재가격 비율, 표준편차, swap가격, 잔여기간)과
    가격, 만기 지급액 반환

    returns:
        TensorDataset[Tensor, Tensor, Tensor]:
            - features: (t+1, 4) 행렬 (가격/행사가, std, swap_price, 남은 기간)
            - prices: (t+1, 2) 행렬 (주식 가격, swap 가격)
            - payoff: (1,1) 텐서  (경로의 만기 지급액)
    """

    stock = market["stock"].float()
    swap = market["variance_swap"].float() * 200
    strike = market["metadata"]["config"]["market"]["K"]

    spot = stock[:, :-1]
    root_v = market["variance"][:, :-1].float().clamp_min(0).sqrt_()
    remaining_years = market["time_to_maturity"][:-1].float().expand_as(spot)

    # features [경로 수, 거래 구간 수, 4], prices [경로 수, 가격 시점 수, 2]
    features = torch.stack(
        ((spot / strike), root_v, swap[:, :-1], remaining_years), dim=-1
    )
    prices = torch.stack((stock, swap), dim=-1)
    return TensorDataset(features, prices, market["payoff"].float())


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
    update_offset: int = 0,
    on_log_step: Callable[[int, float], None] | None = None
) -> float:
    policy.train()
    tail_fraction = round(1.0 - es_level, 12)
    batch_losses = []

    for batch_index, batch in enumerate(loader):
        batch = [tensor.to(device) for tensor in batch]
        optimizer.zero_grad()

        initial_stock_prices = batch[1][:, 0, 0]
        rewards, costs = rollout(env, policy, batch)
        path_losses = -rewards / initial_stock_prices
        tail_count = math.ceil(path_losses.numel() * tail_fraction)
        loss = path_losses.topk(tail_count).values.mean()
        batch_losses.append(loss.detach())

        loss.backward()
        optimizer.step()

        update = update_offset + batch_index
        if update % 300 == 0:
            batch_es = loss.item()
            tqdm.write(
                f"step {update:,}:\n Train |\n"
                f"ES{es_level * 100:g}:\t"
                f"Loss (ratio per S0) = {loss.item():.4%} | Cost = {costs.mean().item():.4f}"
            )
            if on_log_step is not None:
                on_log_step(update, batch_es)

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
    holding_batches: list[torch.Tensor] | None = None,
    hedge_effect: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    전체 평가 경로에서 프리미엄을 포함한 만기 순손익의 평균과 표준편차, 손실 ES, 경로당 평균 거래비용을 반환합니다.
    hedge_effect를 전달하면 같은 경로에서 각 헤지를 제외했을 때의 손실 ES를 기록합니다.
    """
    
    was_training = policy.training
    policy.eval()

    pnl_batches, cost_batches, pnl_with_hedges_removed = [], [], []
    paths_to_record = 2048 if holding_batches is not None else 0
    recorded_actions = []

    def record_action(*observation):
        action = policy(*observation)
        recorded_actions.append(action if hedge_effect is not None else action[:paths_to_record])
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
                        actions, batch[1], env.cost_per_unit, batch_pnl, premium - batch[2],
                    )
                    pnl_with_hedges_removed.append(alternative_pnl.cpu())

    policy.train(was_training)

    net_pnl = torch.cat(pnl_batches)
    total_costs = torch.cat(cost_batches)

    tail_fraction = round(1.0 - es_level, 12)
    tail_count = math.ceil(net_pnl.numel() * tail_fraction)
    worst_losses = (-net_pnl).topk(tail_count).values
    loss_es = worst_losses.mean().item()

    if hedge_effect is not None:
        alternative_losses = -torch.cat(pnl_with_hedges_removed)
        alternative_es = alternative_losses.topk(tail_count, dim=0).values.mean(dim=0)
        without_stock, without_swap, without_both = alternative_es.tolist()
        hedge_effect.update(
            es_with_both=loss_es,
            es_without_stock=without_stock,
            es_without_swap=without_swap,
            es_without_both=without_both,
            stock_es_reduction=without_stock - loss_es,
            swap_es_reduction=without_swap - loss_es,
            combined_es_reduction=without_both - loss_es,
        )

    return {
        "Mean P&L": net_pnl.mean().item(),
        "P&L std": net_pnl.std(unbiased=False).item(),
        f"Loss ES{es_level * 100:g}": loss_es,
        "Mean cost": total_costs.mean().item(),
    }


def format_scores(scores: dict[str, float], initial_stock_price: float) -> str:
    return "\n".join(
        f"{name:<12} {value:>10.6f} ({value / initial_stock_price:.4%})"
        for name, value in scores.items()
    )

def _build_loaders(train_data, test_data, config, seed):
    full_train_dataset = build_dataset(train_data)
    val_size = max(1, min(10_000, len(full_train_dataset) // 10))
    train_dataset, valid_dataset = random_split(
        full_train_dataset,
        [len(full_train_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    test_dataset = build_dataset(test_data)

    torch.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    eval_batch_size = config["eval_batch_size"]
    valid_loader = DataLoader(valid_dataset, batch_size=eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False)
    return train_loader, valid_loader, test_loader


def _create_run_directory(root_dir, config, policy, env, seed):
    # 모델 저장 폴더 이름
    run_name = (
        f"Res_swap200_h{policy.linear1.out_features}_depth{config["block_num"]}_bs{config['batch_size']}_{config['data_id']}"
        f"_lr{config['lr']}_es{config['ES_level'] * 100:g}_ep{config['epoch']}_seed{seed}"
        f"_sc{env.stock_cost_rate}_swc{env.swap_cost_rate}"
        f"_{uuid4().hex[:8]}"
    )
    run_dir = os.path.join(root_dir, "models", "rl_hedge", run_name)
    os.makedirs(run_dir)
    return run_dir


def _make_checkpoint_saver(run_dir, config, policy, env, *, premium, seed, es_key):
    best_path = os.path.join(run_dir, "best.pt")    # 가장 좋은 모델 저장
    temp_path = os.path.join(run_dir, "best.tmp")   # 가장 좋은 모델 임시 파일 저장
    best_checkpoint_es = float("inf")

    def save_best_if_improved(scores, *, epoch_number, update):
        nonlocal best_checkpoint_es

        valid_es = scores[es_key]
        if not math.isfinite(valid_es) or valid_es >= best_checkpoint_es:
            return

        torch.save(
            {
                "policy_state_dict": policy.state_dict(),
                "input_dim": config["input_dim"],
                "hidden_dim": policy.linear1.out_features,
                "epoch": epoch_number,
                "update": update,
                "valid_es": valid_es,
                "valid_scores": scores,
                "data_id": config["data_id"],
                "es_level": config["ES_level"],
                "stock_cost_rate": env.stock_cost_rate,
                "swap_cost_rate": env.swap_cost_rate,
                "premium": premium,
                "train_config": {**config, "seed": seed},
            },
            temp_path,
        )
        os.replace(temp_path, best_path)
        best_checkpoint_es = valid_es

        tqdm.write(
            f"Saved best | Epoch {epoch_number} | step {update:,} | "
            f"{es_key}={valid_es:.6f}"
        )

    return best_path, save_best_if_improved


def _evaluate_with_holdings(env, policy, loader, device, premium, es_level):
    holdings = []
    hedge_effect = {}
    scores = evaluate(
        env, policy, loader, device, premium, es_level,
        holding_batches=holdings, hedge_effect=hedge_effect,
    )
    return scores, holdings, hedge_effect


def _fit_model(
    env, policy, optimizer, train_loader, valid_loader, device, *,
    config, run_dir, seed, premium, initial_stock_price,
):
    from hedging.training_report import (
        epoch_metrics,
        save_step_holdings,
        save_training_report,
        step_holding_metrics,
        validation_diagnostics,
    )

    epoch = config["epoch"]
    es_level = config["ES_level"]
    es_key = f"Loss ES{es_level * 100:g}"
    patience = config.get("early_stop_patience")
    best_path, save_best_if_improved = _make_checkpoint_saver(
        run_dir, config, policy, env, premium=premium, seed=seed, es_key=es_key,
    )

    best_valid_es = float("inf")
    best_epoch = None
    stale_epochs = 0
    history = []
    step_history = []
    validation_updates = []
    diagnostic_history = []
    updates_per_epoch = len(train_loader)

    def save_current_report():
        save_training_report(
            run_dir, history, es_level, best_epoch,
            initial_stock_price=initial_stock_price,
            update_history=validation_updates,
            diagnostic_history=diagnostic_history,
        )

    def record_diagnostics(update, holding_batches, hedge_effect):
        diagnostic_history.append({
            "update": update,
            **validation_diagnostics(torch.cat(holding_batches), hedge_effect),
        })

    def record_validation_update(update, batch_es):
        row = {
            "update": update,
            "train_batch_es_over_s0": batch_es,
            "validation_es": None,
        }
        validation_updates.append(row)

        if update % updates_per_epoch == 0:
            return  # 에폭 끝의 검증 결과를 아래에서 채움

        scores, holdings, hedge_effect = _evaluate_with_holdings(
            env, policy, valid_loader, device, premium, es_level,
        )
        row["validation_es"] = scores[es_key]
        record_diagnostics(update, holdings, hedge_effect)
        save_best_if_improved(
            scores,
            epoch_number=(update - 1) // updates_per_epoch + 1,
            update=update,
        )
        tqdm.write(
            f"Valid | step {update:,}\n"
            f"{format_scores(scores, initial_stock_price)}\n"
        )
        save_current_report()

    if epoch < 1 or (patience is not None and patience < 1):
        raise ValueError("epoch and early_stop_patience must be positive")

    # Preserve the training RNG when the initial validation loader is iterated.
    with torch.random.fork_rng(devices=[]):
        _, initial_holdings, initial_hedge_effect = _evaluate_with_holdings(
            env, policy, valid_loader, device, premium, es_level,
        )
    record_diagnostics(0, initial_holdings, initial_hedge_effect)
    save_current_report()

    # train 루프
    for epo in tqdm(range(1, epoch + 1), desc="Progress"):
        train_loss = train(
            env, policy, train_loader, optimizer, device, es_level,
            update_offset=(epo - 1) * updates_per_epoch,
            on_log_step=record_validation_update,
        )

        # eval
        # 기존 비교군의 기본값과 동일하게 학습 데이터의 평균 지급액을 사용
        val_scores, valid_holdings, valid_hedge_effect = _evaluate_with_holdings(
            env, policy, valid_loader, device, premium, es_level,
        )
        tqdm.write(
            f"\nValid Result (include premium) | Epoch {epo}/{epoch}\n"
            f"{format_scores(val_scores, initial_stock_price)}\n\n"
        )

        last_update = epo * updates_per_epoch
        save_best_if_improved(val_scores, epoch_number=epo, update=last_update)

        valid_es = val_scores[es_key]
        if valid_es < best_valid_es:
            best_valid_es = valid_es
            best_epoch = epo
            stale_epochs = 0
        else:
            stale_epochs += 1

        holdings = torch.cat(valid_holdings)
        history.append(epoch_metrics(
            epo, train_loss, val_scores, es_key, holdings, hedge_effect=valid_hedge_effect,
        ))
        step_history.append(step_holding_metrics(holdings, epoch=epo))
        history[-1]["update"] = last_update

        if validation_updates and validation_updates[-1]["update"] == last_update:
            validation_updates[-1]["validation_es"] = val_scores[es_key]
            diagnostic_history.append(history[-1])

        save_current_report()
        save_step_holdings(run_dir, step_history)

        if patience is not None and stale_epochs >= patience:
            tqdm.write(f"!!! Early stop at epoch {epo} !!!")
            break

    return best_path


def _test_saved_policy(
    env, policy, test_loader, device, *,
    best_path, run_dir, premium, es_level, initial_stock_price,
):
    from hedging.training_report import save_test_holdings

    # 가장 좋은 모델 Load
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    print(f"Best checkpoint: {best_path} | epoch {checkpoint['epoch']}")

    scores, test_holdings, test_hedge_effect = _evaluate_with_holdings(
        env, policy, test_loader, device, premium, es_level,
    )
    es_key = f"Loss ES{es_level * 100:g}"
    save_test_holdings(
        run_dir, torch.cat(test_holdings), checkpoint["epoch"], es_key, scores[es_key],
        hedge_effect={**test_hedge_effect, "paths": len(test_loader.dataset)},
    )

    print(f"\nTest results (include premium) | {len(test_loader.dataset):,} paths")
    print(f"Premium per option: {premium:.6f}")
    print(format_scores(scores, initial_stock_price))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(root_dir, "hedging/configs/RL_hedge.yaml")
    config = load_yaml(config_path)
    data_id = config["data_id"]
    train_data: dict = load_market(
        os.path.join(config["data_dir"], f"train/market_{data_id}.pt")
    )
    test_data: dict = load_market(
        os.path.join(config["data_dir"], f"test/market_{data_id}.pt"), split="test"
    )

    """"""
    # for key, val in train_data.items():
    #     print(key)
    #     print(type(val))
    #     if isinstance(val, torch.Tensor):
    #         print(val.shape)
    #     else:
    #         print(val)
    #     print()
    # print()
    """"""

    market_config = config.get("market", config)
    stock_cost_rate = market_config.get("stock_cost_rate")
    swap_cost_rate = market_config.get("swap_cost_rate")
    if swap_cost_rate is None:
        swap_cost_rate = stock_cost_rate

    premium = train_data["payoff"].mean().item()
    initial_stock_price = train_data["stock"][0, 0].item()
    seed = config.get("seed", 1997)
    train_loader, valid_loader, test_loader = _build_loaders(train_data, test_data, config, seed)

    env = HedgeEnv(stock_cost_rate=stock_cost_rate, swap_cost_rate=swap_cost_rate)
    policy = Agent(
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        block_num = config["block_num"],
        drop_rate=config["drop_rate"],
    )
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config["lr"])
    run_dir = _create_run_directory(root_dir, config, policy, env, seed)

    best_path = _fit_model(
        env, policy, optimizer, train_loader, valid_loader, device,
        config=config, run_dir=run_dir, seed=seed, premium=premium,
        initial_stock_price=initial_stock_price,
    )
    _test_saved_policy(
        env, policy, test_loader, device,
        best_path=best_path, run_dir=run_dir, premium=premium,
        es_level=config["ES_level"], initial_stock_price=initial_stock_price,
    )


if __name__ == "__main__":
    main()
