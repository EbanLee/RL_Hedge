import os
import math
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


class Agent(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()

        # self.LN = nn.LayerNorm(input_dim)    # 입력 scale 맞추기
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.Relu1 = nn.LeakyReLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.Relu2 = nn.LeakyReLU()
        self.linear3 = nn.Linear(hidden_dim, 2)
        self.soft_plus = nn.Softplus()

        self.net = nn.Sequential(
            # self.LN, 
            self.linear1,
            self.Relu1,
            self.linear2,
            self.Relu2,
            self.linear3,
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
    swap = market["variance_swap"].float()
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
) -> float:
    policy.train()
    tail_fraction = round(1.0 - es_level, 12)
    batch_losses = []

    step = 0
    for batch in loader:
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

        if step%100==0:
            tqdm.write(
                f"step {step}:\n train ES{es_level * 100:g}:\t "
                f"Loss (ratio per S0) = {loss.item():.4%} | Cost = {costs.mean().item():.4f}"
            )
        step += 1

    return torch.stack(batch_losses).mean().item()


def evaluate(
    env,
    policy: nn.Module,
    loader: DataLoader,
    device,
    premium: float,
    es_level: float,
    *,
    holding_batches: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """
    전체 평가 경로에서 프리미엄을 포함한 만기 순손익의 평균과 표준편차, 손실 ES, 경로당 평균 거래비용을 반환합니다.
    """
    
    was_training = policy.training
    policy.eval()

    pnl_batches, cost_batches = [], []
    paths_to_record = 2048 if holding_batches is not None else 0
    recorded_actions = []

    def record_action(*observation):
        action = policy(*observation)
        recorded_actions.append(action[:paths_to_record])
        return action

    with torch.no_grad():
        for batch in loader:
            batch = [tensor.to(device) for tensor in batch]
            acting_policy = record_action if paths_to_record else policy
            rewards, costs = rollout(env, acting_policy, batch)
            if holding_batches is not None and recorded_actions:
                holdings = torch.stack(recorded_actions, dim=1).cpu()
                holding_batches.append(holdings)
                paths_to_record -= len(holdings)
                recorded_actions.clear()

            # rewards에는 거래비용과 옵션 지급액이 이미 반영되어 있음
            pnl_batches.append((rewards + premium).cpu())
            cost_batches.append(costs.cpu())

    policy.train(was_training)

    net_pnl = torch.cat(pnl_batches)
    total_costs = torch.cat(cost_batches)

    tail_fraction = round(1.0 - es_level, 12)
    tail_count = math.ceil(net_pnl.numel() * tail_fraction)
    worst_losses = (-net_pnl).topk(tail_count).values

    return {
        "Mean P&L": net_pnl.mean().item(),
        "P&L std": net_pnl.std(unbiased=False).item(),
        f"Loss ES{es_level * 100:g}": worst_losses.mean().item(),
        "Mean cost": total_costs.mean().item(),
    }

def format_scores(scores: dict[str, float], initial_stock_price: float) -> str:
    return "\n".join(
        f"{name:<12} {value:>10.6f} ({value / initial_stock_price:.4%})"
        for name, value in scores.items()
    )

if __name__ == "__main__":
    from hedging.training_report import epoch_metrics, save_test_holdings, save_training_report

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(ROOT_DIR, "hedging/configs/RL_hedge.yaml")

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


    full_train_dataset = build_dataset(train_data)
    val_size = max(1, min(10_000, len(full_train_dataset) // 10))

    train_dataset, valid_dataset = random_split(
        full_train_dataset,
        [len(full_train_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    test_dataset = build_dataset(test_data)

    epoch = config["epoch"]
    batch_size = config["batch_size"]
    input_dim = config["input_dim"]
    hidden_dim = config["hidden_dim"]
    lr = config["lr"]
    ES_level = config["ES_level"]
    tail_fraction = round(1.0 - ES_level, 12)
    premium = train_data["payoff"].mean().item()
    initial_stock_price = train_data["stock"][0, 0].item()
    es_key = f"Loss ES{ES_level * 100:g}"
    seed = config.get("seed", 1997)
    torch.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    env = HedgeEnv(stock_cost_rate=stock_cost_rate, swap_cost_rate=swap_cost_rate)
    policy = Agent(input_dim=input_dim)
    policy.to(device)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    run_name = (
        f"{data_id}_h{policy.linear1.out_features}_bs{batch_size}"
        f"_lr{lr}_es{ES_level * 100:g}_ep{epoch}_seed{seed}"
        f"_sc{stock_cost_rate}_swc{swap_cost_rate}"
        f"_{uuid4().hex[:8]}"
    )

    run_dir = os.path.join(ROOT_DIR, "models", "rl_hedge", run_name)
    os.makedirs(run_dir)

    best_path = os.path.join(run_dir, "best.pt")    # 가장 좋은 모델 저장
    temp_path = os.path.join(run_dir, "best.tmp")   # 가장 좋은 모델 임시 파일 저장

    best_valid_es = float("inf")
    best_epoch = None
    stale_epochs = 0
    patience = config.get("early_stop_patience")
    history = []

    if epoch < 1 or (patience is not None and patience < 1):
        raise ValueError("epoch and early_stop_patience must be positive")
    
    # train 루프
    for epo in tqdm(range(1, epoch+1), desc="Progress"):
        train_loss = train(env, policy, train_loader, optimizer, device, ES_level)

        # eval
        # 기존 비교군의 기본값과 동일하게 학습 데이터의 평균 지급액을 사용
        valid_holdings = []
        val_scores = evaluate(
            env, policy, valid_loader, device, premium, ES_level,
            holding_batches=valid_holdings,
        )

        tqdm.write(
            f"\nValid Result (include premium) | Epoch {epo}/{epoch}\n"
            f"{format_scores(val_scores, initial_stock_price)}\n"
        )

        valid_es = val_scores[es_key]
        if valid_es < best_valid_es:
            torch.save(
                {
                    "policy_state_dict": policy.state_dict(),
                    "input_dim": input_dim,
                    "hidden_dim": policy.linear1.out_features,
                    "epoch": epo,
                    "valid_es": valid_es,
                    "valid_scores": val_scores,
                    "data_id": data_id,
                    "es_level": ES_level,
                    "stock_cost_rate": stock_cost_rate,
                    "swap_cost_rate": swap_cost_rate,
                    "premium": premium,
                    "train_config": {**config, "seed": seed},
                },
                temp_path,
            )
            os.replace(temp_path, best_path)    # 임시 저장 파일을 실제 저장으로 변경
            best_valid_es = valid_es
            best_epoch = epo
            stale_epochs = 0
            tqdm.write(f"Saved best epoch {epo} | {es_key}={valid_es:.6f}")
        else:
            stale_epochs += 1

        history.append(epoch_metrics(
            epo, train_loss, val_scores, es_key, torch.cat(valid_holdings),
        ))
        save_training_report(run_dir, history, ES_level, best_epoch)

        if patience is not None and stale_epochs >= patience:
            tqdm.write(f"Early stop at epoch {epo}")
            break

    # 가장 좋은 모델 Load
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    print(f"Best checkpoint: {best_path} | epoch {checkpoint['epoch']}")

    test_holdings = []
    scores = evaluate(
        env, policy, test_loader, device, premium, ES_level,
        holding_batches=test_holdings,
    )
    save_test_holdings(
        run_dir, torch.cat(test_holdings), checkpoint["epoch"], es_key, scores[es_key],
    )

    print(f"\nTest results (include premium) | {len(test_dataset):,} paths")
    print(f"Premium per option: {premium:.6f}")

    print(format_scores(scores, initial_stock_price))
