import os
# import math
from time import time

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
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
        self.cost_per_unit = prices.abs() * prices.new_tensor((self.stock_cost_rate, self.swap_cost_rate))

        self.t = 0
        self.holdings = torch.zeros_like(prices[:, 0])
        return features[:, 0], self.holdings

    def step(self, action):
        self.t+=1
        if self.t >= self.prices.shape[1]:
            raise RuntimeError("Episode has finished. Call reset().")

        price_change = self.prices[:, self.t] - self.prices[:, self.t-1]
        hedge_gain = (action * price_change).sum(dim=-1)
        holding_change = action - self.holdings
        cost = (holding_change.abs() * self.cost_per_unit[:, self.t-1]).sum(dim=-1)

        self.holdings = action
        done = self.t == self.prices.shape[1]-1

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

        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.Relu1 = nn.LeakyReLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.Relu2 = nn.LeakyReLU()
        self.linear3 = nn.Linear(hidden_dim, 2)
        self.soft_plus = nn.Softplus()

        self.net = nn.Sequential(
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

        return output   # [B, 2]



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


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(ROOT_DIR, "hedging/configs/RL_hedge.yaml")

    config = load_yaml(config_path)
    data_id = config["data_id"]
    start_t = time()
    train_data: dict = load_market(
        os.path.join(config["data_dir"], f"train/market_{data_id}.pt")
    )
    test_data: dict = load_market(
        os.path.join(config["data_dir"], f"test/market_{data_id}.pt"), split="test"
    )
    end_t = time()
    print(f"Data Load durations: {end_t-start_t}\n")
    """"""
    for key, val in train_data.items():
        print(key)
        print(type(val))
        if isinstance(val, torch.Tensor):
            print(val.shape)
        else:
            print(val)
        print()
    print()
    """"""

    
    market_config = config.get("market", config)
    stock_cost_rate = market_config.get("stock_cost_rate")
    swap_cost_rate = market_config.get("swap_cost_rate")
    if swap_cost_rate is None:
        swap_cost_rate = stock_cost_rate

    train_dataset = build_dataset(train_data)
    test_dataset = build_dataset(test_data)
    
    epoch = config["epoch"]
    batch_size = config["batch_size"]
    input_dim = config["input_dim"]
    lr = config["lr"]
    # ES_level = config["ES_level"]
    # tail_fraction = round(1.0 - ES_level, 12)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    env = HedgeEnv(
        stock_cost_rate=stock_cost_rate,
        swap_cost_rate=swap_cost_rate
        )
    policy = Agent(input_dim=input_dim)
    policy.to(device)
    policy.train()
    
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    
    total_loss = 0
    total_step = 0
    for _ in tqdm(range(epoch), desc=f" Progress: "):
        for batch in train_loader:
            total_step+=1
            batch = [b.to(device) for b in batch]
            initial_stock_price = batch[1][:, 0, 0]
            rewards, costs = rollout(env, policy, batch)    # (B, 2)
            # print(type(rewards), type(costs))
            # print(rewards.shape, costs.shape)

            optimizer.zero_grad()
            loss = -rewards/initial_stock_price     # 주가 Scale에 따른 정규화
            loss = loss.mean()
            loss.backward()
            optimizer.step()

            if total_step%100==0:
                print(f" step: {total_step}")
                print(f" Loss: {loss.mean()}\n")
        



    
