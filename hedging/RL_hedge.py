import math
import os
from uuid import uuid4

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from functions.data_loader import (
    common_initial_stock_price,
    get_market_mode,
    load_market,
    market_premium,
)
from hedging.rl_core import (
    OBJECTIVE_LOSS_KEY,
    Agent,
    HedgeEnv,
    build_dataset,
    evaluate,
    train,
)
from hedging.rl_core import ResBlock as ResBlock, rollout as rollout
from utils.file_utils import load_yaml


def format_scores(scores: dict[str, float], initial_stock_price: float | None) -> str:
    rows = []
    for name, value in scores.items():
        row = f"{name:<12} {value:>10.6f}"
        if initial_stock_price is not None:
            row += f" ({value / initial_stock_price:.4%})"
        rows.append(row)
    return "\n".join(rows)


def _build_loaders(full_train_dataset, test_dataset, config, seed):
    """
    데이터셋 3가지 (train, eval, test) 받기
    """
    val_size = max(1, min(10_000, len(full_train_dataset) // 10))
    train_dataset, valid_dataset = random_split(
        full_train_dataset,
        [len(full_train_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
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


def _create_run_directory(root_dir, config, policy, env, seed, *, market_mode):
    # 모델 저장 폴더 이름
    run_name = (
        f"h{policy.linear1.out_features}_depth{config["block_num"]}_bs{config['batch_size']}"
        f"_lr{config['lr']}{"_scheduler" if config["lr_scheduler"] else ""}_es{config['ES_level'] * 100:g}_ep{config['epoch']}_seed{seed}"
        f"_sc{env.stock_cost_rate}_swc{env.swap_cost_rate}"
        f"_{config['data_id']}_{uuid4().hex[:8]}"
    )
    run_dir = os.path.join(root_dir, "models", "rl_hedge", market_mode, run_name)
    os.makedirs(run_dir)
    return run_dir


def _make_checkpoint_saver(run_dir, config, policy, env, *, premium, seed, es_key):
    best_path = os.path.join(run_dir, "best.pt")  # 가장 좋은 모델 저장
    temp_path = os.path.join(run_dir, "best.tmp")  # 가장 좋은 모델 임시 파일 저장
    best_checkpoint = {"valid_loss": float("inf"), "epoch": None, "update": None}

    def save_best_if_improved(scores, *, epoch_number, update) -> bool:
        valid_loss = scores[OBJECTIVE_LOSS_KEY]
        if not math.isfinite(valid_loss) or valid_loss >= best_checkpoint["valid_loss"]:
            return False

        torch.save(
            {
                "policy_state_dict": policy.state_dict(),
                "input_dim": config["input_dim"],
                "hidden_dim": policy.linear1.out_features,
                "epoch": epoch_number,
                "update": update,
                "valid_loss": valid_loss,
                "valid_es": scores[es_key],
                "valid_scores": scores,
                "data_id": config["data_id"],
                "es_level": config["ES_level"],
                "stock_cost_rate": env.stock_cost_rate,
                "swap_cost_rate": env.swap_cost_rate,
                "premium": premium,
                "train_config": {**config, "seed": seed},
                "swap_notional": config["market"]["swap_notation_price"],
            },
            temp_path,
        )
        os.replace(temp_path, best_path)
        best_checkpoint.update(valid_loss=valid_loss, epoch=epoch_number, update=update)

        tqdm.write(
            f"Saved best | Epoch {epoch_number} | step {update:,} | "
            f"{OBJECTIVE_LOSS_KEY}={valid_loss:.6f}"
        )
        return True

    return best_path, save_best_if_improved, best_checkpoint


def _evaluate_with_holdings(
    env,
    policy,
    loader,
    device,
    premium,
    es_level,
    *,
    mean_loss_weight,
):
    holdings = []
    hedge_effect = {}
    scores = evaluate(
        env,
        policy,
        loader,
        device,
        premium,
        es_level,
        mean_loss_weight=mean_loss_weight,
        holding_batches=holdings,
        hedge_effect=hedge_effect,
    )
    return scores, holdings, hedge_effect


def _fit_model(
    env,
    policy,
    optimizer,
    train_loader,
    valid_loader,
    device,
    *,
    config,
    run_dir,
    seed,
    premium,
    initial_stock_price,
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
    mean_loss_weight = float(config.get("mean_loss_weight", 0.0))
    swap_notional = config["market"]["swap_notation_price"]
    patience = config.get("early_stop_patience")
    scheduler_config = config.get("lr_scheduler")
    scheduler = None

    if scheduler_config is not None:
        total_steps = epoch * len(train_loader)
        warmup_steps = max(1, int(total_steps * scheduler_config["warmup_ratio"]))

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=scheduler_config["start_factor"],
            total_iters=warmup_steps,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=scheduler_config["min_lr"],
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [warmup, cosine],
            milestones=[warmup_steps],
        )

    best_path, save_best_if_improved, best_checkpoint = _make_checkpoint_saver(
        run_dir,
        config,
        policy,
        env,
        premium=premium,
        seed=seed,
        es_key=es_key,
    )

    stale_epochs = 0
    history = []
    step_history = []
    validation_updates = []
    diagnostic_history = []
    updates_per_epoch = len(train_loader)

    def save_current_report(*, render_plot=True):
        save_training_report(
            run_dir,
            history,
            es_level,
            best_checkpoint["epoch"],
            best_update=best_checkpoint["update"],
            initial_stock_price=initial_stock_price,
            update_history=validation_updates,
            diagnostic_history=diagnostic_history,
            render_plot=render_plot,
            mean_loss_weight=mean_loss_weight,
        )

    def record_diagnostics(update, holding_batches, hedge_effect):
        diagnostic_history.append(
            {
                "update": update,
                **validation_diagnostics(
                    torch.cat(holding_batches),
                    hedge_effect,
                    swap_notional=swap_notional,
                ),
            }
        )

    def record_validation_update(update, batch_loss):
        nonlocal saved_during_epoch
        row = {
            "update": update,
            "train_batch_loss_over_s0": batch_loss,
            "validation_loss": None,
            "validation_es": None,
        }
        validation_updates.append(row)

        if update % updates_per_epoch == 0:
            return  # 에폭 끝의 검증 결과를 아래에서 채움

        scores, holdings, hedge_effect = _evaluate_with_holdings(
            env,
            policy,
            valid_loader,
            device,
            premium,
            es_level,
            mean_loss_weight=mean_loss_weight,
        )
        row["validation_loss"] = scores[OBJECTIVE_LOSS_KEY]
        row["validation_es"] = scores[es_key]
        record_diagnostics(update, holdings, hedge_effect)
        if save_best_if_improved(
            scores,
            epoch_number=(update - 1) // updates_per_epoch + 1,
            update=update,
        ):
            saved_during_epoch = True
        tqdm.write(
            f"Valid | step {update:,}\n"
            f"{format_scores(scores, initial_stock_price)}\n"
        )
        save_current_report(render_plot=False)

    if epoch < 1 or (patience is not None and patience < 1):
        raise ValueError("epoch and early_stop_patience must be positive")

    # Preserve the training RNG when the initial validation loader is iterated.
    with torch.random.fork_rng(devices=[]):
        _, initial_holdings, initial_hedge_effect = _evaluate_with_holdings(
            env,
            policy,
            valid_loader,
            device,
            premium,
            es_level,
            mean_loss_weight=mean_loss_weight,
        )
    record_diagnostics(0, initial_holdings, initial_hedge_effect)
    save_current_report()

    # train 루프
    for epo in tqdm(range(1, epoch + 1), desc="Progress Epoch", position=0):
        tqdm.write(f"Epoch: {epo}")
        saved_during_epoch = False
        start_lr = optimizer.param_groups[0]["lr"]

        train_loss = train(
            env,
            policy,
            train_loader,
            optimizer,
            device,
            es_level,
            mean_loss_weight=mean_loss_weight,
            scheduler=scheduler,
            update_offset=(epo - 1) * updates_per_epoch,
            on_log_step=record_validation_update,
        )

        next_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            tqdm.write(f"LR | Epoch {epo} | {start_lr:.3e} -> {next_lr:.3e}\n")

        # eval
        # 기존 비교군의 기본값과 동일하게 학습 데이터의 평균 지급액을 사용
        val_scores, valid_holdings, valid_hedge_effect = _evaluate_with_holdings(
            env,
            policy,
            valid_loader,
            device,
            premium,
            es_level,
            mean_loss_weight=mean_loss_weight,
        )
        tqdm.write(
            f"\nValid Result (include premium) | Epoch {epo}/{epoch}\n"
            f"{format_scores(val_scores, initial_stock_price)}\n\n"
        )

        last_update = epo * updates_per_epoch
        saved_at_epoch_end = save_best_if_improved(
            val_scores,
            epoch_number=epo,
            update=last_update,
        )
        stale_epochs = (
            0 if saved_during_epoch or saved_at_epoch_end else stale_epochs + 1
        )

        holdings = torch.cat(valid_holdings)
        history.append(
            epoch_metrics(
                epo,
                train_loss,
                val_scores,
                es_key,
                holdings,
                hedge_effect=valid_hedge_effect,
                swap_notional=swap_notional,
            )
        )
        step_history.append(
            step_holding_metrics(holdings, epoch=epo, swap_notional=swap_notional)
        )
        history[-1]["update"] = last_update

        if validation_updates and validation_updates[-1]["update"] == last_update:
            validation_updates[-1]["validation_loss"] = val_scores[OBJECTIVE_LOSS_KEY]
            validation_updates[-1]["validation_es"] = val_scores[es_key]
            diagnostic_history.append(history[-1])

        save_current_report()
        save_step_holdings(run_dir, step_history)

        if patience is not None and stale_epochs >= patience:
            tqdm.write(
                f"!!! Early stop at epoch {epo} !!! "
                f"No new best checkpoint for {stale_epochs} epochs"
            )
            break

    return best_path


def _test_saved_policy(
    env,
    policy,
    test_loader,
    device,
    *,
    best_path,
    run_dir,
    premium,
    es_level,
    initial_stock_price,
):
    from hedging.training_report import save_test_holdings

    # 가장 좋은 모델 Load
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    mean_loss_weight = float(
        checkpoint.get("train_config", {}).get("mean_loss_weight", 0.0)
    )
    policy.load_state_dict(checkpoint["policy_state_dict"])
    print(
        f"Best checkpoint: {best_path} | epoch {checkpoint['epoch']} "
        f"| step {checkpoint['update']:,}"
    )

    scores, test_holdings, test_hedge_effect = _evaluate_with_holdings(
        env,
        policy,
        test_loader,
        device,
        premium,
        es_level,
        mean_loss_weight=mean_loss_weight,
    )
    es_key = f"Loss ES{es_level * 100:g}"
    save_test_holdings(
        run_dir,
        torch.cat(test_holdings),
        checkpoint["epoch"],
        es_key,
        scores[es_key],
        objective_loss=scores[OBJECTIVE_LOSS_KEY],
        hedge_effect={**test_hedge_effect, "paths": len(test_loader.dataset)},
        swap_notional=checkpoint.get("swap_notional", 1.0),
        initial_stock_price=initial_stock_price,
    )

    print(f"\nTest results (include premium) | {len(test_loader.dataset):,} paths")
    print(f"Premium per option: {premium:.6f}")
    if initial_stock_price is not None:
        print(
            f"Percentages use the initial stock price (S0 = {initial_stock_price:g})."
        )
    print(format_scores(scores, initial_stock_price))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(root_dir, "hedging/configs/RL_hedge.yaml")
    config = load_yaml(config_path)
    data_id = config["data_id"]
    train_path = os.path.join(config["data_dir"], f"train/market_{data_id}.pt")
    test_path = os.path.join(config["data_dir"], f"test/market_{data_id}.pt")

    market_config = config.get("market", config)
    stock_cost_rate = market_config.get("stock_cost_rate")
    swap_cost_rate = market_config.get("swap_cost_rate")
    swap_notation_price = market_config.get("swap_notation_price")

    if swap_cost_rate is None:
        swap_cost_rate = stock_cost_rate

    train_data = load_market(train_path)
    premium = market_premium(train_data, train_path)
    initial_stock_price = common_initial_stock_price(train_data["stock"])
    market_mode = get_market_mode(train_data, train_path)
    train_dataset = build_dataset(train_data, swap_notional=swap_notation_price)
    del train_data
    test_data = load_market(test_path, split="test")
    test_initial_stock_price = common_initial_stock_price(test_data["stock"])
    test_dataset = build_dataset(test_data, swap_notional=swap_notation_price)
    del test_data

    seed = config.get("seed", 1997)
    train_loader, valid_loader, test_loader = _build_loaders(
        train_dataset, test_dataset, config, seed
    )

    env = HedgeEnv(stock_cost_rate=stock_cost_rate, swap_cost_rate=swap_cost_rate)
    head_dim = config.get("head_dim")
    policy = Agent(
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        block_num=config["block_num"],
        drop_rate=config["drop_rate"],
        stock_head_dim=config.get("stock_head_dim", head_dim),
        swap_head_dim=config.get("swap_head_dim", head_dim),
    )
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config["lr"])
    run_dir = _create_run_directory(
        root_dir, config, policy, env, seed, market_mode=market_mode
    )

    best_path = _fit_model(
        env,
        policy,
        optimizer,
        train_loader,
        valid_loader,
        device,
        config=config,
        run_dir=run_dir,
        seed=seed,
        premium=premium,
        initial_stock_price=initial_stock_price,
    )
    _test_saved_policy(
        env,
        policy,
        test_loader,
        device,
        best_path=best_path,
        run_dir=run_dir,
        premium=premium,
        es_level=config["ES_level"],
        initial_stock_price=test_initial_stock_price,
    )


if __name__ == "__main__":
    main()
