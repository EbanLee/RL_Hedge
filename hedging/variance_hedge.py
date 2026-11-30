import torch


def swap_features(market):
    """Return current-state inputs with shape (paths, trading dates, 4)."""
    spot = market["stock"][:, :-1]
    strike = market["metadata"]["config"]["market"]["K"]
    tau = market["time_to_maturity"]
    return torch.stack(
        (
            torch.ones_like(spot),
            (spot / strike).log(),
            market["variance"][:, :-1].clamp_min(0).sqrt(),
            (tau[:-1] / tau[0]).expand_as(spot),
        ),
        dim=-1,
    )


def swap_basis_gains(features, prices):
    """Compute each feature's gain as a swap holding on every training path."""
    return (features * prices.diff(dim=1).unsqueeze(-1)).sum(dim=1).double()


def fit_swap_weights(basis_gains, stock_net_pnl):
    """Fit a variance-minimizing swap hedge for the stock strategy's residual."""
    loss = -stock_net_pnl.double()
    centered_gains = basis_gains - basis_gains.mean(dim=0)
    return torch.linalg.lstsq(centered_gains, loss - loss.mean()).solution
