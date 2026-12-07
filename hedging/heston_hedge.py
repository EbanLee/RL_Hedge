from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import NamedTuple

import torch

try:
    import QuantLib as ql
except ModuleNotFoundError as error:
    if error.name != "QuantLib":
        raise
    raise ModuleNotFoundError(
        "Heston hedges require QuantLib. Install it with "
        "'python -m pip install QuantLib==1.42'."
    ) from error


class HestonHoldings(NamedTuple):
    delta: torch.Tensor
    minimum_variance_delta: torch.Tensor
    swap: torch.Tensor


class _HestonQuotes:
    def __init__(self, strike, n_steps):
        self.strike = strike
        today = ql.Date(1, 1, 2000)
        ql.Settings.instance().evaluationDate = today
        zero_curve = ql.YieldTermStructureHandle(
            ql.FlatForward(today, 0.0, ql.Actual365Fixed())
        )
        self.spot = ql.SimpleQuote(strike)
        process = ql.HestonProcess(
            zero_curve,
            zero_curve,
            ql.QuoteHandle(self.spot),
            0.04,
            1.0,
            0.04,
            2.0,
            -0.7,
        )
        self.model = ql.HestonModel(process)
        self.current_params = None
        analytic = ql.AnalyticHestonEngine
        integration = ql.AnalyticHestonEngine_Integration
        self.engine = analytic(
            self.model,
            analytic.AngledContour,
            integration.gaussLobatto(1e-10, 1e-10, 20000),
            1e-12,
        )
        self.fallback = analytic(
            self.model,
            analytic.AngledContour,
            integration.gaussKronrod(1e-10, 100000),
            1e-12,
        )
        self.options = {}
        for days in range(1, n_steps + 1):
            exercise = ql.EuropeanExercise(today + days)
            for kind in (ql.Option.Call, ql.Option.Put):
                option = ql.VanillaOption(ql.PlainVanillaPayoff(kind, strike), exercise)
                option.setPricingEngine(self.engine)
                self.options[days, kind] = option

    def _set_variance(self, dynamics, variance):
        params = (*dynamics, variance)
        if params != self.current_params:
            self.model.setParams(ql.Array(params))
            self.current_params = params

    def greeks(self, spot, variance, days, dynamics):
        # Price the out-of-the-money option to avoid differencing intrinsic value.
        is_put = spot > self.strike
        kind = ql.Option.Put if is_put else ql.Option.Call
        option = self.options[days, kind]
        try:
            return self._differentiate(option, spot, variance, dynamics, is_put)
        except RuntimeError:
            option.setPricingEngine(self.fallback)
            try:
                return self._differentiate(option, spot, variance, dynamics, is_put)
            finally:
                option.setPricingEngine(self.engine)

    def _differentiate(self, option, spot, variance, dynamics, is_put):
        spot_bump = spot * 1e-5
        variance_bump = max(1e-7, variance * 5e-5)

        self._set_variance(dynamics, variance)
        self.spot.setValue(spot + spot_bump)
        price_up = option.NPV()
        self.spot.setValue(spot - spot_bump)
        delta = (price_up - option.NPV()) / (2 * spot_bump) + is_put

        self.spot.setValue(spot)
        if variance < variance_bump:
            # Euler paths can reach zero, so use a forward difference there.
            base = option.NPV()
            self._set_variance(dynamics, variance + variance_bump)
            price_up = option.NPV()
            self._set_variance(dynamics, variance + 2 * variance_bump)
            variance_greek = (4 * price_up - 3 * base - option.NPV()) / (
                2 * variance_bump
            )
        else:
            self._set_variance(dynamics, variance + variance_bump)
            price_up = option.NPV()
            self._set_variance(dynamics, variance - variance_bump)
            variance_greek = (price_up - option.NPV()) / (2 * variance_bump)
        return delta, variance_greek


def _quote_chunk(batch):
    spots, variances, parameters, strike, time_scale = batch
    n_steps = len(spots[0])
    quotes = _HestonQuotes(strike, n_steps)
    all_deltas = []
    all_variance_greeks = []
    for spot_path, variance_path, (theta, kappa, xi, rho) in zip(
        spots, variances, parameters
    ):
        dynamics = (time_scale * theta, time_scale * kappa, time_scale * xi, rho)
        deltas = []
        variance_greeks = []
        for step, (spot, variance) in enumerate(zip(spot_path, variance_path)):
            delta, variance_greek = quotes.greeks(
                spot,
                time_scale * variance,
                n_steps - step,
                dynamics,
            )
            deltas.append(delta)
            variance_greeks.append(time_scale * variance_greek)
        all_deltas.extend(deltas)
        all_variance_greeks.extend(variance_greeks)
    return all_deltas, all_variance_greeks


def heston_holdings(market, *, workers=1):
    """Return holdings through the last interval before maturity, in original units."""
    stock = market["stock"][:, :-1].double()
    variance = market["variance"][:, :-1].double()
    time = market["time_to_maturity"].double()
    n_paths, n_steps = stock.shape
    config = market["metadata"]["config"]["market"]
    parameters = torch.stack(
        [market["params"][name].double() for name in ("theta", "kappa", "xi", "rho")],
        dim=1,
    )
    maturity = float(config["maturity_days"]) / float(config["days_per_year"])
    # A QuantLib day represents one simulation interval. Rescale the variance
    # process so a uniform non-daily grid has the same terminal distribution.
    time_scale = 365.0 * maturity / n_steps
    worker_count = min(workers, n_paths)
    batches = [
        (s.tolist(), v.tolist(), params.tolist(), float(config["K"]), time_scale)
        for s, v, params in zip(
            stock.chunk(worker_count),
            variance.chunk(worker_count),
            parameters.chunk(worker_count),
        )
    ]
    if worker_count == 1:
        results = [_quote_chunk(batches[0])]
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count, mp_context=get_context("spawn")
        ) as pool:
            results = list(pool.map(_quote_chunk, batches))

    delta = torch.tensor(
        [value for job in results for value in job[0]],
        dtype=stock.dtype,
    ).reshape_as(stock)
    variance_greek = torch.tensor(
        [value for job in results for value in job[1]],
        dtype=stock.dtype,
    ).reshape_as(stock)
    _, kappa, xi, rho = parameters.T.unsqueeze(-1)
    swap_sensitivity = -torch.expm1(-kappa * time[:-1]) / kappa
    # The stock-only hedge absorbs the part of the variance shock correlated with stock.
    minimum_variance_delta = delta + rho * xi * variance_greek / stock
    return HestonHoldings(
        delta=delta,
        minimum_variance_delta=minimum_variance_delta,
        swap=variance_greek / swap_sensitivity,
    )
