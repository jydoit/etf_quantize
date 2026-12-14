"""Causal per-ticker features and forward labels. No market API calls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import HORIZONS, Z_WINDOWS

# The seven-day grid ends at 357. Include 360 explicitly.
WINDOWS = (1, 3, *range(7, 360, 7), 360)
PRICE_FIELDS = ("open", "close", "high", "low")
FIELDS = (*PRICE_FIELDS, "log_volume", "turnover")
FEATURE_NAMES = [f"{name}_z{w}" for w in WINDOWS for name in FIELDS] + [
    f"{name}_missing" for name in FIELDS
]
MIN_HISTORY = 30


def numeric(frame, name):
    if name not in frame:
        return np.full(len(frame), np.nan)
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def adjusted_inputs(frame: pd.DataFrame, market: str, strict=False):
    """Rebase to the first bar, using only adjacent-day ratios.

    A factor snapshot may be normalized at its last date. Ratios cancel
    that constant. Never multiply a factor and an ex-date bridge together.
    """
    if market not in ("CN", "HK") or frame.empty:
        raise ValueError("Expected nonempty CN or HK stock history")
    required = {*PRICE_FIELDS, "vol", "trade_date"}
    if not required.issubset(frame):
        raise ValueError(f"Missing columns {sorted(required - set(frame))}")
    prices = np.column_stack([numeric(frame, name) for name in PRICE_FIELDS])
    prices[prices <= 0] = np.nan
    crossed = prices[:, 2] < prices[:, 3]
    prices[crossed, 2:] = np.nan
    close = prices[:, 1]
    factor = numeric(frame, "adj_factor")
    valid_factor = factor > 0
    if strict and not valid_factor.all():
        raise ValueError("Missing or invalid stock adj_factor")
    prev = numeric(frame, "pre_close")[1:]
    use_factor = valid_factor[1:] & valid_factor[:-1]
    use_bridge = ~use_factor & (prev > 0) & (close[:-1] > 0)
    # An unknown link makes comparisons across the break unsafe.
    if not (use_factor | use_bridge).all():
        raise ValueError("Cannot adjust prices across an invalid close/pre_close pair without factors")
    ratios = np.ones(len(frame) - 1)
    np.divide(factor[1:], factor[:-1], out=ratios, where=use_factor)
    np.divide(close[:-1], prev, out=ratios, where=use_bridge)
    multiplier = np.cumprod(np.r_[1., ratios])
    if not (np.isfinite(multiplier) & (multiplier > 0)).all():
        raise ValueError("Invalid cumulative adjustment")
    prices *= multiplier[:, None]

    volume = numeric(frame, "vol")
    volume[volume < 0] = np.nan
    shares = volume * (100 if market == "CN" else 1)
    turnover = numeric(frame, "turnover_rate")
    if market == "HK":
        hk = numeric(frame, "turnover_ratio")
        turnover = np.where(np.isfinite(hk), hk, turnover)
    turnover[turnover < 0] = np.nan
    if strict and not np.isfinite(turnover).all():
        raise ValueError("Missing or invalid turnover")
    values = np.column_stack((prices, np.log1p(shares), turnover))
    quality = {
        "factor_links": int(use_factor.sum()), "pre_close_links": int(use_bridge.sum()),
        "missing_turnover": int(np.isnan(turnover).sum()),
        "invalid_ohlc": int((~np.isfinite(prices).all(axis=1)).sum()),
    }
    return values, quality


def _carry(values):
    """Forward fill each column without backfilling the initial missing prefix."""
    positions = np.arange(len(values))[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(values), positions, -1), axis=0)
    filled = values[last.clip(min=0), np.arange(values.shape[1])]
    return np.where(last >= 0, filled, np.nan)


def input_features(values):
    # The current session is never included in its own reference statistics.
    valid = np.isfinite(values)
    # Centering reduces cancellation for prices with very little variance.
    origin = np.where(valid[0], values[0], 0)
    centered = values - origin
    numbers = np.where(valid, centered, 0.)

    def prefix(x):
        return np.vstack((np.zeros(x.shape[1]), np.cumsum(x, axis=0)))

    sums, squares, counts = prefix(numbers), prefix(numbers ** 2), prefix(valid)
    stop = np.arange(len(values))

    def stats(w):
        start = (stop - w).clip(min=0)
        n = counts[stop] - counts[start]
        mean = (sums[stop] - sums[start]) / n.clip(min=1)
        second = (squares[stop] - squares[start]) / n.clip(min=1)
        var = second - mean ** 2
        good = (n >= 2) & (var > 1e-12 * np.maximum(1., second))
        scale = np.sqrt(np.maximum(var, 0.))
        return _carry(np.where(n > 0, mean, np.nan)), _carry(np.where(good, scale, np.nan))

    # A one-observation window has no variance. Preserve its lag-one mean.
    short_mean, short_scale = stats(3)
    previous = np.vstack([np.full_like(numbers[:1], np.nan), _carry(values)[:-1] - origin])
    result = np.empty((len(values), len(FEATURE_NAMES)), dtype=np.float32)
    for j, window in enumerate(WINDOWS):
        if window == 1:
            mean, scale = previous, short_scale
        elif window == 3:
            mean, scale = short_mean, short_scale
        else:
            mean, scale = stats(window)
        # With no history or no usable variance yet, encode a neutral value.
        z = np.divide(centered - mean, scale, out=np.full_like(values, np.nan),
                      where=valid & np.isfinite(scale) & np.isfinite(mean))
        # Reuse the last observed statistic on a missing bar without adding
        # fabricated raw observations to subsequent means and variances.
        if window > 3:
            # Before the longer window exists, reuse the last shorter scale.
            z[:window] = result[:window, (j - 1) * len(FIELDS):j * len(FIELDS)]
        result[:, j * len(FIELDS):(j + 1) * len(FIELDS)] = np.nan_to_num(_carry(z), nan=0.)
    result[:, -len(FIELDS):] = ~valid
    if not np.isfinite(result).all():
        raise ValueError("Non-finite input features")
    return result


def targets(high, close):
    """Origin i is today's close. All horizons share one historical reference."""
    n = len(high)
    peaks = np.full((n, HORIZONS), np.nan)
    for h in range(1, min(n, HORIZONS + 1)):
        current = high[h:]
        peaks[:-h, h - 1] = current if h == 1 else np.maximum(peaks[:-h, h - 2], current)
    # Invalid future quotes propagate to horizons that include them.
    returns = peaks / close[:, None] - 1.
    returns[np.abs(returns) < 1e-12] = 0.
    z = np.full((n, HORIZONS, len(Z_WINDOWS)), np.nan)
    for j, w in enumerate(Z_WINDOWS):
        if n < w:
            continue
        past = np.lib.stride_tricks.sliding_window_view(high, w)
        mean, std = past.mean(axis=1), past.std(axis=1, ddof=0)
        np.divide(mean[:, None] - peaks[w - 1:], std[:, None],
                  where=(std > 1e-10 * np.abs(mean))[:, None], out=z[w - 1:, :, j])
    return z.astype(np.float32), returns.astype(np.float32)


def build_arrays(frame, market, strict=False, sessions=None):
    dates = frame.trade_date.to_numpy(dtype=np.int32)
    if np.any(np.diff(dates) <= 0):
        raise ValueError("Dates must be strictly increasing")
    values, quality = adjusted_inputs(frame, market, strict)
    if sessions is not None:
        # Align after adjustment so a suspension doesn't break the price chain.
        grid = sessions[(sessions >= dates[0]) & (sessions <= dates[-1])]
        if not np.isin(dates, grid).all():
            raise ValueError("Calendar excludes observed trading sessions")
        aligned = np.full((len(grid), len(FIELDS)), np.nan)
        aligned[grid.searchsorted(dates)] = values
        quality["absent_sessions"] = len(grid) - len(dates)
        values, dates = aligned, grid
    features = input_features(values)
    z, returns = targets(values[:, 2], values[:, 1])
    valid_day = np.isfinite(values[:, :4]).all(axis=1)
    # Keep incomplete target masks, but only index full seven-session intervals.
    eligible = valid_day & (np.cumsum(valid_day) >= MIN_HISTORY)
    eligible &= (np.arange(len(dates)) + HORIZONS < len(dates)) & np.isfinite(returns).any(axis=1)
    return dict(dates=dates, features=features, z_targets=z, return_targets=returns,
                eligible=eligible), quality
