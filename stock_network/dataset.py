"""Historical stock windows, chronological label splits, and mixed-stock batches."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from .model import HORIZONS, MAX_TOKENS, Z_WINDOWS


def _day(value: int | str | date) -> int:
    if isinstance(value, date):
        return int(value.strftime("%Y%m%d"))
    text = str(value)
    if len(text) != 8 or not text.isdecimal():
        raise ValueError(f"Expected date YYYYMMDD, got {value!r}")
    date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return int(text)


class StockDataset(Dataset):
    """One sample per eligible stock/anchor, using only data through the anchor.

    Each record has market, code, and path to the directory of .npy files.
    Bounds apply to *all seven forecast days*, inclusive. Observed history can
    precede the split. Distances count market sessions in the prepared grid.
    """

    def __init__(self, records, start=None, end=None, max_tokens=MAX_TOKENS, cache_size=16):
        if not 1 <= max_tokens <= MAX_TOKENS or cache_size < 0:
            raise ValueError(f"Expected 1..{MAX_TOKENS} tokens and nonnegative cache_size")
        first = _day(start) if start is not None else 0
        last = _day(end) if end is not None else 99991231
        if first > last:
            raise ValueError("Split start is later than end")

        self.max_tokens = max_tokens
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self.input_dim = 0
        self._stocks = []
        self.offsets = [0]
        seen = set()
        for record in records:
            market, code = record["market"], record["code"]
            if (market, code) in seen:
                raise ValueError(f"Duplicate stock in manifest: {market} {code}")
            seen.add((market, code))
            path = Path(record["path"])
            dates = np.load(path / "dates.npy", allow_pickle=False)
            valid = np.load(path / "eligible.npy", allow_pickle=False)
            if (dates.ndim != 1 or dates.dtype.kind not in "iu" or valid.shape != dates.shape
                    or valid.dtype.kind != "b" or np.any(dates[1:] <= dates[:-1])):
                raise ValueError(f"Expected increasing integer dates and Boolean eligibility in {path}")

            # For an anchor i the forecast dates run from dates[i+1] to dates[i+7].
            lo = max(29, int(dates.searchsorted(first)) - 1)
            hi = int(dates.searchsorted(last, side="right")) - HORIZONS
            if hi <= lo:
                continue
            anchors = np.flatnonzero(valid[lo:hi]).astype(np.int32) + lo
            if not len(anchors):
                continue
            if not self.input_dim:
                features = np.load(path / "features.npy", mmap_mode="r", allow_pickle=False)
                if features.ndim != 2 or features.shape[1] < 1:
                    raise ValueError(f"Expected a nonempty feature matrix in {path}")
                self.input_dim = features.shape[1]
            self._stocks.append((market, code, path, dates, anchors))
            self.offsets.append(self.offsets[-1] + len(anchors))
        self.counts = [len(stock[-1]) for stock in self._stocks]

    def __len__(self):
        return self.offsets[-1]

    def __getstate__(self):
        # A DataLoader worker started with spawn opens its own memory maps.
        return {**self.__dict__, "_cache": OrderedDict()}

    def _arrays(self, stock_id):
        if stock_id in self._cache:
            self._cache.move_to_end(stock_id)
            return self._cache[stock_id]
        _, _, path, dates, _ = self._stocks[stock_id]
        arrays = []
        for name, shape in (
            ("features", (len(dates), self.input_dim)),
            ("z_targets", (len(dates), HORIZONS, len(Z_WINDOWS))),
            ("return_targets", (len(dates), HORIZONS)),
        ):
            # Copy-on-write maps permit tensor views without changing the cache on disk.
            array = np.load(path / f"{name}.npy", mmap_mode="c", allow_pickle=False)
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"Expected float32 {name} with shape {shape} in {path}")
            arrays.append(array)
        if self.cache_size:
            self._cache[stock_id] = arrays
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return arrays

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        stock_id = bisect_right(self.offsets, index) - 1
        market, code, _, dates, anchors = self._stocks[stock_id]
        i = int(anchors[index - self.offsets[stock_id]])
        features, z, returns = self._arrays(stock_id)
        return {
            "x": torch.from_numpy(features[max(0, i + 1 - self.max_tokens):i + 1]),
            "z_targets": torch.from_numpy(z[i]),
            "return_targets": torch.from_numpy(returns[i]),
            "market": market,
            "code": code,
            "anchor_date": int(dates[i]),
            "target_dates": torch.from_numpy(dates[i + 1:i + 1 + HORIZONS]),
        }


def collate_stocks(samples):
    """Right-pad to this batch's longest history. Masked distances are zero."""
    x = pad_sequence([s["x"] for s in samples], batch_first=True)
    lengths = torch.tensor([len(s["x"]) for s in samples])
    distances = (lengths[:, None] - torch.arange(x.shape[1])).clamp_min_(0)
    return {
        "x": x, "distances": distances, "padding_mask": distances == 0,
        "z_targets": torch.stack([s["z_targets"] for s in samples]),
        "return_targets": torch.stack([s["return_targets"] for s in samples]),
        "market": [s["market"] for s in samples],
        "code": [s["code"] for s in samples],
        "anchor_date": torch.tensor([s["anchor_date"] for s in samples]),
        "target_dates": torch.stack([s["target_dates"] for s in samples]),
    }


class CrossStockBatchSampler(Sampler):
    """Visit every sample exactly once, maximizing distinct ticker/batch pairs.

    Concatenate groups of shuffled anchors by ticker, then deal them round-robin
    into K batches. Each ticker with n samples reaches min(n, K) different batches,
    the largest possible count. Sizes differ by at most one. Shuffling batch IDs
    also prevents a short training run from seeing only the first date ranges.
    """

    def __init__(self, dataset: StockDataset, batch_size: int, seed=42, shuffle=True):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        stocks = np.arange(len(self.dataset.counts))
        batches = np.arange(len(self))
        if self.shuffle:
            rng.shuffle(stocks)
            rng.shuffle(batches)
        order = np.empty(len(self.dataset), dtype=np.int64)
        cursor = 0
        for stock_id in stocks:
            start = self.dataset.offsets[stock_id]
            count = self.dataset.counts[stock_id]
            group = order[cursor:cursor + count]
            group[:] = np.arange(start, start + count)
            if self.shuffle:
                rng.shuffle(group)
            cursor += count
        for batch_id in batches:
            indices = order[batch_id::len(self)]
            if self.shuffle:
                rng.shuffle(indices)
            yield indices.tolist()
