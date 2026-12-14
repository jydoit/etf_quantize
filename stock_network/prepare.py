"""Build a local, memory-mappable stock training cache. Never contacts Tushare."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, build_arrays
from .model import HORIZONS, Z_WINDOWS

CACHE = Path("data/stock_network/cache")
VERSION = 1
OPTIONAL = ("turnover_rate", "turnover_ratio", "adj_factor")


def read_frame(path, code):
    df = pd.read_csv(path, dtype={"ts_code": str, "trade_date": str})
    if df.empty or not {"ts_code", "trade_date"}.issubset(df) or not df.ts_code.eq(code).all():
        raise ValueError(f"Missing data or unexpected ts_code in {path}")
    if not df.trade_date.str.fullmatch("[0-9]{8}", na=False).all():
        raise ValueError(f"Expected YYYYMMDD dates in {path}")
    pd.to_datetime(df.trade_date, format="%Y%m%d", errors="raise")
    return df.set_index("trade_date", verify_integrity=True).sort_index()


def read_bars(path, extra, factor_path):
    bars = read_frame(path, path.stem)
    for source in (factor_path, extra):
        if source.exists():
            side = read_frame(source, path.stem)
            cols = [c for c in OPTIONAL if c in side]
            if not cols:
                raise ValueError(f"No recognized supplemental columns in {source}")
            # Never splice individual values from different factor snapshots.
            bars[cols] = side[cols].reindex(bars.index)
    return bars.reset_index()


def calendar(paths, market, calendar_dir):
    if calendar_dir is not None:
        df = pd.read_csv(calendar_dir / f"{market}.csv", dtype=str)
        name = "cal_date" if "cal_date" in df else "trade_date"
        if "is_open" in df:
            df = df[df.is_open == "1"]
        days = set(df[name])
    else:
        # Union only local trading dates. A suspension of one stock does not
        # turn a seven-day market forecast into a weeks-long forecast.
        days = set()
        for path in paths:
            days.update(pd.read_csv(path, usecols=["trade_date"], dtype=str).trade_date)
    if not days:
        raise ValueError(f"Empty calendar for {market}")
    result = sorted(days)
    pd.to_datetime(result, format="%Y%m%d", errors="raise")
    return np.array(result, dtype=np.int32)


def cache_one(path, root, cache, strict, sessions):
    market, code = path.parent.name, path.stem
    extra = root / "daily_basic" / market / path.name
    factor_path = root / "adj_factor" / market / path.name
    fingerprint = hashlib.sha256(f"{VERSION}:{strict}".encode())
    fingerprint.update(sessions.tobytes())
    for source in (path, extra, factor_path):
        fingerprint.update(source.parent.parent.name.encode())
        if source.is_file():
            fingerprint.update(source.read_bytes())
    folder = cache / market / code / fingerprint.hexdigest()[:20]
    if not folder.exists():
        bars = read_bars(path, extra, factor_path)
        arrays, quality = build_arrays(bars, market, strict, sessions)
        info = dict(quality, code=code, market=market, observed_rows=len(bars),
                    first=int(arrays["dates"][0]), last=int(arrays["dates"][-1]),
                    samples=int(arrays["eligible"].sum()))
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            for name, values in arrays.items():
                np.save(Path(tmp) / f"{name}.npy", values, allow_pickle=False)
            (Path(tmp) / "info.json").write_text(json.dumps(info), encoding="utf8")
            Path(tmp).rename(folder)
    info = json.loads((folder / "info.json").read_text(encoding="utf8"))
    return dict(info, path=str(folder.relative_to(cache)))


def load_manifest(cache):
    data = json.loads((cache / "manifest.json").read_text(encoding="utf8"))
    if (data["version"] != VERSION or data["feature_names"] != FEATURE_NAMES
            or data["horizons"] != HORIZONS or data["z_windows"] != list(Z_WINDOWS)):
        raise ValueError("Training cache is incompatible. Run stock_network.prepare again.")
    return [dict(r, path=str((cache / r["path"]).resolve())) for r in data["records"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/etf_stock_market"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--markets", choices=("CN", "HK"), nargs="+", default=["CN", "HK"])
    parser.add_argument("--codes", type=str.upper, nargs="+")
    parser.add_argument("--strict", action="store_true", help="Require turnover and factors for every observed bar")
    parser.add_argument("--calendar-dir", type=Path, help="CN.csv and/or HK.csv instead of local date unions")
    args = parser.parse_args(argv)
    groups = {}
    for market in dict.fromkeys(args.markets):
        paths = sorted((args.root / "daily" / market).glob("*.csv"))
        selected = [p for p in paths if not args.codes or p.stem in args.codes]
        if selected:
            groups[market] = selected
    missing = set(args.codes or []) - {p.stem for paths in groups.values() for p in paths}
    if missing or not groups:
        parser.error(f"No matching local daily bars for {sorted(missing) or args.markets}")
    records, totals = [], Counter()
    for market, paths in groups.items():
        sessions = calendar(paths, market, args.calendar_dir)
        print(f"{market}: {len(paths)} stocks, {len(sessions)} market sessions", flush=True)
        for i, path in enumerate(paths, 1):
            try:
                record = cache_one(path, args.root, args.cache, args.strict, sessions)
            except (OSError, KeyError, ValueError) as exc:
                parser.error(f"{path}: {exc}")
            for name in ("samples", "missing_turnover", "pre_close_links", "absent_sessions", "invalid_ohlc"):
                totals[name] += record[name]
            records.append(record)
            if i % 100 == 0:
                print(f"{market}: {i}/{len(paths)} stocks, {totals['samples']} anchors", flush=True)
    if not totals["samples"]:
        parser.error("No training samples. Need 30 observed bars plus a seven-session forecast window.")
    data = dict(version=VERSION, feature_names=FEATURE_NAMES, horizons=HORIZONS,
                z_windows=Z_WINDOWS, strict=args.strict, totals=totals, records=records)
    dest = args.cache / "manifest.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=args.cache, encoding="utf8", delete=False) as tmp:
        json.dump(data, tmp, indent=2)
    Path(tmp.name).replace(dest)
    print(f"{dest}: {len(records)} stocks, {len(FEATURE_NAMES)} features, {dict(totals)}")
    if totals["missing_turnover"]:
        print("Missing turnover: forward-filled where possible, otherwise masked neutral values.")
    if any(r["market"] == "HK" and r["pre_close_links"] for r in records):
        print("HK: approximate adjustment from pre_close. Use supplemental factors for accurate adjustments.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
