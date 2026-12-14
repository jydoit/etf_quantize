"""Optional manual download of turnover and price adjustment factors for local stock bars.

Run python -m stock_network.supplement --markets CN HK --plan from the project root.
Each output is a complete snapshot for one symbol. Fetching its entire history
together avoids mixing HK adjustment factors normalized on different dates.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from etf_ingest import PERMISSION_ERROR, TushareClient, TushareRateLimitError, atomic_csv, windows
from tushare_etf_api import tushare_pro_from_env


# Tushare docs 32, 28, 339. CN turnover uses tradable shares, HK total shares.
APIS = {
    "CN": (("daily_basic", ("turnover_rate",)), ("adj_factor", ("adj_factor",))),
    "HK": (("hk_daily_adj", ("turnover_ratio", "adj_factor")),),
}
CODE = {"CN": re.compile(r"[0-9]{6}\.(SH|SZ|BJ)"), "HK": re.compile(r"[0-9]{5}\.HK")}
KEYS = ["ts_code", "trade_date"]


def keyed(frame: pd.DataFrame, code: str) -> pd.DataFrame:
    if frame.empty or not set(KEYS).issubset(frame) or not frame.ts_code.eq(code).all():
        raise ValueError(f"Missing data or unexpected ts_code for {code}")
    dates = frame.trade_date.astype(str)
    if dates.duplicated().any() or not dates.str.fullmatch("[0-9]{8}").all():
        raise ValueError(f"Duplicate or malformed trade_date for {code}")
    pd.to_datetime(dates, format="%Y%m%d", errors="raise")
    return frame.assign(trade_date=dates).set_index("trade_date").sort_index()


def validate(frame: pd.DataFrame, market: str) -> None:
    for _, fields in APIS[market]:
        for field in fields:
            values = pd.to_numeric(frame[field], errors="raise")
            if (not np.isfinite(values).all() or (values < 0).any()
                    or (field == "adj_factor" and (values == 0).any())):
                raise ValueError(f"Missing or invalid {field} on one or more local trading dates")


def fetch(client: TushareClient, market: str, code: str, dates: pd.Index) -> pd.DataFrame:
    first, last = (datetime.strptime(day, "%Y%m%d").date() for day in (dates[0], dates[-1]))
    result = pd.DataFrame({"ts_code": code}, index=dates)
    for method, fields in APIS[market]:
        parts = []
        # Each window contains at most 3650 calendar days and one row per day.
        for start, end in windows(first, last):
            lo, hi = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
            if dates.searchsorted(lo) == dates.searchsorted(hi, side="right"):
                continue
            batch = client.call(method, ts_code=code, start_date=lo, end_date=hi,
                                fields=",".join([*KEYS, *fields]))
            page = keyed(batch, code)
            if page.index[0] < lo or page.index[-1] > hi:
                raise ValueError(f"{method} returned dates outside {lo}-{hi}")
            parts.append(page[list(fields)])
        # Ignore extra dates e.g. factors reported while trading was suspended.
        result = result.join(pd.concat(parts, verify_integrity=True), how="left")
    validate(result, market)
    return result.reset_index()[[*KEYS, *result.columns[1:]]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/etf_stock_market"))
    parser.add_argument("--markets", nargs="+", choices=tuple(APIS), default=tuple(APIS))
    parser.add_argument("--codes", nargs="+", type=str.upper, help="Local symbols including exchange")
    parser.add_argument("--interval", type=float, default=1.3, help="Seconds between API calls")
    parser.add_argument("--refresh", action="store_true", help="Replace even complete snapshots")
    parser.add_argument("--plan", action="store_true", help="Inspect local files only")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be finite and non-negative")
    paths = [path for market in dict.fromkeys(args.markets)
             for path in sorted((args.root / "daily" / market).glob("*.csv"))
             if CODE[market].fullmatch(path.stem) and (not args.codes or path.stem in args.codes)]
    unmatched = set(args.codes or []) - {p.stem for p in paths}
    if unmatched or not paths:
        parser.error(f"No matching daily files for {sorted(unmatched) or args.markets} under {args.root}")

    client = None
    counts = Counter()
    blocked = set()
    for path in paths:
        market, code = path.parent.name, path.stem
        dest = args.root / "daily_basic" / market / path.name
        try:
            dates = keyed(pd.read_csv(path, dtype=str, usecols=KEYS), code).index
            if dest.exists():
                old = keyed(pd.read_csv(dest, dtype=str), code)
                if not args.refresh and dates.isin(old.index).all():
                    try:
                        validate(old, market)
                    except (ValueError, KeyError):
                        pass  # Incomplete snapshot. Rebuild the symbol in full.
                    else:
                        counts["cached"] += 1
                        continue
                dates = dates.union(old.index).sort_values()
            if market in blocked:
                counts["blocked"] += 1
                continue
            counts["planned"] += 1
            if args.plan:
                print(f"{market} {code} {dates[0]}-{dates[-1]} ({len(dates)} bars)")
                continue
            if client is None:
                try:
                    client = TushareClient(tushare_pro_from_env(), interval=args.interval)
                except (ImportError, RuntimeError) as exc:
                    parser.error(str(exc))
            frame = fetch(client, market, code, dates)
            atomic_csv(frame, dest)
            counts["saved"] += 1
            print(f"{market} {code} saved {len(frame)} rows", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            counts["failed"] += 1
            print(f"{market} {code} skipped: {exc}", file=sys.stderr, flush=True)
            if isinstance(exc, TushareRateLimitError) or PERMISSION_ERROR.search(str(exc)):
                blocked.add(market)
    print(f"Selected {len(paths)}, cached {counts['cached']}, planned {counts['planned']}, "
          f"saved {counts['saved']}, failed {counts['failed']}, blocked {counts['blocked']}")
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
