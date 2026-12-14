"""Compatibility entry point for local ETF PCF stock aggregation.

Use etf_pcf_stock_aggregate.py for new work. This entry point makes no
Tushare or other network requests and does not download daily prices.
"""

from etf_pcf_stock_aggregate import main


if __name__ == "__main__":
    raise SystemExit(main())
