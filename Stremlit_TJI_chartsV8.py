# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "streamlit==1.68.0",
#     "pandas==3.1.2",
#     "numpy==2.5.5",
#     "plotly==7.2.0",
#     "streamlit-aggrid==1.2.1.post2",
# ]
# ///
"""
TJI sector dashboard (V8)
=========================
Compares the custom TJI_* sector indices with the Nifty 50.

Run:   streamlit run "Stremlit_TJI_charts V8.py"
       or, letting uv install everything:  uv run --no-project --python 3.14 --with-requirements "Stremlit_TJI_charts V8.py" streamlit run "Stremlit_TJI_charts V8.py"
Test:  python "Stremlit_TJI_charts V8.py" --test

One file, in this order: data and calculations, look and feel, shared state, controls, pages, self-test.
Needs Python 3.14 and the packages in requirements.txt:  pip install -r requirements.txt
Saved views, alert rules and the usage log use the same files as V6 and V7.
"""
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import uuid
import zipfile
from datetime import UTC, datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from st_aggrid import AgGrid, JsCode, StAggridTheme
from streamlit import config as st_config

# ══════════════════════════════════════════════════════════════════════════════
# Data and calculations (no Streamlit in this part)
# ══════════════════════════════════════════════════════════════════════════════
HERE = Path(__file__).resolve().parent
BASE_URL = "https://raw.githubusercontent.com/rizwan236/Streamlit_backtester/main/"
PRICES_URL = BASE_URL + "combined_ticker_data.pkl.gz"
INDEX_URL = BASE_URL + "index_constituents.csv"
CACHE_PATH = Path(tempfile.gettempdir()) / "tji_dashboard_prices.npz"
INDEX_CACHE_PATH = CACHE_PATH.with_name("tji_dashboard_sectors.csv")
STORE_PATH = Path(os.environ.get("TJI_STORE_PATH", HERE / "tji_store.json"))
LOG_PATH = Path(os.environ.get("TJI_LOG_PATH", HERE / "tji_usage_log.jsonl"))

IST = timezone(timedelta(hours=5, minutes=30))
BENCHMARK = "^NSEI"
TJI_PREFIX = "TJI_"
BASE = "Close_Base1000"


class Metric(NamedTuple):
    label: str
    help: str
    midpoint: float | None = None  # value that means "neutral"; the heatmap colours diverge from it


METRICS: dict[str, Metric] = {
    BASE: Metric("Price (base 1000)", "Every line starts at 1,000, so you can compare growth directly."),
    "Close": Metric("Price (index level)", "The original index level, not rebased."),
    "Stock_Cumulative_Return": Metric("Cumulative return", "Cumulative return as supplied in the data file."),
    "MRP": Metric("Relative strength (MRP)", "Strength against the Nifty 50. Above 1 is ahead of Nifty, below 1 is behind.", 1.0),
    "MRP13": Metric("Relative strength (MRP13)", "MRP with parameter 13. Above 1 is ahead of Nifty.", 1.0),
    "MRP25": Metric("Relative strength (MRP25)", "MRP with parameter 25. Above 1 is ahead of Nifty.", 1.0),
    "DD": Metric("Drawdown (points)", "Points below the previous peak. 0 means at the peak."),
    "DD_PCT": Metric("Drawdown (%)", "Percent below the previous peak. 0 means at the peak."),
    "OBV": Metric("On-balance volume", "Running total of volume: added on up days, subtracted on down days.", 0.0),
    "AD": Metric("Accumulation / distribution", "Running volume weighted by where each close sits in the day's range.", 0.0),
    "Beta": Metric("Beta", "Sensitivity to the market, as supplied in the data file.", 1.0),
    "Score": Metric("Score", "Your composite score. The latest value drives ranking, the score filter and alerts."),
    "SMA_200C": Metric("200-day average", "Average close over the last 200 sessions."),
    "RS": Metric("Relative strength (RS)", "Strength against the Nifty 50."),
    "niftyClose": Metric("Nifty 50 close", "Close of the Nifty 50."),
}
RSI = "avgRSI"
CANDLE = ["Open", "High", "Low", "Close"]
COLUMNS = [*METRICS, RSI, "Volume", "Open", "High", "Low"]  # those after METRICS are not offered as measures
# The data file writes 0 for these until enough history exists. Those zeros are "not computed".
WARMUP_ZERO = {RSI, "Stock_Cumulative_Return", "MRP", "MRP13", "MRP25", "Beta", "Score", "SMA_200C", "RS"}


class DataLoadError(Exception):
    """Carries a message that is safe to show to the user."""


class Market(NamedTuple):
    panels: dict[str, pd.DataFrame]  # metric -> Date x Symbol. Shared between users: never mutate.
    checked_at: datetime
    warning: str = ""

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.panels["Close"].index

    @property
    def symbols(self) -> pd.Index:
        return self.panels["Close"].columns


# ── Loading ───────────────────────────────────────────────────────────────────
def _download(url: str, etag: str = "") -> tuple[bytes | None, str]:
    """(body, etag). Body is None when the server says our copy is still current."""
    headers = {"User-Agent": "tji-dashboard", **({"If-None-Match": etag} if etag else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
            return resp.read(), resp.headers.get("ETag", "")
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return None, etag
        raise


def build_panels(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Long price table -> one Date x Symbol table per metric."""
    if not isinstance(df, pd.DataFrame):
        raise DataLoadError("The price file did not contain a table.")
    missing = [c for c in ("Date", "Symbol", "Close") if c not in df.columns]
    if missing:
        raise DataLoadError(f"The price file is missing: {', '.join(missing)}.")

    names = df["Symbol"].astype("string").str.strip()
    keys = pd.DataFrame({"Date": pd.to_datetime(df["Date"], errors="coerce").dt.normalize(), "Symbol": names})
    keep = (keys.notna().all(axis=1) & (names != "").fillna(False) & ~keys.duplicated(keep="last")).to_numpy()
    if not keep.any():
        raise DataLoadError("The price file has no usable rows.")
    rows, dates = pd.factorize(keys["Date"][keep], sort=True)
    cols, symbols = pd.factorize(keys["Symbol"][keep].astype(str), sort=True)

    dates = pd.DatetimeIndex(dates, name="Date").as_unit("ns")  # one precision, whether downloaded or read from the saved copy
    panels = {}
    for metric in COLUMNS:
        if metric not in df.columns:
            continue
        grid = np.full((len(dates), len(symbols)), np.nan)
        grid[rows, cols] = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype="float64")[keep]
        if metric in CANDLE:
            grid[~(grid > 0)] = np.nan
        elif metric in WARMUP_ZERO:
            grid[~np.maximum.accumulate(np.nan_to_num(grid) != 0, axis=0)] = np.nan  # zeros before a symbol's first value
        panels[metric] = pd.DataFrame(grid, index=dates, columns=symbols)
    return panels


def _read_cache(path: Path) -> tuple[dict[str, pd.DataFrame], str] | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            if list(z["schema"]) != COLUMNS:  # written by a version with other columns
                return None
            dates = pd.DatetimeIndex(z["dates"], name="Date")
            return ({m: pd.DataFrame(z["m_" + m], index=dates, columns=z["symbols"].astype(object))
                     for m in COLUMNS if "m_" + m in z.files}, str(z["etag"]))
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def _write_cache(path: Path, panels: dict[str, pd.DataFrame], etag: str) -> None:
    close = panels["Close"]
    tmp = path.with_suffix(".tmp.npz")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(tmp, schema=COLUMNS, etag=etag, dates=np.array(close.index, dtype="datetime64[ns]"),
                 symbols=np.array(list(close.columns)),
                 **{"m_" + m: p.to_numpy() for m, p in panels.items()})
        os.replace(tmp, path)
    except OSError:
        pass  # read-only disk: the app still works, it just downloads on each start


def load_market(path: Path = CACHE_PATH) -> Market:
    """Saved copy if it is still current, else a fresh download. Falls back to the saved copy offline."""
    saved = _read_cache(path)
    now = datetime.now(UTC)
    try:
        body, etag = _download(PRICES_URL, saved[1] if saved else "")
        if body is None:
            return Market(saved[0], now)
        panels = build_panels(pd.read_pickle(io.BytesIO(body), compression="gzip"))
    except Exception as exc:
        if saved:
            return Market(saved[0], now, f"Could not get new prices ({exc}). Showing the last saved copy.")
        if isinstance(exc, DataLoadError):
            raise
        raise DataLoadError(f"Could not download or read the price data ({exc}).") from exc
    _write_cache(path, panels, etag)
    return Market(panels, now)


class Index(NamedTuple):
    name: str
    stocks: list[str]


def parse_indices(table: pd.DataFrame) -> dict[str, Index]:
    """index_constituents.csv -> {symbol: (readable name, stocks)}. Placeholder rows without stocks are dropped."""
    table = table.rename(columns=lambda c: str(c).strip())
    stock_cols = sorted((c for c in table.columns if re.fullmatch(r"Stock\d+", c)), key=lambda c: int(c[5:]))
    if "Index" not in table.columns or not stock_cols:
        raise DataLoadError("index_constituents.csv needs an 'Index' column and Stock1, Stock2, … columns.")
    out: dict[str, Index] = {}
    for row in table.to_dict("records"):
        symbol = str(row["Index"]).strip()
        stocks = [str(row[c]).strip() for c in stock_cols if pd.notna(row[c])]
        stocks = list(dict.fromkeys(s for s in stocks if s and s.lower() != "nan"))
        if stocks and symbol not in out:
            long_name = row.get("Long_Name")
            out[symbol] = Index(readable_name(long_name if pd.notna(long_name) else symbol), stocks)
    return out


def load_indices(path: Path = INDEX_CACHE_PATH) -> dict[str, Index]:
    """A fresh download, or the saved copy when offline. A faulty new file is reported, not hidden by the old copy."""
    try:
        body = _download(INDEX_URL)[0]
    except Exception as exc:
        try:
            body = path.read_bytes()
        except OSError:
            raise DataLoadError(f"Could not download index_constituents.csv ({exc}).") from exc
    try:
        indices = parse_indices(pd.read_csv(io.BytesIO(body)))
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(f"Could not read index_constituents.csv ({exc}).") from exc
    try:
        path.write_bytes(body)
    except OSError:
        pass  # read-only disk: only offline use is lost
    return indices


def readable_name(text) -> str:
    name = re.sub(r"^TJI[ _]+", "", str(text).strip()) or str(text)
    return name[0].upper() + name[1:]


# ── Calculations ──────────────────────────────────────────────────────────────
def to_base(wide: pd.DataFrame) -> pd.DataFrame:
    """Each column rescaled to 1000 at its first value."""
    return wide / wide.bfill().iloc[0] * 1000.0 if len(wide) else wide


def moving_averages(close: pd.Series, windows: list[int]) -> pd.DataFrame:
    """Average close over the last n sessions, empty until n exist. Pass the full history, not just the period shown."""
    close = close.dropna()
    return pd.DataFrame({f"{n}-day average": close.rolling(n).mean() for n in windows}, index=close.index)


def scaled_to(line: pd.Series, price: pd.Series) -> pd.Series:
    """`line` on the scale of `price`, so that both start at the same value."""
    return line / line.bfill().iloc[0] * price.iloc[0]


def series(market: Market, metric: str, symbols, start=None, end=None, rebase: bool = True) -> pd.DataFrame:
    """Date x Symbol table of one metric inside [start, end], without empty columns."""
    panel = market.panels["Close" if metric == BASE else metric]
    wide = panel[[s for s in symbols if s in panel.columns]]
    if metric == BASE and not rebase:
        wide = to_base(wide)
    wide = wide.loc[start:end]
    if metric == BASE and rebase:
        wide = to_base(wide)
    return wide.dropna(axis=1, how="all")


def last_per_period(wide: pd.DataFrame, freq: str) -> pd.DataFrame:
    code = {"Weekly": "W", "Monthly": "M"}.get(freq)
    if not code:
        return wide
    out = wide.groupby(wide.index.to_period(code)).last()
    out.index = out.index.to_timestamp()
    return out


def latest(market: Market, metric: str) -> pd.Series:
    """Last known value per symbol."""
    panel = market.panels.get(metric)
    if panel is None:
        return pd.Series(np.nan, index=market.symbols)
    values = panel.to_numpy()
    last_row = len(values) - 1 - np.argmax(~np.isnan(values[::-1]), axis=0)  # an empty column gives its last row: NaN
    return pd.Series(values[last_row, np.arange(values.shape[1])], index=panel.columns)


def rank_by_score(market: Market, symbols) -> list[str]:
    """Highest latest Score first, missing scores last."""
    scores = latest(market, "Score").reindex(list(symbols))
    return list(scores.sort_values(ascending=False, kind="stable", na_position="last").index)


def gain(close: pd.DataFrame) -> pd.Series:
    """Percent change from each column's first price to its last."""
    return (close.ffill().iloc[-1] / close.bfill().iloc[0] - 1) * 100


def year_position(market: Market, symbols) -> pd.Series:
    """Latest close between the lowest (0) and highest (100) close of the last 52 weeks. A flat price has no range: NaN."""
    year = market.panels["Close"][symbols].loc[market.dates[-1] - pd.Timedelta(weeks=52):]
    return (year.ffill().iloc[-1] - year.min()) / (year.max() - year.min()) * 100


def trend_points(close: pd.DataFrame) -> list[list[float]]:
    """About 40 prices per column, for the mini charts."""
    thin = close.iloc[:: max(1, len(close) // 40)]
    return [column[~np.isnan(column)].tolist() for column in thin.to_numpy().T]


def summary(market: Market, symbols, start, end) -> pd.DataFrame:
    """One row per symbol: latest readings plus return and trend over the window."""
    close = series(market, "Close", symbols, start, end)
    out = pd.DataFrame({"Return": gain(close) if len(close) else np.nan},
                       index=close.columns)
    for metric in ("Score", "MRP", "DD_PCT", RSI):
        out[metric] = latest(market, metric).reindex(out.index)
    # These always end at the latest date, whatever the window.
    history, today = market.panels["Close"][out.index], market.dates[-1]
    out["Return1M"] = gain(history.loc[today - pd.DateOffset(months=1):])
    out["Return3M"] = gain(history.loc[today - pd.DateOffset(months=3):])
    out["Return6M"] = gain(history.loc[today - pd.DateOffset(months=6):])
    out["ReturnAll"] = gain(history)
    out["Year"] = year_position(market, out.index)
    out["Trend"] = trend_points(close)
    return out


def with_missing(table: pd.DataFrame, symbols) -> pd.DataFrame:
    """The summary table plus an empty row for every symbol it lacks."""
    out = table.reindex([*table.index, *(s for s in symbols if s not in table.index)])
    out["Trend"] = [trend if isinstance(trend, list) else [] for trend in out["Trend"]]
    return out


def correlation(close: pd.DataFrame, freq: str, method: str, min_obs: int) -> tuple[pd.DataFrame, int]:
    """(correlation of simple returns, number of returns in the longest series)."""
    wide = last_per_period(close, freq)
    returns = (wide / wide.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    return returns.corr(method=method, min_periods=int(min_obs)), int(returns.notna().sum().max())


def ahead_of_nifty(market: Market, symbols: list[str], sessions: int) -> pd.DataFrame:
    """Percent gained against the Nifty 50 over the previous `sessions`, for every day."""
    close = market.panels["Close"].ffill()
    ratio = close[symbols].div(close[BENCHMARK], axis=0)
    return (ratio / ratio.shift(sessions) - 1) * 100


def phase(strength: float, recent: float) -> str:
    if strength >= 0:
        return "Leading" if recent >= 0 else "Weakening"
    return "Improving" if recent >= 0 else "Lagging"


def movers(strength: pd.DataFrame, recent: pd.DataFrame, sessions: int) -> pd.DataFrame:
    """Rank by strength now, places gained since `sessions` ago, and phase. Best rank first."""
    ranks = strength.rank(axis=1, ascending=False, method="min")
    out = pd.DataFrame({"Rank": ranks.iloc[-1], "Moved": ranks.iloc[-1 - sessions] - ranks.iloc[-1],
                        "Strength": strength.iloc[-1], "Recent": recent.iloc[-1]}).dropna(subset=["Rank", "Recent"])
    out["Phase"] = [phase(a, b) for a, b in zip(out["Strength"], out["Recent"], strict=True)]
    return out.sort_values("Rank")


def traded_lakh(market: Market, sessions: int = 20) -> pd.Series:
    """Rupees traded on a typical day, in lakh. The median, so one busy day cannot hide a thinly traded stock."""
    if "Volume" not in market.panels:
        return pd.Series(np.nan, index=market.symbols)
    value = market.panels["Close"].iloc[-sessions:] * market.panels["Volume"].iloc[-sessions:]
    return value.fillna(0).median() / 1e5


def screen(market: Market, symbols: list[str], score=None, strength=None, drawdown=None, rsi=(0, 100),
           traded=None) -> pd.DataFrame:
    """Latest readings of the symbols that pass every filter. None means the filter is off."""
    out = pd.DataFrame({**{c: latest(market, c) for c in ("Close", "Score", "MRP", "DD_PCT", RSI)},
                        "Traded": traded_lakh(market)}).loc[symbols]
    keep = pd.Series(True, index=out.index)
    if score is not None:
        keep &= out["Score"] >= score
    if strength is not None:
        keep &= out["MRP"] >= strength
    if drawdown is not None:
        keep &= out["DD_PCT"] <= drawdown
    if traded is not None:
        keep &= out["Traded"] >= traded
    if tuple(rsi) != (0, 100):
        keep &= out[RSI].between(*rsi)
    return out[keep].sort_values("Score", ascending=False, na_position="last")


def describe_alert(rule: dict) -> str:
    scope = "all sectors" if rule.get("scope", "all") == "all" else "selected sectors"
    return f"Score crosses {rule['direction']} {rule['threshold']:g} within {rule['lookback']} sessions, {scope}"


def evaluate_alerts(scores: pd.DataFrame, rules: list[dict], selected: list[str]) -> pd.DataFrame:
    """Most recent crossing per rule and symbol. `scores` is Date x Symbol for all sectors."""
    rows, dates = [], scores.index
    known = {}  # symbol -> (positions of its scores, the scores)
    for sym, column in zip(scores.columns, scores.to_numpy().T, strict=True):
        at = np.flatnonzero(~np.isnan(column))
        known[sym] = at, column[at]
    for rule in rules:
        threshold, above = rule["threshold"], rule["direction"] == "above"
        for sym in known if rule.get("scope", "all") == "all" else [s for s in selected if s in known]:
            at, values = known[sym]
            tail = values[-(rule["lookback"] + 1):]
            prev, now = tail[:-1], tail[1:]
            hits = np.flatnonzero((prev < threshold) & (now >= threshold) if above else (prev > threshold) & (now <= threshold))
            if hits.size:
                pos, ago = hits[-1], int(now.size - 1 - hits[-1])
                rows.append({"Symbol": sym, "Rule": describe_alert(rule), "Crossed on": dates[at[-1 - ago]].date(),
                             "Sessions ago": ago, "Before": prev[pos], "On the day": now[pos], "Latest": values[-1]})
    out = pd.DataFrame(rows, columns=["Symbol", "Rule", "Crossed on", "Sessions ago", "Before", "On the day", "Latest"])
    return out.sort_values(["Sessions ago", "Symbol"], ignore_index=True)


# ── Saved views, alert rules, usage log ───────────────────────────────────────
_STORE_LOCK = threading.Lock()


def _clean_rule(rule) -> dict | None:
    """The rule with real numbers in it ("1.5" becomes 1.5), or None if it cannot be used."""
    try:
        out = {**rule, "threshold": float(rule["threshold"]), "lookback": int(rule["lookback"])}
        usable = out["id"] and out["direction"] in ("above", "below") and math.isfinite(out["threshold"]) and out["lookback"] >= 1
        return out if usable else None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def load_store(path: Path = STORE_PATH) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    presets, alerts = data.get("presets"), data.get("alerts")
    return {"presets": {k: v for k, v in presets.items() if isinstance(v, dict)} if isinstance(presets, dict) else {},
            "alerts": [r for r in map(_clean_rule, alerts) if r] if isinstance(alerts, list) else []}


def update_store(change, session_store: dict, path: Path = STORE_PATH) -> tuple[dict, bool]:
    """Apply `change(store)` to what is on disk now, so two open sessions cannot erase each other's edits.

    Returns (store, saved). If the file cannot be read or written, the change stays in this session only.
    """
    with _STORE_LOCK:
        try:
            if path.exists():
                json.loads(path.read_text(encoding="utf-8"))  # damaged file: don't overwrite it
            store = load_store(path)
            change(store)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            return store, True
        except (OSError, ValueError):
            change(session_store)
            return session_store, False


def log_event(session: str, event: str, **props) -> None:
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "sid": session, "event": event, **props}
    try:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass  # logging must never break the app


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    records = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines()[-50_000:]:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
    except OSError:
        pass
    df = pd.DataFrame(records, columns=list(dict.fromkeys(["ts", "sid", "event", "view", "metric", "index", "error",
                                                           *(k for r in records for k in r)])))
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True, format="ISO8601").dt.tz_convert(IST)
    df["view"] = df["view"].astype("string").str.replace(r"^\W+", "", regex=True)  # V6 names had emoji
    return df.dropna(subset=["ts"])


# ══════════════════════════════════════════════════════════════════════════════
# Look and feel
# ══════════════════════════════════════════════════════════════════════════════
INK, PANEL, LINE, TEXT, MUTED, ACCENT = "#111A24", "#1A2633", "#2C3B4B", "#E9EFF5", "#A3B4C5", "#F2B33D"
FONT = "Anek Latin"
THEME = {
    "base": "dark", "primaryColor": ACCENT, "backgroundColor": INK, "secondaryBackgroundColor": PANEL,
    "textColor": TEXT, "borderColor": LINE, "linkColor": ACCENT, "baseRadius": "6px", "showWidgetBorder": True,
    "font": f"{FONT}, sans-serif:https://fonts.googleapis.com/css2?family=Anek+Latin:wght@400;500;600;700&display=swap",
    "headingFontSizes": ["2rem", "1.4rem", "1.15rem"], "headingFontWeights": [600, 600, 600],
    "dataframeHeaderBackgroundColor": PANEL, "paddingTop": "1rem",
}
# Checked for colour-blind separation and contrast on INK. The order matters: don't shuffle or extend it.
LINE_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
CONTEXT_LINE = "#4A5D70"
UP, DOWN = "#0aac23", "#eb6263"
AVERAGES = {20: "#d28e05", 50: "#9887ef", 200: "#338ced"}  # days: colour, none of them close to a candle's
DIVERGING = [[0, "#eb6263"], [0.5, "#2C3B4B"], [1, "#338ced"]]
SEQUENTIAL = [[0, "#16304D"], [0.5, "#2370cd"], [1, "#cce3fd"]]

# What the theme cannot reach: calm chips in the sector picker, and dark text on primary buttons.
CSS = f"""<style>
[data-testid="stMultiSelectTagsContainer"] [data-tag] {{ background-color: {LINE} !important; color: {TEXT} !important; }}
[data-testid^="stBaseButton-primary"], [data-testid^="stBaseButton-primary"] * {{ color: {INK} !important; }}
</style>"""

STRENGTH_WINDOWS = {"3 months": 63, "6 months": 126}
RECENT_WINDOWS = {"1 week": 5, "2 weeks": 10, "1 month": 21}
PERIODS = {"1M": 1, "3M": 3, "6M": 6, "All": None, "Custom": None}
RSI_HELP = "Average RSI, as supplied in the data file. Below 30 is often called oversold, above 70 overbought."
HEATMAP_SKIP = {BASE, "Close", "niftyClose"}
# How a control keeps its value. LINK also puts it in the page address, so a refresh or a shared link restores it.
LINK = {"bind": "query-params"}
KEEP = {"persist_state": "session"}

PAGES = {"Compare": "show_chart", "Rotation": "cycle", "Stocks": "account_tree", "Screener": "filter_alt",
         "Price chart": "candlestick_chart", "Heatmap": "grid_on", "Correlation": "join_inner", "Alerts": "notifications", "Usage": "bar_chart"}  # name: icon


def apply_theme() -> None:
    """Set the theme from this file. The browser gets it with the next run, hence the rerun."""
    if st_config.get_option("theme.primaryColor") != ACCENT:
        for key, value in THEME.items():
            st_config.set_option(f"theme.{key}", value)
        # Name the pages before the rerun, or a link to any page but the first would open the first one.
        st.navigation([st.Page(lambda: None, title=name, url_path=name.lower().replace(" ", "-"), default=name == "Compare") for name in PAGES],
                      position="hidden")
        st.rerun()


def number(v: float) -> str:
    if abs(v) >= 1e6:
        return f"{v / 1e6:,.1f}M"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"


def spread(values: list[float], gap: float, top: float) -> list[float]:
    """Label positions for `values` (sorted ascending), at least `gap` apart and not above `top`."""
    out: list[float] = []
    for v in values:
        out.append(max(v, out[-1] + gap) if out else v)
    for i in range(len(out) - 1, -1, -1):
        out[i] = min(out[i], top if i == len(out) - 1 else out[i + 1] - gap)
    return out


def color_slots(key: str, symbols: list[str]) -> dict[str, str]:
    """Colours for up to 8 symbols. A symbol keeps its colour for as long as it stays on the chart."""
    slots = {s: i for s, i in st.session_state.get(key, {}).items() if s in symbols}
    free = [i for i in range(len(LINE_COLORS)) if i not in slots.values()]
    for s in symbols:
        if s not in slots and free:
            slots[s] = free.pop(0)
    st.session_state[key] = slots
    return {s: LINE_COLORS[i] for s, i in slots.items()}


def figure(traces: list[dict], height: int, xaxis: dict, yaxis: dict, **layout) -> go.Figure:
    """Traces and layout go in as plain dicts, in one go: updating a finished Plotly figure is slow."""
    axis = dict(gridcolor=LINE, linecolor=LINE, zeroline=False, tickfont=dict(color=MUTED), automargin=True)
    return go.Figure(traces, dict(
        height=height, paper_bgcolor=INK, plot_bgcolor=INK, margin=dict(l=8, r=8, t=16, b=8),
        font=dict(family=f"{FONT}, sans-serif", size=14, color=TEXT),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(size=14, color=TEXT)),
        dragmode=False if on_phone() else "zoom",  # on a phone a swipe over the chart scrolls the page
        xaxis=axis | xaxis, yaxis=axis | yaxis) | {"showlegend": False} | layout)


def on_phone() -> bool:
    return "Mobi" in st.context.headers.get("User-Agent", "")


def nifty_marks(drawn: pd.Series, values: pd.Series) -> tuple[list[dict], list[dict], list[dict]]:
    """Notes, vertical lines and dots at the Nifty's high and low. `drawn` is the plotted line, `values` the numbers to name."""
    drawn = drawn.dropna()
    middle = drawn.index[0] + (drawn.index[-1] - drawn.index[0]) / 2
    notes, verticals, dots = [], [], []
    for word, when, row, color in (("high", drawn.idxmax(), 18, UP), ("low", drawn.idxmin(), 0, DOWN)):
        # Above the plot, on a row each so that close dates don't overlap, and growing away from the nearer edge.
        notes.append(dict(x=when, y=1, yref="paper", yanchor="bottom", yshift=row, showarrow=False,
                          xanchor="left" if when < middle else "right",
                          text=f"Nifty {word} {number(values[when])}, {day(when)}", font=dict(size=13, color=TEXT)))
        verticals.append(dict(type="line", x0=when, x1=when, y0=0, y1=1, yref="paper", layer="below",
                              line=dict(color=color, width=1.5, dash="dash")))
        dots.append(dict(type="scatter", x=[when], y=[drawn[when]], mode="markers", hoverinfo="skip", showlegend=False,
                         marker=dict(size=8, color="#FFFFFF", line=dict(color=INK, width=2))))
    return notes, verticals, dots


def end_labels(lines: list[tuple[str, str, float, float]], gap: float, top: float) -> list[dict]:
    """Names to the right of the plot, from (name, colour, height of the line's end, number to show)."""
    lines = sorted(lines, key=lambda line: line[2])
    return [dict(x=1, xref="paper", y=y, xanchor="left", xshift=8, showarrow=False, align="left",
                 text=f"<span style='color:{color}'>●</span> {name}  <span style='color:{MUTED}'>{number(value)}</span>")
            for (name, color, _, value), y in zip(lines, spread([float(line[2]) for line in lines], gap, top), strict=True)]


def candle_chart(prices: pd.DataFrame, averages: pd.DataFrame, name: str, nifty: pd.Series | None, phone: bool = False) -> go.Figure:
    """One stock: candles with its moving averages and, if given, the Nifty scaled to the same start. Volume is below."""
    days = prices.index
    rising = prices["Close"] >= prices["Open"]
    traces = [dict(type="candlestick", x=days, **{c.lower(): prices[c] for c in CANDLE}, name=name, yhoverformat=",.2f",
                   increasing=dict(line=dict(color=UP, width=1), fillcolor=UP), decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN))]
    last = prices["Close"].iloc[-1]
    notes, verticals, labels = [], [], [(name, UP if rising.iloc[-1] else DOWN, last, last)]
    heights = [prices["Low"].min(), prices["High"].max()]
    for n, color in AVERAGES.items():
        label = f"{n}-day average"
        if label not in averages or averages[label].isna().all():
            continue
        line = averages[label].dropna()
        traces.append(dict(type="scatter", x=line.index, y=line, name=label, mode="lines",
                           line=dict(color=color, width=2), hovertemplate="%{y:,.2f}"))
        labels.append((label, color, line.iloc[-1], line.iloc[-1]))
        heights += [line.min(), line.max()]
    if nifty is not None:
        drawn = scaled_to(nifty, prices["Close"])
        traces.append(dict(type="scatter", x=days, y=drawn, name="Nifty 50", mode="lines", customdata=nifty,
                           line=dict(color="#FFFFFF", width=1.6, dash="dot"), hovertemplate="%{customdata:,.2f}"))
        notes, verticals, dots = nifty_marks(drawn, nifty)
        traces += dots
        labels.append(("Nifty 50", "#FFFFFF", drawn.ffill().iloc[-1], nifty.ffill().iloc[-1]))
        heights += [drawn.min(), drawn.max()]
    if "Volume" in prices:
        traces.append(dict(type="bar", x=days, y=prices["Volume"], name="Volume", yaxis="y2", hovertemplate="%{y:,.0f}",
                           marker=dict(color=np.where(rising, UP, DOWN), opacity=0.6, line=dict(width=0))))
    lo, hi = min(heights), max(heights)
    pad = (hi - lo or hi) * 0.07
    if not phone:
        notes += end_labels(labels, (hi - lo + 2 * pad) / 18, hi + pad / 2)
    closed = pd.date_range(days[0], days[-1]).difference(days)  # no gaps for weekends and holidays
    return figure(traces, 660, dict(showgrid=False, hoverformat="%d %b %Y", anchor="y2", rangeslider=dict(visible=False),
                                    rangebreaks=[dict(values=closed.strftime("%Y-%m-%d").tolist())]),
                  dict(range=[lo - pad, hi + pad], nticks=7, domain=[0.24, 1]),
                  yaxis2=dict(domain=[0, 0.18], title=dict(text="Volume", font=dict(color=MUTED)), nticks=3, gridcolor=LINE,
                              zeroline=False, tickfont=dict(color=MUTED), automargin=True),
                  margin=dict(l=8, r=8 if phone else 185, t=44, b=8), annotations=notes, shapes=verticals, hovermode="x unified", bargap=0.2)


def line_chart(wide: pd.DataFrame, colors: dict[str, str], name_of, phone: bool = False) -> go.Figure:
    """Coloured lines are named at their right-hand end; the rest stay grey and show their name on hover.

    A phone is too narrow for names beside the plot, so it gets a legend below it instead.
    """
    ends = wide.ffill().iloc[-1]
    front = sorted((s for s in wide.columns if s in colors or s == BENCHMARK), key=lambda s: -ends[s])
    back = [s for s in wide.columns if s not in front]
    unified = not back
    traces, notes, verticals = [], [], []
    for s in back + front:
        is_bench = s == BENCHMARK
        traces.append(dict(
            type="scatter", x=wide.index, y=wide[s], name=name_of(s), mode="lines", showlegend=s not in back,
            line=dict(color="#FFFFFF" if is_bench else colors.get(s, CONTEXT_LINE),
                      width=1 if s in back else 2.2, dash="dot" if is_bench else "solid"),
            hovertemplate="%{y:,.2f}" if unified else "%{x|%d %b %Y}<br>%{y:,.2f}"))

    lo, hi = float(np.nanmin(wide.to_numpy())), float(np.nanmax(wide.to_numpy()))
    pad = (hi - lo or abs(hi) or 1) * 0.07
    if BENCHMARK in wide:
        notes, verticals, dots = nifty_marks(wide[BENCHMARK], wide[BENCHMARK])
        traces += dots
    if not phone:
        notes += end_labels([(name_of(s), "#FFFFFF" if s == BENCHMARK else colors[s], ends[s], ends[s]) for s in front],
                            (hi - lo + 2 * pad) / 21, hi + pad / 2)
    return figure(traces, 560, dict(showgrid=False, hoverformat="%d %b %Y"), dict(range=[lo - pad, hi + pad], nticks=7),
                  margin=dict(l=8, r=8 if phone else 185, t=44, b=8), annotations=notes, shapes=verticals, showlegend=phone,
                  legend=dict(orientation="h", y=-0.1), hovermode="x unified" if unified else "closest")


def rotation_chart(strength: pd.DataFrame, recent: pd.DataFrame, colors: dict[str, str], name_of,
                   long: str, short: str) -> go.Figure:
    """Every sector as a dot. Coloured ones are named and trail their last four weeks."""
    trail = range(-21, 0, 5)  # every fifth session, ending today
    now = pd.DataFrame({"x": strength.iloc[-1], "y": recent.iloc[-1]}).dropna()
    hover = f"%{{x:+.1f}}% against the Nifty over {long}<br>%{{y:+.1f}}% over {short}"
    grey = now.drop(index=[s for s in colors if s in now.index])
    traces = [dict(type="scatter", x=grey["x"], y=grey["y"], mode="markers", text=[name_of(s) for s in grey.index],
                   hovertemplate="<b>%{text}</b><br>" + hover + "<extra></extra>", marker=dict(size=8, color="#6B8299"))]
    notes, placed = [], []
    reach = (now.max() - now.min()) * [0.15, 0.06]  # names of dots closer than this would overlap, so they change side
    sides = ("top center", "bottom center", "middle right", "middle left")
    for s, color in colors.items():
        if s not in now.index:
            continue
        x, y = strength[s].iloc[trail], recent[s].iloc[trail]
        close_by = ((now.loc[placed] - now.loc[s]).abs() < reach).all(axis=1).sum()
        placed.append(s)
        traces.append(dict(type="scatter", x=x, y=y, mode="lines+markers", line=dict(color=color, width=1.5),
                           marker=dict(size=4, color=color), opacity=0.6, hoverinfo="skip"))
        traces.append(dict(type="scatter", x=x.iloc[-1:], y=y.iloc[-1:], mode="markers+text", text=[name_of(s)],
                           textposition=sides[close_by % 4], textfont=dict(color=TEXT, size=14),
                           hovertemplate="<b>%{text}</b><br>" + hover + "<extra></extra>",
                           marker=dict(size=14, color=color, line=dict(color=INK, width=2))))
    for word, x, y in (("Leading", 1, 1), ("Weakening", 1, 0), ("Improving", 0, 1), ("Lagging", 0, 0)):
        notes.append(dict(text=word, x=x, y=y, xref="paper", yref="paper", showarrow=False, font=dict(size=18, color=MUTED),
                          xanchor="right" if x else "left", yanchor="top" if y else "bottom"))
    axes = [dict(title=dict(text=f"Ahead of the Nifty over {window} (%)", font=dict(color=MUTED)),
                 zeroline=True, zerolinecolor=MUTED) for window in (long, short)]
    return figure(traces, 600, *axes, annotations=notes, hovermode="closest")


NAMES_AXIS = dict(type="category", dtick=1, tickfont=dict(color=MUTED, size=12))  # one label for every row or column


def heatmap(z: np.ndarray, x, y, midpoint: float | None, hover: str, height: int, limits=None, xaxis=None, **trace) -> go.Figure:
    if limits is None:  # ignore the most extreme 2% so that one outlier cannot wash out the rest
        if midpoint is None:
            limits = np.nanpercentile(z, [2, 98])
        else:
            reach = np.nanpercentile(np.abs(z - midpoint), 98) or 1
            limits = (midpoint - reach, midpoint + reach)
    cells = dict(type="heatmap", z=z, x=x, y=y, zmin=limits[0], zmax=limits[1], xgap=1, ygap=1, hovertemplate=hover,
                 colorscale=SEQUENTIAL if midpoint is None else DIVERGING,
                 colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=MUTED)))
    return figure([cells | trace], height, dict(showgrid=False) | (xaxis or {}), dict(showgrid=False, autorange="reversed") | NAMES_AXIS)


def show(fig: go.Figure, alt: str) -> None:
    st.plotly_chart(fig, theme=None, config={"displaylogo": False}, alt=alt)


@st.fragment  # the switch redraws only this part, not the chart above it
def show_numbers(wide: pd.DataFrame, name_of, key: str) -> None:
    if st.toggle("Show the numbers behind this chart", key=key, **KEEP):
        table = wide.rename(columns=name_of)
        table.index = table.index.date
        st.dataframe(table.iloc[::-1].round(3), alt="The numbers behind the chart above, newest first")


def open_sector(key: str, symbols: list[str], app: App) -> None:
    sector = symbols[st.session_state[key].row]
    st.session_state["index"] = sector
    st.switch_page(app.stocks_page, query_params={"index": app.name(sector)})  # the address holds the name, as the dropdown shows it


def sector_table(table: pd.DataFrame, app: App, key: str, alt: str, column_config: dict, column_order: list[str], **kwargs) -> None:
    """A table with a button in each sector's row that opens it on the Stocks page. Needs a "Symbol" column."""
    symbols = list(table["Symbol"])
    table = table.assign(Open=["View stocks" if s in app.sectors else None for s in symbols])
    button = st.column_config.ButtonColumn("Stocks", key=key, on_click=open_sector, args=(key, symbols, app))
    st.dataframe(table, hide_index=True, alt=alt, column_config=column_config | {"Open": button},
                 column_order=[column_order[0], "Open", *column_order[1:]], **kwargs)


# Cell drawing for the grids. Text goes in through textContent, never as HTML.
BAR_CELL = JsCode("""class {
  init(p) {
    this.gui = document.createElement('div');
    this.gui.style.cssText = 'display:flex;align-items:center;gap:8px;height:100%';
    if (p.value == null) return;
    const track = document.createElement('div'), fill = document.createElement('div'), text = document.createElement('span');
    track.style.cssText = 'flex:1;height:6px;border-radius:3px;background:' + p.track;
    fill.style.cssText = 'height:100%;border-radius:3px;background:' + p.color + ';width:' + Math.max(0, Math.min(100, p.value / p.top * 100)) + '%';
    text.textContent = p.valueFormatted;
    text.style.cssText = 'min-width:36px;text-align:right';
    track.append(fill);
    this.gui.append(track, text);
  }
  getGui() { return this.gui; }
  refresh() { return false; }
}""")
TREND_CELL = JsCode("""class {
  init(p) {
    this.gui = document.createElement('div');
    this.gui.style.height = '100%';
    const v = (p.value || '').split(',').map(Number), lo = Math.min(...v), hi = Math.max(...v);
    if (v.length < 2) { this.gui.textContent = p.value ? '' : 'No data'; return; }
    const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg'), line = document.createElementNS(ns, 'polyline');
    svg.setAttribute('viewBox', '0 0 100 30');
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.style.cssText = 'width:100%;height:100%;display:block';
    line.setAttribute('points', v.map((y, i) => i / (v.length - 1) * 100 + ',' + (26 - (y - lo) / (hi - lo || 1) * 22)).join(' '));
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', p.color);
    line.setAttribute('stroke-width', '1.5');
    line.setAttribute('vector-effect', 'non-scaling-stroke');
    svg.append(line);
    this.gui.append(svg);
  }
  getGui() { return this.gui; }
  refresh() { return false; }
}""")
OPEN_CELL = JsCode("""class {
  init(p) {
    this.gui = document.createElement(p.value ? 'button' : 'span');
    if (!p.value) return;
    this.gui.textContent = p.text || p.value;
    this.gui.style.cssText = 'all:unset;cursor:pointer;text-decoration:underline;color:' + p.color;
    this.gui.onfocus = () => { this.gui.style.outline = '2px solid ' + p.color; };
    this.gui.onblur = () => { this.gui.style.outline = ''; };
    this.gui.onclick = () => p.node.setSelected(true, true);
  }
  getGui() { return this.gui; }
  refresh() { return false; }
}""")


def number_column(field: str, label: str, decimals: int, help: str, sign: bool = False, unit: str = "", **extra) -> dict:
    plus = "(p.value > 0 ? '+' : '') + " if sign else ""
    return {"field": field, "headerName": label, "headerTooltip": help, "filter": "agNumberColumnFilter", "type": "rightAligned", "width": 94,
            "valueFormatter": JsCode(f"function(p) {{ return p.value == null ? '' : {plus}p.value.toFixed({decimals}) + '{unit}'; }}")} | extra


def bar_column(field: str, label: str, decimals: int, help: str, top: float, **extra) -> dict:
    return number_column(field, label, decimals, help, **extra) | {
        "cellRenderer": BAR_CELL, "cellRendererParams": {"color": ACCENT, "track": LINE, "top": float(top) if top > 0 else 1.0}, "width": 135}


def text_column(field: str, label: str, **extra) -> dict:
    return {"field": field, "headerName": label, "filter": "agTextColumnFilter", "width": 135} | extra


def year_column() -> dict:
    return bar_column("Year", "52-week position", 0, "Where the latest close sits between the lowest (0%) and highest (100%) close of the last "
                      "52 weeks. Newer listings use the history they have.", 100, unit="%")


def trend_column() -> dict:
    return {"field": "Trend", "headerName": "Price in period", "width": 105, "cellRenderer": TREND_CELL, "cellRendererParams": {"color": ACCENT},
            "filter": False, "sortable": False}


def show_grid(table: pd.DataFrame, columns: list[dict], decimals: dict[str, int], key: str, max_height: int = 500) -> pd.DataFrame | None:
    """Table with a filter (=, >, <, between, ...) in every column header. Returns the row whose button was clicked, if any.

    Call inside a fragment: every filter and sort reports back, so that leaving the page and returning restores them.
    """
    ss = st.session_state
    if f"grid_{key}" not in ss:  # the page was just opened. Afterwards the start state must not change, or the grid is rebuilt.
        ss[f"_grid_start_{key}"] = ss.get(f"_grid_state_{key}", {})
    table = table[[c["field"] for c in columns]].reset_index(drop=True)
    # The filters see the same rounded numbers as the reader, so "= 16.2" finds 16.2143.
    for column, places in decimals.items():
        table[column] = [round(v, places) for v in table[column].tolist()]  # same ties as the other pages; DataFrame.round differs
    table["Trend"] = [",".join(f"{y:.6g}" for y in trend) for trend in table["Trend"]]  # the grid cannot read list cells
    grid = AgGrid(
        table,
        gridOptions={"initialState": ss[f"_grid_start_{key}"], "columnDefs": columns, "rowHeight": 35, "headerHeight": 48, "tooltipShowDelay": 300,
                     "defaultColDef": {"floatingFilter": True, "resizable": True, "wrapHeaderText": True, "filterParams": {"buttons": ["reset"]}},
                     "rowSelection": {"mode": "singleRow", "checkboxes": False, "enableClickSelection": False}},
        height=min(max_height, max(360, 120 + 35 * len(table))), key=f"grid_{key}", update_on=["selectionChanged", "filterChanged", "sortChanged"], allow_unsafe_jscode=True,
        theme=StAggridTheme(base="quartz").withParams(
            backgroundColor=INK, foregroundColor=TEXT, headerBackgroundColor=PANEL, headerTextColor=MUTED, borderColor=LINE, accentColor=ACCENT,
            fontFamily="sans-serif", fontSize=13, browserColorScheme="dark", cellHorizontalPadding=8))
    if grid.grid_state:
        ss[f"_grid_state_{key}"] = {part: grid.grid_state[part] for part in ("filter", "sort") if grid.grid_state.get(part)}
    return grid.selected_rows


@st.fragment  # opening a sector must not redraw the chart above
def show_ranking(table: pd.DataFrame, app: App, first_column: str, key: str) -> None:
    table = table.sort_values("Score", ascending=False, na_position="last")
    table["Name"] = [app.name(s) for s in table.index]
    table["Symbol"] = table.index
    table["Open"] = [first_column == "Sector" and s in app.sectors for s in table.index]
    chosen = show_grid(table, [
        text_column("Name", first_column, pinned="left"),
        {"field": "Open", "headerName": "Stocks", "width": 95, "cellRenderer": OPEN_CELL, "cellRendererParams": {"color": TEXT, "text": "View stocks"},
         "filter": False, "sortable": False, "hide": first_column != "Sector"},
        bar_column("Score", "Score", 2, METRICS["Score"].help, table["Score"].max()),
        number_column("Return1M", "Return 1M", 1, "The last month, whatever period is chosen.", sign=True, unit="%"),
        number_column("Return3M", "Return 3M", 1, "The last 3 months, whatever period is chosen.", sign=True, unit="%"),
        number_column("Return6M", "Return 6M", 1, "The last 6 months, whatever period is chosen.", sign=True, unit="%"),
        number_column("ReturnAll", "Return full", 1, "From the first price in the data to the latest.", sign=True, unit="%"),
        number_column("MRP", "Strength vs Nifty", 2, METRICS["MRP"].help),
        number_column("DD_PCT", "Below peak", 1, METRICS["DD_PCT"].help, unit="%"),
        number_column(RSI, "avgRSI", 0, RSI_HELP),
        year_column(), trend_column(), text_column("Symbol", "Symbol", width=150),
    ], {"Score": 2, "Return1M": 1, "Return3M": 1, "Return6M": 1, "ReturnAll": 1, "MRP": 2, "DD_PCT": 1, RSI: 0, "Year": 0}, key)
    if chosen is not None and chosen["Open"].iloc[0]:
        sector = chosen["Symbol"].iloc[0]
        st.session_state["index"] = sector
        st.switch_page(app.stocks_page, query_params={"index": app.name(sector)})


# ══════════════════════════════════════════════════════════════════════════════
# Shared state: cached data, selection, saved views
# ══════════════════════════════════════════════════════════════════════════════
# After an hour the old prices keep showing while new ones load in the background, so nobody has to wait.
@st.cache_resource(ttl=3600, refresh_mode="background", show_spinner="Getting the latest prices. The first start takes about 20 seconds.")
def get_market(columns: tuple[str, ...]) -> Market:
    """`columns` is only a cache key: an app that keeps running while this file is updated must load newly used columns."""
    return load_market()


@st.cache_resource(ttl=3600, refresh_mode="background", show_spinner=False)
def get_indices() -> dict[str, Index]:
    return load_indices()


def log(event: str, **props) -> None:
    log_event(st.session_state["_sid"], event, **props)


def log_change(event: str, value) -> None:
    if st.session_state.get(f"_last_{event}") != value:
        st.session_state[f"_last_{event}"] = value
        log(event, **{event: value})


def refresh() -> None:
    get_market.clear()
    get_indices.clear()
    log("refresh")


def change_store(change) -> bool:
    st.session_state["store"], saved = update_store(change, st.session_state["store"])
    if not saved:
        st.toast(f"Could not write {STORE_PATH.name}. This change lasts until you close the tab.", icon=":material/warning:")
    return saved


def pick(symbols: list[str], event: str) -> None:
    st.session_state["selected"] = symbols
    log(event)


def save_view() -> None:
    ss = st.session_state
    name = ss["view_name"].strip()
    if not name or not ss["selected"]:
        st.toast("Type a name and select at least one sector first.", icon=":material/info:")
        return
    view = {"symbols": list(ss["selected"]), "metric": ss.get("metric", BASE)}
    if change_store(lambda s: s["presets"].update({name: view})):
        st.toast(f"Saved “{name}”.", icon=":material/check:")
    log("preset_save")


def open_view(sectors: list[str], metrics: list[str]) -> None:
    ss = st.session_state
    view = ss["store"]["presets"].get(ss["view_choice"])
    if not view:
        return
    wanted = view.get("symbols") or []
    ss["selected"] = [s for s in wanted if s in sectors]
    if view.get("metric") in metrics:
        ss["metric"] = view["metric"]
    if len(ss["selected"]) < len(wanted):
        st.toast(f"No longer in the data, so left out: {len(wanted) - len(ss['selected'])} of {len(wanted)} sectors.", icon=":material/info:")
    log("preset_load")


def delete_view() -> None:
    name = st.session_state["view_choice"]
    change_store(lambda s: s["presets"].pop(name, None))
    log("preset_delete")


def delete_rule(rule_id: str) -> None:
    change_store(lambda s: s.update(alerts=[r for r in s["alerts"] if r["id"] != rule_id]))
    log("alert_delete")


class App(NamedTuple):
    """What every page needs."""
    market: Market
    sectors: list[str]  # TJI_ symbols, best Score first
    metrics: list[str]
    names: dict[str, str]
    alerts: pd.DataFrame
    stocks_page: object = None
    chart_page: object = None

    def name(self, symbol: str) -> str:
        return self.names.get(symbol, symbol)

    @property
    def stocks(self) -> list[str]:
        """^ and TJI_ are indices; the suffix leaves out the odd ones such as BTC-USD."""
        return [s for s in self.market.symbols if s.endswith((".NS", ".BO")) and not s.startswith(("^", TJI_PREFIX))]


# ══════════════════════════════════════════════════════════════════════════════
# Controls
# ══════════════════════════════════════════════════════════════════════════════
def sector_controls(app: App) -> list[str]:
    """Sidebar sector picker. Returns the selected sectors that pass the score filter."""
    ss = st.session_state
    with st.sidebar:
        st.header("Sectors")
        st.caption(f"{len(app.sectors)} TJI sectors in total")
        n = st.number_input("How many to pick by score", 1, len(app.sectors), key="top_n", **KEEP)
        c_top, c_bottom = st.columns(2)
        ranked = [s for s in app.sectors if ss["_in_range"](s)]
        c_top.button(f"Top {n}", key="pick_top", on_click=pick, args=(ranked[:n], "top_n"), width="stretch")
        c_bottom.button(f"Bottom {n}", key="pick_bottom", on_click=pick, args=(ranked[-n:], "bottom_n"),
                        width="stretch")
        st.multiselect("Selected, best score first", app.sectors, format_func=app.name, key="selected",
                       placeholder="Search for a sector", **KEEP)
        c_all, c_none = st.columns(2)
        c_all.button("Select all", on_click=pick, args=(app.sectors, "select_all"), width="stretch")
        c_none.button("Clear", on_click=pick, args=([], "clear"), width="stretch")
        lo, hi = ss["_bounds"]
        st.slider("Only show scores between", lo, hi, step=0.01, key="score_range", **KEEP)

        with st.expander("Saved views", icon=":material/bookmark:"):
            saved = sorted(ss["store"]["presets"])
            if saved:
                if ss.get("view_choice") not in saved:
                    ss["view_choice"] = saved[0]
                st.selectbox("Open a saved view", saved, key="view_choice")
                a, b = st.columns(2)
                a.button("Open", on_click=open_view, args=(app.sectors, app.metrics), width="stretch")
                b.button("Delete", on_click=delete_view, width="stretch")
            with st.form("save_view", clear_on_submit=True, border=False):
                st.text_input("Save the current sectors and measure as", key="view_name", placeholder="Cyclicals")
                st.form_submit_button("Save view", on_click=save_view, width="stretch")

    shown = [s for s in app.sectors if s in ss["selected"] and ss["_in_range"](s)]
    hidden = len(ss["selected"]) - len(shown)
    if hidden:
        st.info(f"The score filter in the sidebar hides {hidden} of your {len(ss['selected'])} selected sectors.", icon=":material/filter_alt:")
    return shown


def prepare_sector_state(app: App) -> None:
    """Defaults for the sector controls, and clean-up after the data changes."""
    ss = st.session_state
    scores = latest(app.market, "Score").reindex(app.sectors)
    known = scores.dropna()
    lo = math.floor(known.min() * 100) / 100 if len(known) else 0.0
    hi = math.ceil(known.max() * 100) / 100 if len(known) else 1.0
    bounds = (lo, hi if hi > lo else lo + 1)
    if ss.get("_bounds") != bounds:
        ss["_bounds"] = ss["score_range"] = bounds
    if "selected" not in ss:
        ss["selected"] = app.sectors[:15]
    ss["selected"] = [s for s in ss["selected"] if s in app.sectors]
    ss["top_n"] = min(ss.get("top_n", 15), len(app.sectors))
    low, high = ss["score_range"]
    # A sector without a score is only filtered out once the range has been narrowed.
    ss["_in_range"] = lambda s: (low, high) == bounds if pd.isna(scores[s]) else low <= scores[s] <= high


def choice(label: str, options: list[str], key: str, start: str, **kwargs) -> str:
    """A few options, all visible, exactly one chosen."""
    return st.segmented_control(label, options, default=start, required=True, key=key, **LINK, **kwargs)


def dropdown(label: str, options: list, key: str, start, **kwargs):
    return st.selectbox(label, options, index=options.index(start) if start in options else 0, key=key, **LINK, **kwargs)


def period_control(market: Market) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Call inside a horizontal container."""
    ss = st.session_state
    first, last = market.dates[0], market.dates[-1]
    period = choice("Period", list(PERIODS), "period", "All")
    if period == "Custom":
        limits = first.date(), last.date()
        saved = ss.get("custom_dates", ())
        inside = tuple(min(max(d, limits[0]), limits[1]) for d in saved)
        if inside != tuple(saved):  # the data has moved on since these were chosen
            ss["custom_dates"] = inside
        chosen = st.date_input("From and to", value=limits, min_value=limits[0], max_value=limits[1], format="DD/MM/YYYY",
                               key="custom_dates", width=240, **LINK)
        # While the user is between the two clicks there is only a start date.
        return pd.Timestamp(chosen[0]) if chosen else first, pd.Timestamp(chosen[1]) if len(chosen) > 1 else last
    months = PERIODS[period]
    return max(first, last - pd.DateOffset(months=months)) if months else first, last


def rebase_control() -> bool:
    return st.toggle("Start at 1,000 in this period", value=True, key="rebase", **LINK,
                     help="On: every line starts at 1,000 on the first day of the period. "
                          "Off: lines started at 1,000 on the first day of all data.")


def day(ts) -> str:
    return f"{ts.day} {ts:%b %Y}"


# ══════════════════════════════════════════════════════════════════════════════
# Pages
# ══════════════════════════════════════════════════════════════════════════════
def page_compare(app: App) -> None:
    st.title("Sectors against the Nifty 50")
    lead = st.empty()
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        start, end = period_control(app.market)
        metric = dropdown("Measure", app.metrics, "metric", BASE, format_func=lambda m: METRICS[m].label, width=260)
        rebase = rebase_control() if metric == BASE else False
    log_change("metric", metric)
    shown = sector_controls(app)

    table = summary(app.market, [*app.sectors, BENCHMARK], start, end)
    if BENCHMARK in table.index and len(table) > 1:
        returns = table["Return"].drop(BENCHMARK).dropna()
        ahead = int((returns > table.at[BENCHMARK, "Return"]).sum())
        lead.markdown(f"Since {day(start)}, the Nifty 50 moved {table.at[BENCHMARK, 'Return']:+.1f}% "
                      f"and {ahead} of {len(returns)} sectors did better.")

    wide = series(app.market, metric, [*shown, BENCHMARK], start, end, rebase)
    if not shown:
        st.info("No sectors to show. Pick some in the sidebar, or press Top for the strongest ones.", icon=":material/info:")
    if wide.empty:
        st.warning(f"There is no {METRICS[metric].label} data in this period. Choose a longer period or another measure.")
    else:
        plotted = [s for s in shown if s in wide]
        colors = color_slots("_sector_colors", plotted)
        show(line_chart(wide, colors, app.name, on_phone()),
             f"{METRICS[metric].label} of the selected sectors and the Nifty 50 from {day(start)} to {day(end)}")
        st.caption(METRICS[metric].help)
        if len(plotted) > len(colors):
            st.caption(f"{len(colors)} sectors are coloured and named. The other {len(plotted) - len(colors)} are grey: "
                       "point at a line to see its name.")
        no_data = [app.name(s) for s in shown if s not in wide]
        if no_data:
            st.caption(f"No data in this period for {', '.join(no_data)}.")
        show_numbers(wide, app.name, "numbers_compare")

    if len(table):
        st.header("All sectors, best score first")
        show_ranking(table, app, "Sector", "sectors")


def page_stocks(app: App) -> None:
    st.title("Stocks inside a sector")
    try:
        indices = get_indices()
    except DataLoadError as exc:
        load_error(exc)
        return
    options = sorted(indices, key=lambda s: indices[s].name.lower())
    if not options:
        st.warning("index_constituents.csv lists no sectors with stocks.")
        return
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        sector = dropdown("Sector", options, "index", app.sectors[0], format_func=lambda s: indices[s].name, width=260)
        start, end = period_control(app.market)
        rebase = rebase_control()
    log_change("index", sector)

    stocks = indices[sector].stocks
    found = rank_by_score(app.market, [s for s in stocks if s in app.market.symbols and s != BENCHMARK])
    wide = series(app.market, BASE, [*found, sector, BENCHMARK], start, end, rebase)
    plotted = [s for s in found if s in wide]
    missing = [s for s in stocks if s not in wide]
    if not plotted:
        st.warning("None of this sector's stocks have prices in this period. Choose another sector or a longer period.")
        st.caption(f"Its stocks: {', '.join(missing)}.")
        return

    marked_key = f"marked_{sector}"
    st.session_state[marked_key] = [s for s in st.session_state.get(marked_key, plotted[:5]) if s in plotted]
    marked = st.multiselect("Highlight up to 8 stocks", plotted, key=marked_key, format_func=app.name,
                            max_selections=len(LINE_COLORS), placeholder="Choose stocks to colour and name", **KEEP)
    colors = color_slots(f"_colors_{sector}", marked)
    if sector in wide:
        colors[sector] = "#FFFFFF"  # solid white; the Nifty 50 is the dotted one
    show(line_chart(wide, colors, app.name, on_phone()),
         f"Prices of the {indices[sector].name} sector, its stocks and the Nifty 50 from {day(start)} to {day(end)}")
    if sector in wide:
        st.caption(f"The solid white line is the {indices[sector].name} sector. The dotted white line is the Nifty 50.")
    else:
        st.caption(f"The price file has no {indices[sector].name} sector prices in this period, so only its stocks are drawn.")
    if len(plotted) > len(marked):
        st.caption("Grey lines are the sector's other stocks. Point at a line to see its name.")
    if missing:
        st.caption(f"{len(missing)} of {len(stocks)} stocks have no price data in this period: {', '.join(missing)}. "
                   "They are at the end of the table.")
    show_numbers(wide, app.name, "numbers_stocks")

    st.header(f"{indices[sector].name} stocks, best score first")
    show_ranking(with_missing(summary(app.market, [*found, BENCHMARK], start, end), stocks), app, "Stock", sector)


def page_rotation(app: App) -> None:
    st.title("Where each sector is heading")
    lead = st.empty()
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        long = choice("Strength over", list(STRENGTH_WINDOWS), "rot_long", "3 months")
        short = choice("Recent change over", list(RECENT_WINDOWS), "rot_short", "2 weeks")
    shown = sector_controls(app)
    sessions = RECENT_WINDOWS[short]
    if BENCHMARK not in app.market.symbols or len(app.market.dates) <= STRENGTH_WINDOWS[long] + sessions:
        st.warning("This page needs Nifty 50 prices and a longer price history. Choose shorter windows.")
        return
    strength = ahead_of_nifty(app.market, app.sectors, STRENGTH_WINDOWS[long])
    recent = ahead_of_nifty(app.market, app.sectors, sessions)
    table = movers(strength, recent, sessions)
    counts = table["Phase"].value_counts()
    lead.markdown("Against the Nifty 50 right now: "
                  + ", ".join(f"{counts.get(p, 0)} {p.lower()}" for p in ("Leading", "Weakening", "Improving", "Lagging")) + ".")
    show(rotation_chart(strength, recent, color_slots("_sector_colors", shown), app.name, long, short),
         f"Each sector placed by how far it beat the Nifty 50 over {long} and over {short}")
    st.caption(f"Right of centre: the sector beat the Nifty over {long}. Above centre: it beat the Nifty over {short}. "
               "Sectors selected in the sidebar (up to 8) are coloured and trail their last four weeks. Point at a grey dot to see its name.")

    table.insert(0, "Name", [app.name(s) for s in table.index])
    table["Symbol"] = table.index
    st.header(f"Biggest movers in {short}")
    st.caption(f"Sectors are ranked by how far they beat the Nifty over {long}.")
    config = {
        "Name": st.column_config.TextColumn("Sector"),
        "Rank": st.column_config.NumberColumn("Rank now", format="%d"),
        "Moved": st.column_config.NumberColumn("Places moved", format="%+d"),
        "Phase": st.column_config.TextColumn("Phase"),
    }
    for column, title, rows in zip(st.columns(2), ("Climbing", "Falling"),
                                   (table[table["Moved"] > 0].nlargest(8, "Moved"), table[table["Moved"] < 0].nsmallest(8, "Moved")), strict=True):
        with column:
            st.subheader(title)
            if rows.empty:
                st.caption("No sector moved this way.")
            else:
                sector_table(rows, app, f"movers_{title}", f"Sectors {title.lower()} most in the ranking over {short}", column_config=config, column_order=list(config))


@st.fragment  # a changed filter reruns this page only, not the whole app
def page_screener(app: App) -> None:
    st.title("Find stocks")
    try:
        indices = get_indices()
    except DataLoadError:
        indices = {}  # only the Sectors column needs it
    stocks = app.stocks
    c1, c2, c3, c4, c5 = st.columns(5, vertical_alignment="bottom")
    score = c1.number_input("Score at least", value=None, step=0.1, key="scr_score", placeholder="Any", **LINK, help=METRICS["Score"].help)
    strength = c2.number_input("Strength vs Nifty at least", value=None, step=0.1, key="scr_mrp", placeholder="Any", **LINK,
                               help=f"{METRICS['MRP'].help} Measured since {day(app.market.dates[0])}.")
    drawdown = c3.number_input("Below peak at most (%)", min_value=0.0, value=None, step=5.0, key="scr_dd", placeholder="Any", **LINK,
                               help="10 keeps stocks within 10% of their highest close.")
    # On from the start: the top scores are mostly stocks that barely trade. Not value=10, which could never be cleared.
    st.session_state.setdefault("scr_traded", 10.0)
    traded = c4.number_input("Daily trade at least (₹ lakh)", min_value=0.0, value=None, step=10.0, key="scr_traded", placeholder="Any", **LINK,
                             help="Price × volume on a typical day: the median of the last 20 sessions. 1 lakh is ₹100,000. "
                                  "Clear the box to include stocks that barely trade.")
    rsi = c5.slider("avgRSI between", 0, 100, (0, 100), key="scr_rsi", **LINK, help=RSI_HELP)

    found = screen(app.market, stocks, score, strength, drawdown, rsi, traded)
    sectors_of: dict[str, list[str]] = {}
    for index in indices.values():
        for stock in index.stocks:
            sectors_of.setdefault(stock, []).append(index.name)
    found["Year"] = year_position(app.market, found.index)
    found["Sectors"] = [", ".join(sectors_of.get(s, [])) for s in found.index]
    table = found.rename(columns={"Close": "Price", "MRP": "Strength vs Nifty", "DD_PCT": "Below peak (%)",
                                  "Traded": "Daily trade (₹ lakh)", "Year": "52-week position (%)"}).round(
                                      {"Daily trade (₹ lakh)": 1, "52-week position (%)": 1})
    table.insert(0, "Stock", table.index)
    with st.container(horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"):
        st.markdown(f"**{len(table):,} of {len(stocks):,} stocks match**, best score first.")
        with st.container(horizontal=True, vertical_alignment="bottom", width="content"):
            start, end = period_control(app.market)  # only for the mini charts
        st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8-sig"), "tji_screener.csv", "text/csv",
                           icon=":material/download:", on_click="ignore", disabled=table.empty)
    if table.empty:
        st.info("No stock passes all the filters. Lower a minimum, or clear a box to switch that filter off.", icon=":material/info:")
        return
    close = app.market.panels["Close"][found.index].loc[start:end]
    price, trade = (JsCode("function(p) { return p.value == null ? '' : p.value.toLocaleString(undefined, "
                           f"{{minimumFractionDigits: {n}, maximumFractionDigits: {n}}}); }}") for n in (2, 1))
    show_found(app, found.assign(Stock=found.index, Trend=trend_points(close)), [
        text_column("Stock", "Stock", pinned="left", cellRenderer=OPEN_CELL, cellRendererParams={"color": TEXT},
                    headerTooltip="Click a stock to open its price chart."),
        number_column("Close", "Price", 2, "The latest close.", valueFormatter=price),
        number_column("Score", "Score", 2, METRICS["Score"].help),  # no bar: one extreme score would flatten all the others
        number_column("MRP", "Strength vs Nifty", 2, METRICS["MRP"].help),
        number_column("DD_PCT", "Below peak", 1, METRICS["DD_PCT"].help, unit="%"),
        number_column(RSI, "avgRSI", 0, RSI_HELP),
        number_column("Traded", "Daily trade (₹ lakh)", 1, "Price × volume on a typical day: the median of the last 20 sessions.",
                      valueFormatter=trade, width=110),
        year_column(), trend_column(), text_column("Sectors", "Sectors", width=240, tooltipField="Sectors"),
    ], {"Close": 2, "Score": 2, "MRP": 2, "DD_PCT": 1, RSI: 0, "Traded": 1, "Year": 0})


@st.fragment
def show_found(app: App, table: pd.DataFrame, columns: list[dict], decimals: dict[str, int]) -> None:
    chosen = show_grid(table, columns, decimals, "screener", max_height=640)
    if chosen is not None:
        stock = chosen["Stock"].iloc[0]
        st.session_state["stock"], st.session_state["chart_compare"] = stock, [BENCHMARK]
        st.switch_page(app.chart_page, query_params={"stock": stock})


def page_chart(app: App) -> None:
    st.title("Price chart")
    if not app.stocks:
        st.warning("The price file has no stocks.")
        return
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        stock = dropdown("Stock", app.stocks, "stock", app.stocks[0], width=260)
        start, end = period_control(app.market)
    options = [s for s in (BENCHMARK, *app.stocks) if s in app.market.symbols and s != stock]
    st.session_state["chart_compare"] = [s for s in st.session_state.get("chart_compare", [BENCHMARK]) if s in options]
    others = st.multiselect("Compare with up to 7 others", options, key="chart_compare", format_func=app.name,
                            max_selections=len(LINE_COLORS) - 1, placeholder="Choose stocks or the Nifty 50", **KEEP)
    log_change("stock", stock)

    wide = series(app.market, BASE if others else "Close", [stock, *others], start, end)
    missing = [app.name(s) for s in (stock, *others) if s not in wide]
    if wide.empty:
        st.warning("There are no prices in this period. Choose a longer period or another stock.")
        return
    panels = app.market.panels
    if stock in wide and set(others) <= {BENCHMARK} and all(c in panels for c in CANDLE):
        show_candles(app, stock, BENCHMARK in wide, start, end)
    else:
        colors = color_slots("_chart_colors", [s for s in wide if s != BENCHMARK])
        names = ", ".join(app.name(s) for s in wide)
        show(line_chart(wide, colors, app.name, on_phone()), f"Prices of {names} from {day(start)} to {day(end)}")
        if others:
            st.caption("Every line starts at 1,000, so you can compare growth directly.")
            late = [f"{app.name(s)} ({day(first)})" for s in wide if (first := wide[s].first_valid_index()) > wide.index[0]]
            if late:
                st.caption(f"Prices start later for {', '.join(late)}. These lines start at 1,000 on that day.")
        show_numbers(wide, app.name, "numbers_chart")
    if missing:
        st.caption(f"No prices in this period for {', '.join(missing)}.")


def show_candles(app: App, stock: str, with_nifty: bool, start, end) -> None:
    panels = app.market.panels
    prices = pd.DataFrame({c: panels[c][stock] for c in (*CANDLE, "Volume") if c in panels}).loc[start:end].dropna(subset=CANDLE)
    if prices.empty:
        st.warning("There are no open, high and low prices in this period. Choose a longer period or another stock.")
        return
    shown = st.pills("Moving averages", list(AVERAGES), selection_mode="multi", default=list(AVERAGES), key="chart_averages",
                     format_func=lambda n: f"{n}-day", help="Average closing price over the last 20, 50 or 200 trading days. "
                     "Click one to hide or show it.", **KEEP)
    history = moving_averages(panels["Close"][stock], sorted(shown))
    averages = history.reindex(prices.index)
    nifty = panels["Close"][BENCHMARK].reindex(prices.index) if with_nifty else None
    if nifty is not None and nifty.isna().all():
        nifty = None
    show(candle_chart(prices, averages, stock, nifty, on_phone()), f"Daily candles and volume of {stock} from {day(start)} to {day(end)}")
    st.caption(f"Prices are in rupees. {stock} changed {gain(prices[['Close']])['Close']:+.1f}% in this period. "
               "Green days closed at or above their opening price, red days below it.")
    if nifty is not None:
        st.caption("The dotted white line is the Nifty 50, scaled to start at the stock's first close. Its labels show the real index level.")
    for label in averages:
        first = history[label].first_valid_index()
        if first is None or first > prices.index[-1]:
            st.caption(f"There are not enough prices yet for the {label}.")
        elif first > prices.index[0]:
            st.caption(f"The {label} starts on {day(first)}, because it needs that many trading days of prices first.")
    table = prices.join(averages)
    show_numbers(table if nifty is None else table.assign(**{"Nifty 50": nifty}), str, "numbers_chart")


def page_heatmap(app: App) -> None:
    st.title("Heatmap over time")
    options = [m for m in app.metrics if m not in HEATMAP_SKIP]
    if not options:
        st.warning("The price file has no measures to draw here.")
        return
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        start, end = period_control(app.market)
        metric = dropdown("Measure", options, "hm_metric", "MRP", format_func=lambda m: METRICS[m].label, width=260)
        freq = choice("One column per", ["Daily", "Weekly", "Monthly"], "hm_freq", "Weekly",
                      format_func={"Daily": "Day", "Weekly": "Week", "Monthly": "Month"}.get)
        scope = choice("Sectors", ["All", "Selected"], "hm_scope", "All")
    shown = sector_controls(app)
    wide = series(app.market, metric, app.sectors if scope == "All" else shown, start, end)
    if wide.empty:
        st.info("Nothing to draw. Select sectors in the sidebar, or choose a longer period.", icon=":material/info:")
        return
    info = METRICS[metric]
    if info.midpoint is None:
        st.caption(f"{info.help} Lighter means higher.")
    else:
        st.caption(f"{info.help} Blue is above {info.midpoint:g}, red is below.")
    if metric == "Score":
        st.caption(f"The data file has scores from {day(app.market.panels['Score'].first_valid_index())} onwards.")
    wide = last_per_period(wide.dropna(how="all"), freq)
    show(heatmap(wide.T.to_numpy(), wide.index, [app.name(s) for s in wide.columns], info.midpoint,
                 f"<b>%{{y}}</b><br>%{{x|%d %b %Y}}<br>{info.label}: %{{z:,.2f}}<extra></extra>",
                 max(260, 19 * wide.shape[1] + 60)),
         f"{info.label} of each sector over time, one column per {freq.lower().removesuffix('ly').replace('dai', 'day')}")
    show_numbers(wide, app.name, "numbers_heatmap")


def page_correlation(app: App) -> None:
    st.title("Which sectors move together")
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        start, end = period_control(app.market)
        freq = choice("Returns", ["Daily", "Weekly"], "corr_freq", "Daily")
        method = choice("Method", ["pearson", "spearman"], "corr_method", "pearson", format_func=str.capitalize,
                        help="Pearson compares the size of moves. Spearman compares their rank, so outliers count less.")
        min_obs = st.number_input("Shared returns needed", 5, 500, 20, step=5, key="corr_min", width=180, **LINK,
                                  help="Pairs with fewer returns in common are left blank.")
    shown = sector_controls(app)
    if not shown:
        st.info("Select at least one sector in the sidebar. The Nifty 50 is always included.", icon=":material/info:")
        return
    close = series(app.market, "Close", [*shown, BENCHMARK], start, end)
    corr, count = correlation(close, freq, method, min_obs) if close.shape[1] else (pd.DataFrame(), 0)
    if not corr.notna().any().any():
        st.warning(f"This period has only {count} returns, and {min_obs} are needed. Choose a longer period or lower the number.")
        return
    names = [app.name(s) for s in corr.columns]
    st.caption(f"1 means two sectors always move together, 0 means no link, −1 means opposite. Based on {count} {freq.lower()} returns.")
    z = corr.to_numpy()
    text = {}
    if len(names) <= 20:
        text = dict(text=np.where(np.isnan(z), "", np.char.mod("%.2f", z.round(2) + 0.0)), texttemplate="%{text}")
    show(heatmap(z, names, names, 0, "%{y} and %{x}<br>Correlation: %{z:.2f}<extra></extra>",
                 int(min(1500, max(380, (44 if len(names) <= 20 else 18) * len(names) + 120))), limits=(-1, 1), xaxis=NAMES_AXIS, **text),
         f"How closely the {freq.lower()} returns of the selected sectors and the Nifty 50 move together")


def page_alerts(app: App) -> None:
    st.title("Score alerts")
    scores = app.market.panels.get("Score", pd.DataFrame()).reindex(columns=app.sectors).dropna(how="all")
    if scores.empty:
        st.warning("The price file has no scores yet, so alerts cannot be checked.")
        return
    st.markdown("Get flagged when a sector's score crosses a level. Rules are checked whenever this app is open; "
                f"it cannot notify you while it is closed. Scores are available from {day(scores.index[0])}.")
    rules = st.session_state["store"]["alerts"]
    if rules:
        if app.alerts.empty:
            st.success("No rule has been triggered.", icon=":material/check_circle:")
        else:
            st.header(f"{len(app.alerts)} triggered")
            table = app.alerts.assign(Symbol=app.alerts["Symbol"].map(app.name)).rename(columns={"Symbol": "Sector"})
            st.dataframe(table, hide_index=True, alt="Triggered alerts, most recent first", column_config={
                **{c: st.column_config.NumberColumn(format="%.2f") for c in ("Before", "On the day", "Latest")},
                "Crossed on": st.column_config.DateColumn(format="D MMM YYYY")})
        st.header("Your rules")
        for rule in rules:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.button("Delete", key=f"delete_{rule['id']}", icon=":material/delete:", on_click=delete_rule, args=(rule["id"],))
                st.markdown(describe_alert(rule))

    st.header("Add a rule")
    with st.form("alert_form"):
        c1, c2, c3, c4 = st.columns(4)
        direction = c1.selectbox("When the score crosses", ["above", "below"])
        threshold = c2.number_input("Level", value=round(float(scores.ffill().iloc[-1].median()), 2), step=0.1, format="%.2f")
        lookback = c3.number_input("Within the last (sessions)", 1, 60, 5)
        scope = c4.selectbox("Check", ["all", "selected"], format_func={"all": "All sectors", "selected": "Selected sectors"}.get)
        if st.form_submit_button("Add rule", type="primary"):
            rule = {"id": uuid.uuid4().hex[:8], "direction": direction, "threshold": float(threshold),
                    "lookback": int(lookback), "scope": scope}
            change_store(lambda s: s["alerts"].append(rule))
            log("alert_add")
            st.rerun()
    sector_controls(app)


def page_usage(app: App) -> None:
    st.title("How this app is used")
    st.markdown(f"Counts come from `{LOG_PATH.name}`, which stores random session codes and no personal data.")
    df = read_log()
    if df.empty:
        st.info("Nothing has been logged yet.", icon=":material/info:")
        return
    recent = df[df["ts"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sessions", df["sid"].nunique())
    c2.metric("Sessions in the last 7 days", recent["sid"].nunique())
    c3.metric("Events", len(df))
    st.header("Sessions per day")
    st.bar_chart(df.groupby(df["ts"].dt.date)["sid"].nunique().rename("Sessions"), height=240, color=LINE_COLORS[0], alt="Sessions per day")
    tables = [("Pages", "view", str), ("Measures", "metric", lambda m: METRICS[m].label if m in METRICS else m),
              ("Sectors opened", "index", app.name)]
    for column, (title, field, label) in zip(st.columns(3), tables, strict=True):
        counts = df.loc[df["event"] == field, field].dropna().map(label).value_counts().head(10)
        column.header(title)
        column.dataframe(counts.rename_axis("Name").reset_index(name="Times"), hide_index=True, alt=f"{title}, most used first")
    errors = df.loc[df["error"].notna(), ["ts", "error"]].tail(10)
    if len(errors):
        st.header("Recent errors")
        st.dataframe(errors, hide_index=True, alt="Recent errors")


# ══════════════════════════════════════════════════════════════════════════════
# App
# ══════════════════════════════════════════════════════════════════════════════
def load_error(exc: Exception) -> None:
    log("load_error", error=str(exc)[:200])
    st.error(f"{exc} This is usually a temporary network or GitHub problem.", icon=":material/cloud_off:")
    st.button("Try again", on_click=refresh, type="primary")


def main() -> None:
    st.set_page_config(page_title="TJI sectors", page_icon=":material/monitoring:", layout="wide")
    apply_theme()
    st.html(CSS)
    ss = st.session_state
    if "_sid" not in ss:
        ss["_sid"] = uuid.uuid4().hex[:12]
        ss["store"] = load_store()
        log("session_start")

    try:
        market = get_market(tuple(COLUMNS))
    except DataLoadError as exc:
        load_error(exc)
        return
    try:
        names = {s: i.name for s, i in get_indices().items()}
    except DataLoadError:
        names = {}  # the other pages work without it; the stocks page explains the problem
    sectors = rank_by_score(market, [s for s in market.symbols if s.startswith(TJI_PREFIX)])
    if not sectors:
        st.error(f"The price file has no {TJI_PREFIX} sectors, so there is nothing to show.")
        return
    app = App(market, sectors, [m for m in METRICS if m == BASE or m in market.panels],
              {**{s: readable_name(s) for s in sectors}, **names, BENCHMARK: "Nifty 50"}, pd.DataFrame())
    prepare_sector_state(app)
    if ss["store"]["alerts"] and "Score" in market.panels:
        app = app._replace(alerts=evaluate_alerts(market.panels["Score"][sectors], ss["store"]["alerts"], ss["selected"]))

    views = dict(zip(PAGES, (page_compare, page_rotation, page_stocks, page_screener, page_chart, page_heatmap,
                             page_correlation, page_alerts, page_usage), strict=True))
    titles = {"Alerts": f"Alerts ({len(app.alerts)})"} if len(app.alerts) else {}
    # `app` is looked up when the page runs, so it can be completed below.
    pages = {name: st.Page(lambda view=view: view(app), title=titles.get(name, name), icon=f":material/{PAGES[name]}:",
                           url_path=name.lower().replace(" ", "-"), default=name == "Compare") for name, view in views.items()}
    app = app._replace(stocks_page=pages["Stocks"], chart_page=pages["Price chart"])
    page = st.navigation(list(pages.values()), position="top")
    view_name = page.url_path.replace("-", " ").capitalize() or "Compare"
    st.set_page_config(page_title=f"{view_name} | TJI sectors")
    log_change("view", view_name)
    if market.warning:
        st.warning(market.warning, icon=":material/cloud_off:")
    page.run()

    with st.sidebar:
        checked = market.checked_at.astimezone(IST)
        st.caption(f"Prices up to {day(market.dates[-1])}. Last checked at {checked:%H:%M} IST, then hourly.")
        st.button("Check for new prices", on_click=refresh, icon=":material/refresh:", width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
# Self-test
# ══════════════════════════════════════════════════════════════════════════════
def self_test() -> None:
    from unittest import mock

    def patched(**kw):
        return mock.patch.dict(globals(), _download=mock.Mock(**kw))

    DAYS = pd.date_range("2026-01-01", periods=6)

    def long_table():
        rows = []
        for sym, closes, scores in [("TJI_A", [0, 50, 55, 60, 45, 66], [0, 0, 1.0, 2.0, 3.0, 2.5]),
                                    ("^NSEI", [100, 110, 120, 130, 140, 150], [0, 0, 1, 1, 1, 1])]:
            rows += [{"Date": d, "Symbol": f" {sym} ", "Close": c, "Score": s} for d, c, s in zip(DAYS, closes, scores, strict=True)]
        rows.append({"Date": DAYS[-1], "Symbol": "TJI_A", "Close": 70, "Score": 2.5})  # duplicate: last one wins
        rows.append({"Date": "bad", "Symbol": "TJI_A", "Close": 1, "Score": 1})
        return pd.DataFrame(rows).sample(frac=1, random_state=1).sort_values("Close", kind="stable")

    def market():
        return Market(build_panels(long_table()), None)

    def test_panels():
        m = market()
        assert list(m.symbols) == ["TJI_A", "^NSEI"] and len(m.dates) == 6
        assert np.isnan(m.panels["Close"]["TJI_A"].iloc[0])  # price 0 is missing
        assert m.panels["Close"]["TJI_A"].iloc[-1] == 70
        assert m.panels["Score"].iloc[:2].isna().all().all()  # warm-up zeros are missing, not scores
        late = pd.DataFrame({"Date": DAYS[:3].repeat(2), "Symbol": ["A", "B"] * 3, "Close": 1, "Score": [1, 0, 1, 0, 0, 2]})
        score = build_panels(late)["Score"]
        assert score["B"].isna().tolist() == [True, True, False] and score["A"].iloc[2] == 0  # per symbol; a later 0 is real

    def test_rebase_and_window():
        m = market()
        full = series(m, BASE, ["TJI_A", "GONE"], DAYS[3], DAYS[5], rebase=False)
        win = series(m, BASE, ["TJI_A"], DAYS[3], DAYS[5], rebase=True)
        assert list(full["TJI_A"].round(6)) == [1200, 900, 1400]
        assert win["TJI_A"].iloc[0] == 1000 and round(win["TJI_A"].iloc[-1], 4) == round(70 / 60 * 1000, 4)
        assert round(summary(m, ["TJI_A"], DAYS[3], DAYS[5]).loc["TJI_A", "Return"], 4) == 16.6667
        year = summary(m, ["TJI_A", "^NSEI"], DAYS[4], DAYS[4])["Year"]  # TJI_A: last 70, between 45 and 70
        assert year["TJI_A"] == 100 and year["^NSEI"] == 100
        old = pd.DataFrame({"A": [999, 10, 30, 15], "FLAT": 5.0}, index=pd.to_datetime(["2025-01-01", "2026-01-01", "2026-02-01", "2026-03-01"]))
        table = summary(Market({"Close": old}, None), ["A", "FLAT"], DAYS[0], DAYS[0])
        assert table.at["A", "Year"] == 25 and np.isnan(table.at["FLAT", "Year"])  # 999 is older than 52 weeks
        assert round(table.at["A", "Return1M"], 6) == -50 and round(table.at["A", "Return3M"], 6) == 50 and round(table.at["A", "ReturnAll"], 2) == -98.5
        assert summary(m, ["TJI_A"], pd.Timestamp("2027-01-01"), None).empty  # no trading days in the period
        smooth = moving_averages(pd.Series([1, np.nan, *range(2, 22)]), [20, 50])
        assert smooth["20-day average"].dropna().tolist() == [10.5, 11.5] and smooth["50-day average"].isna().all()
        assert scaled_to(pd.Series([np.nan, 50, 100]), pd.Series([10, 11, 12])).tolist()[1:] == [10, 20]
        gone = with_missing(summary(m, ["TJI_A"], DAYS[3], DAYS[5]), ["GONE", "TJI_A"])
        assert list(gone.index) == ["TJI_A", "GONE"] and gone.at["GONE", "Trend"] == [] and np.isnan(gone.at["GONE", "Score"])
        gaps = Market({"Close": pd.DataFrame({"A": [1, np.nan], "B": [np.nan] * 2}, index=DAYS[:2])}, None)
        assert latest(gaps, "Close")["A"] == 1 and np.isnan(latest(gaps, "Close")["B"])  # last known value, or none

    def test_alerts():
        scores = market().panels["Score"][["TJI_A"]]
        rule = {"id": "x", "direction": "above", "threshold": 0.5, "lookback": 5, "scope": "all"}
        assert evaluate_alerts(scores, [rule], []).empty  # V6 fired here: 0 (not computed) -> 1.0
        hit = evaluate_alerts(scores, [{**rule, "threshold": 2.8}], []).iloc[0]
        assert hit["Sessions ago"] == 1 and hit["Before"] == 2.0
        below = evaluate_alerts(scores, [{**rule, "direction": "below", "threshold": 2.8}], []).iloc[0]
        assert below["Sessions ago"] == 0
        assert evaluate_alerts(scores, [{**rule, "threshold": 2.8, "scope": "selected"}], []).empty

    def test_store_merges_sessions_and_keeps_damaged_file():
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.json"
            mine, theirs = load_store(path), load_store(path)
            update_store(lambda s: s["presets"].update(a={"symbols": []}), mine, path)
            store, saved = update_store(lambda s: s["presets"].update(b={"symbols": []}), theirs, path)
            assert saved and set(store["presets"]) == {"a", "b"}
            rule = {"id": "a", "direction": "above", "threshold": "1.5", "lookback": "5"}
            path.write_text(json.dumps({"alerts": [rule, {**rule, "threshold": "x"}, 7]}))
            assert load_store(path)["alerts"] == [{**rule, "threshold": 1.5, "lookback": 5}]
            path.write_text("{broken")
            store, saved = update_store(lambda s: s["presets"].update(c={"symbols": []}), store, path)
            assert not saved and "c" in store["presets"] and path.read_text() == "{broken"

    def test_cache_reuse_and_offline():
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c" / "p.npz"
            blob = Path(d) / "x.pkl.gz"
            long_table().to_pickle(blob)
            with patched(return_value=(blob.read_bytes(), "v1")):
                first = load_market(path)
            with patched(return_value=(None, "v1")):
                again = load_market(path)
                assert _download.call_args.args[1] == "v1"
            for k in first.panels:
                pd.testing.assert_frame_equal(first.panels[k], again.panels[k], check_freq=False, check_column_type=False)
            with patched(side_effect=OSError("offline")):
                assert "last saved copy" in load_market(path).warning
                try:
                    load_market(Path(d) / "none.npz")
                    raise AssertionError("expected DataLoadError")
                except DataLoadError:
                    pass

    def test_indices():
        t = pd.DataFrame({"Index": ["TJI_A", "TJI_xx"], "Long_Name": ["TJI leather", "TJI_xx"],
                          "Stock2": ["B.NS", None], "Stock1": ["A.NS", None], "Stock1 weight": [1, 1]})
        want = {"TJI_A": Index("Leather", ["A.NS", "B.NS"])}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "i.csv"
            with patched(return_value=(t.to_csv(index=False).encode(), "")):
                assert load_indices(path) == want
            with patched(side_effect=OSError("offline")):
                assert load_indices(path) == want
            with patched(return_value=(b"wrong,file", "")):
                try:
                    load_indices(path)
                    raise AssertionError("expected DataLoadError")
                except DataLoadError:
                    pass

    def test_usage_log():
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "log"
            path.write_text('5\nnot json\n{"ts": "2026-01-01T20:00:00.5+00:00", "sid": "a"}\n{"ts": "2026-01-02T10:00:00+00:00", "sid": "a"}')
            df = read_log(path)  # both time formats are kept, and 20:00 UTC is the next day in India
            assert len(df) == 2 and df["ts"].dt.day.tolist() == [2, 2]
            assert read_log(Path(d) / "none").empty

    def test_rotation_and_screener():
        days = pd.date_range("2026-01-01", periods=4)
        close = pd.DataFrame({"UP": [10, 10, 10, 20], "DOWN": [10, 20, 20, 10], "^NSEI": [100, 100, 100, 100]}, index=days, dtype=float)
        m = Market({"Close": close, "Score": close / 10, "DD_PCT": close * 0 + [0, 50, 0],
                    "Volume": close * 0 + [1e6, 0, 1]}, None)
        strength, recent = ahead_of_nifty(m, ["UP", "DOWN"], 2), ahead_of_nifty(m, ["UP", "DOWN"], 1)
        got = movers(strength, recent, 1)
        assert list(got.index) == ["UP", "DOWN"] and got.loc["UP", "Strength"] == 100 and got.loc["DOWN", "Recent"] == -50
        assert list(got["Moved"]) == [1, -1] and list(got["Phase"]) == ["Leading", "Lagging"]
        assert [phase(1, -1), phase(-1, 1)] == ["Weakening", "Improving"]
        assert list(screen(m, ["DOWN", "UP"]).index) == ["UP", "DOWN"]  # no filters: everything, best score first
        assert list(screen(m, ["DOWN", "UP"], drawdown=10).index) == ["UP"]
        assert list(screen(m, ["DOWN", "UP"], traded=100)["Traded"]) == [100]  # UP: median price 10 x 1,000,000
        assert screen(m, ["DOWN", "UP"], strength=1).empty  # unknown strength cannot pass a strength filter

    def test_labels_do_not_overlap():
        got = spread([1, 1.1, 5, 9.9], 1, 10)
        assert all(y - x >= 1 - 1e-9 for x, y in pairwise(got)) and got[-1] <= 10

    for name, fn in list(locals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
    else:
        main()
