# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "streamlit>=1.68.0",
#     "pandas",
#     "numpy",
#     "plotly",
#     "yfinance",  # optional: real prices
#     "openpyxl",  # optional: Excel report
#     "fpdf2",  # optional: PDF report
# ]
# ///
"""Lumpsum and SIP planner.

Run:         uv run Stremlit_SIP_lumpsum.py            (uv installs what the list above names)
             streamlit run Stremlit_SIP_lumpsum.py     (when those packages are already installed)
Self-check:  uv run Stremlit_SIP_lumpsum.py --check

Model
- SIP instalments go in at the START of each period; the first one at t=0.
- Net return = CAGR - fees; periodic rate = (1 + net) ** (1 / periods_per_year) - 1.
- One-off amounts land at the end of the year given; you cannot take out more than is there.
- Tax is a flat rate on total gains above an exemption, charged once at the end.
"""

import html
import io
import re
import subprocess
import sys
from copy import replace
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import pairwise
from string.templatelib import Template
from typing import NamedTuple

import numpy as np
import pandas as pd
import streamlit as st
from streamlit import config as st_config


# ═════════════════════════ calculations ═════════════════════════
@dataclass(frozen=True, slots=True)
class Plan:
    lump: float
    sip: float
    ppy: int  # instalments per year: 52 / 12 / 1
    years: int
    cagr: float  # gross annual return, decimal
    expense: float = 0.0  # annual fee, decimal
    step_mode: str = "None"  # None | Percent | Amount
    step_val: float = 0.0
    pause_start_m: int = 0
    pause_len_m: int = 0
    shock_pct: float = 0.0  # one-off market crash, %
    shock_year: float = 0.0
    events: tuple[tuple[int, float], ...] = ()  # one-off (year, amount); a negative amount is taken out


@dataclass(frozen=True, slots=True)
class Econ:
    infl: float
    tax_on: bool
    tax_rate: float  # %
    exempt: float


class Path(NamedTuple):
    t: np.ndarray  # years
    invested: np.ndarray
    value: np.ndarray
    taken: np.ndarray  # one-off money taken out so far

    @property
    def end(self) -> float:
        return float(self.value[-1])


def net_rate(p: Plan) -> float:
    return max(p.cagr - p.expense, -0.99)


def contributions(p: Plan) -> np.ndarray:
    k = np.arange(p.years * p.ppy)
    if p.sip <= 0:  # a step-up raises a SIP, it does not start one
        return np.zeros(k.shape)
    yr = k // p.ppy
    if p.step_mode == "Percent":
        c = p.sip * (1 + p.step_val / 100) ** yr
    elif p.step_mode == "Amount":
        c = p.sip + p.step_val * yr
    else:
        c = np.full(k.shape, float(p.sip))
    month = k / p.ppy * 12
    paused = (month >= p.pause_start_m) & (month < p.pause_start_m + p.pause_len_m)
    return np.where(paused, 0.0, c)


def one_offs(p: Plan) -> list:
    """(instalment number, amount) in time order; amounts due once the plan is over are left out."""
    return [(y * p.ppy, a) for y, a in sorted(p.events, key=lambda x: (x[0], -x[1])) if y < p.years]


def growth_path(p: Plan) -> np.ndarray:
    """What 1 invested on day one is worth after each period."""
    n = p.years * p.ppy
    g = np.full(n, (1 + net_rate(p)) ** (1 / p.ppy))
    crash = round(p.shock_year * p.ppy) - 1
    if p.shock_pct > 0 and 0 <= crash < n:
        g[crash] *= 1 - p.shock_pct / 100
    return np.concatenate([[1.0], np.cumprod(g)])


def simulate(p: Plan, can_owe=False) -> Path:
    """V[k+1] = (V[k] + c[k]) * g[k], solved without a loop. `can_owe` lets the balance go below zero."""
    n = p.years * p.ppy
    c = contributions(p)
    growth = growth_path(p)
    value = np.concatenate([[p.lump], growth[1:] * (p.lump + np.cumsum(c / growth[:-1]))])
    invested = p.lump + np.concatenate([[0.0], np.cumsum(c)])
    taken = np.zeros(n + 1)
    for k, a in one_offs(p):
        if not can_owe:
            a = max(a, -value[k])
        value[k:] += a * growth[k:] / growth[k]
        if a > 0:
            invested[k:] += a
        else:
            taken[k:] -= a
    if not can_owe:
        value = np.maximum(value, 0.0)  # emptying the account can leave a rounding error below zero
    return Path(np.arange(n + 1) / p.ppy, invested, value, taken)


def xirr(times, flows) -> float:
    times, flows = np.asarray(times, float), np.asarray(flows, float)
    if not (flows < 0).any() or not (flows > 0).any():
        return np.nan

    def npv(r):
        return np.sum(flows / (1 + r) ** times)

    lo, hi = -0.99, 10.0
    sign_lo = npv(lo) > 0
    if sign_lo == (npv(hi) > 0):
        return np.nan
    for _ in range(60):
        mid = (lo + hi) / 2
        if (npv(mid) > 0) == sign_lo:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def plan_xirr(p: Plan, path: Path) -> float:
    flows = np.diff(path.taken, prepend=0.0)  # what really came out, not what was asked for
    flows[:-1] -= contributions(p)
    flows[0] -= p.lump
    flows[-1] += path.end
    for k, a in one_offs(p):
        flows[k] -= max(a, 0.0)
    return xirr(path.t, flows)


def tax_due(path: Path, e: Econ) -> np.ndarray:
    """Tax if everything were cashed in at each point."""
    gain = path.value + path.taken - path.invested
    return np.maximum(gain - e.exempt, 0.0) * (e.tax_rate / 100 if e.tax_on else 0.0)


def todays_money(path: Path, e: Econ) -> np.ndarray:
    """Value after tax and inflation at each point."""
    return np.maximum(path.value - tax_due(path, e), 0.0) / (1 + e.infl) ** path.t


def summarize(p: Plan, e: Econ) -> dict:
    path = simulate(p)
    inv, val, taken = float(path.invested[-1]), path.end, float(path.taken[-1])
    gain = val + taken - inv
    tax = float(tax_due(path, e)[-1])
    return {
        "path": path,
        "invested": inv,
        "value": val,
        "taken": taken,
        "gain": gain,
        "abs_ret": gain / inv if inv else np.nan,
        "multiple": (val + taken) / inv if inv else np.nan,
        "xirr": plan_xirr(p, path),
        "tax": tax,
        "post_tax": max(0.0, val - tax),
        "real": float(todays_money(path, e)[-1]),
    }


def yearly_table(path: Path, p: Plan, e: Econ) -> pd.DataFrame:
    i = np.arange(p.years + 1) * p.ppy
    out = pd.DataFrame({"Year": np.arange(p.years + 1), "Invested": path.invested[i], "Value": path.value[i]})
    if path.taken[-1]:
        out.insert(2, "Taken out", path.taken[i])
    out["Gain"] = out["Value"] + path.taken[i] - out["Invested"]
    out["Return %"] = out["Gain"] / out["Invested"].where(out["Invested"] > 0) * 100
    out["Real value"] = todays_money(path, e)[i]
    return out.round(2)


def first_time(path: Path, reached: np.ndarray):
    """Year at which a condition along the path first holds, or None."""
    return float(path.t[np.argmax(reached)]) if reached.any() else None


def milestones(path: Path, keep: int = 4) -> list:
    """(year, amount) for the last few round amounts (1, 2, 5, 10...) the plan crosses."""
    lo, hi = float(path.value[0]), path.end
    if hi <= max(lo, 1):
        return []
    marks = [m * 10.0**k for k in range(int(np.log10(hi)) + 1) for m in (1, 2, 5) if lo < m * 10.0**k < hi]
    return [(first_time(path, path.value >= m), m) for m in marks[-keep:]]


def goal_numbers(p: Plan, target: float) -> dict:
    """The balance is linear in the lumpsum and in the SIP, so each answer is closed-form.

    Each one also has to cover every one-off withdrawal on the day it is due.
    """

    def run(**kw):
        return simulate(replace(p, **kw), can_owe=True).value

    per_lump = run(lump=1.0, sip=0.0, step_mode="None", events=())
    one = run(lump=0.0, sip=1.0)
    per_sip = run(lump=0.0, sip=2.0) - one
    fixed = one - per_sip  # one-offs, and what an "Amount" step-up adds on top of any SIP
    due = [(-1, target)] + [(k, 0.0) for k, a in one_offs(p) if a < 0]

    def need(have, per_unit):
        gaps = [(amount - have[k], per_unit[k]) for k, amount in due]
        return max(gap / unit if unit > 0 else np.inf if gap > 0 else 0.0 for gap, unit in gaps)

    return {
        "sip_given_lump": need(fixed + p.lump * per_lump, per_sip),
        "lump_given_sip": need(run(lump=0.0), per_lump),
        "sip_only": need(fixed, per_sip),
        "lump_only": need(run(lump=0.0, sip=0.0, step_mode="None"), per_lump),
    }


def breakeven_crash(sip_p: Plan, lump_p: Plan):
    """Crash size (%) at which the SIP catches the lumpsum; None if even 90% is not enough."""

    def gap(x):
        return simulate(replace(sip_p, shock_pct=x)).end - simulate(replace(lump_p, shock_pct=x)).end

    if gap(0) >= 0:
        return 0.0
    if gap(90) < 0:
        return None
    lo, hi = 0.0, 90.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return hi


def spread(p: Plan, months: int, park: float) -> dict:
    """The lumpsum alone: all in on day one, or moved in equal monthly parts while the rest earns `park`."""
    q = replace(p, ppy=12)
    growth = growth_path(q)
    wait, fund, rate = p.lump, 0.0, (1 + park) ** (1 / 12)
    total = [p.lump]
    for k in range(len(growth) - 1):
        move = wait if k >= months - 1 else p.lump / months  # the last part takes the interest with it
        fund = (fund + move) * growth[k + 1] / growth[k]
        wait = (wait - move) * rate
        total.append(fund + wait)
    return {"t": np.arange(len(growth)) / 12, "day_one": p.lump * growth, "spread": np.array(total)}


def spread_breakeven(p: Plan, months: int, park: float, month: int):
    """Size of a fall (%) in that month at which spreading comes out level; None if no fall is enough."""

    def lead(fall):
        r = spread(replace(p, shock_pct=fall, shock_year=month / 12), months, park)
        return r["day_one"][-1] - r["spread"][-1]

    at_0, at_50 = lead(0.0), lead(50.0)  # both end values are linear in the fall
    if at_0 <= 0:
        return 0.0
    x = 50 * at_0 / (at_0 - at_50) if at_0 > at_50 else np.inf
    return x if x < 100 else None


def levers(p: Plan) -> list:
    """(name, worst change, best change) in end value, smallest effect first."""
    tweaks = [
        ("SIP ±20%", {"sip": p.sip * 0.8}, {"sip": p.sip * 1.2}),
        ("Lumpsum ±20%", {"lump": p.lump * 0.8}, {"lump": p.lump * 1.2}),
        ("Return ±2 points", {"cagr": p.cagr - 0.02}, {"cagr": p.cagr + 0.02}),
        ("Duration ±3 years", {"years": max(1, p.years - 3)}, {"years": min(50, p.years + 3)}),
        ("Fees ±0.5 points", {"expense": p.expense + 0.005}, {"expense": max(0.0, p.expense - 0.005)}),
    ]
    if p.step_mode != "Amount":
        sv = p.step_val if p.step_mode == "Percent" else 0.0
        tweaks.append(
            (
                "Step-up ±5 points",
                {"step_mode": "Percent", "step_val": max(0.0, sv - 5)},
                {"step_mode": "Percent", "step_val": sv + 5},
            )
        )
    base = simulate(p).end
    rows = []
    for name, a, b in tweaks:
        d = sorted(simulate(replace(p, **t)).end - base for t in (a, b))
        rows.append((name, d[0], d[1]))
    return sorted(rows, key=lambda r: r[2] - r[1])


BANDS = (5, 25, 50, 75, 95)  # percentiles shown for simulated outcomes


def monte_carlo(p: Plan, vol: float, paths: int, seed: int):
    """Log-normal returns with the plan's net CAGR as the median.

    Returns (years, percentiles[5 x points], final values, one-off money taken out). Keeps the balances at no more
    than 200 points in time, so memory does not grow with the number of instalments.
    """
    n = p.years * p.ppy
    c = contributions(p)
    rng = np.random.default_rng(seed)
    mu, sigma = np.log1p(net_rate(p)) / p.ppy, vol / np.sqrt(p.ppy)
    every = max(1, n // 100)
    v, taken = np.full(paths, float(p.lump)), np.zeros(paths)
    one = one_offs(p)
    t, seen = [0.0], [v]
    for k in range(n):
        v = (v + c[k]) * rng.lognormal(mu, sigma, paths)
        for a in (a for at, a in one if at == k + 1):
            move = np.maximum(a, -v)
            v = v + move
            taken -= np.minimum(move, 0.0)
        if (k + 1) % every == 0 or k == n - 1:
            t.append((k + 1) / p.ppy)
            seen.append(v)
    return np.array(t), np.percentile(seen, BANDS, axis=1), v, taken


def withdraw(corpus: float, monthly: float, ret: float, step_pct: float, max_years: int = 60):
    """Monthly withdrawals at the start of each month. Returns (table, month it ran out or None)."""
    r = (1 + ret) ** (1 / 12)
    bal, total, rows = corpus, 0.0, [(0, corpus, 0.0)]
    for m in range(1, max_years * 12 + 1):
        pay = min(monthly * (1 + step_pct / 100) ** ((m - 1) // 12), bal)
        bal = (bal - pay) * r
        total += pay
        rows.append((m, bal, total))
        if bal <= 1e-6:
            break
    table = pd.DataFrame(rows, columns=["month", "balance", "withdrawn"])
    return table, (m if bal <= 1e-6 else None)


def withdraw_futures(corpus, monthly, ret, step_pct, vol, years, paths=2000, seed=42):
    """Monthly withdrawals through random markets: (years, percentiles, chance of lasting, safe monthly amount).

    Every withdrawal is brought back to day one, so a path lasts exactly when their sum fits in the corpus.
    """
    rng = np.random.default_rng(seed)
    mu, sigma = np.log1p(ret) / 12, vol / np.sqrt(12)
    growth, cost = np.ones(paths), np.zeros(paths)  # cost: day-one price of taking out 1 a month
    left = [np.full(paths, float(corpus))]
    for m in range(years * 12):
        cost += (1 + step_pct / 100) ** (m // 12) / growth
        growth *= rng.lognormal(mu, sigma, paths)
        left.append(np.maximum(corpus - monthly * cost, 0.0) * growth)
    lasts = float((monthly * cost <= corpus).mean())
    safe = corpus / float(np.percentile(cost, 90))
    return np.arange(years * 12 + 1) / 12, np.percentile(left, BANDS, axis=1), lasts, safe


# ───────────────────────── real prices ─────────────────────────
def download_prices(ticker: str, start, end):
    import yfinance as yf

    day_after = (pd.Timestamp(end) + pd.Timedelta(days=1)).date()  # Yahoo leaves the end date out
    df = yf.download(ticker, start=str(start), end=str(day_after), auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"no prices found for {ticker}")
    close = df["Close"]
    return clean_prices(close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close)


def clean_prices(s: pd.Series) -> pd.Series:
    s = s[s.index.notna()].dropna().astype(float).sort_index()
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    return s[(s > 0) & np.isfinite(s) & ~s.index.duplicated(keep="last")]


def read_price_csv(f) -> pd.Series:
    d = pd.read_csv(f)
    d.columns = d.columns.str.strip()
    dates = [c for c in d.columns if "date" in c.lower()]
    closes = [c for c in d.columns if c.lower() in ("close", "adj close", "price", "close price")]
    if not dates or not closes:
        raise ValueError("the CSV needs a Date column and a Close (or Price) column")

    # 13-01-2020 only works day first, but 01-02-2020 works both ways. Keep the reading that loses fewer rows,
    # then the one without big holes: monthly dates read the wrong way round bunch up in January.
    def faults(x):
        gap = x.dropna().sort_values().diff().max()
        return x.isna().sum(), pd.Timedelta(0) if pd.isna(gap) else gap

    parsed = [pd.to_datetime(d[dates[0]], errors="coerce", dayfirst=x) for x in (False, True)]
    when = min(parsed, key=faults)
    price = pd.to_numeric(d[closes[0]].astype(str).str.replace(",", ""), errors="coerce")
    return clean_prices(pd.Series(price.values, index=pd.DatetimeIndex(when)))


def check_prices(s: pd.Series) -> pd.Series:
    """Refuse prices too few or too far apart to invest monthly on."""
    if len(s) < 30 or (s.index[-1] - s.index[0]).days < 30:
        raise ValueError("fewer than 30 days of prices were found")
    if s.index.to_series().diff().median() > pd.Timedelta(days=31):
        raise ValueError("these prices are more than a month apart, and at least one a month is needed")
    return s


def hold(px, paid, outs):
    """Value and one-off withdrawals per day, given the money paid in per day."""
    units, taken = paid / px, np.zeros(len(px))
    for i, amount in outs:
        sold = min(amount / px[i], max(0.0, units[: i + 1].sum()))
        units[i] -= sold
        taken[i] += sold * px[i]
    return np.maximum(units.cumsum(), 0.0) * px, taken


def replay(days, px, p: Plan) -> dict:
    """Buy and sell on real prices: `days` as datetime64[D], `px` the price on each. Figures are per day."""
    start = days[0]
    years = (days[-1] - start).astype(int) / 365.25
    p = replace(p, years=int(years) + 1)
    c = contributions(p)
    k = np.arange(len(c))
    if p.ppy == 52:
        due = start + (7 * k).astype("m8[D]")
    else:  # same day of the month, or the month's last day when it is shorter
        first = start.astype("M8[M]")
        month = first + (12 // p.ppy * k).astype("m8[M]")
        last_day = (month + np.timedelta64(1, "M")).astype("M8[D]") - np.timedelta64(1, "D")
        due = np.minimum(month.astype("M8[D]") + (start - first.astype("M8[D]")), last_day)
    due = due[due <= days[-1]]
    at = days.searchsorted(due)  # next trading day

    paid = np.zeros(len(px))
    np.add.at(paid, at, c[: len(due)])
    paid[0] += p.lump
    one = [(at[k], a) for k, a in one_offs(p) if k < len(due)]
    for i, a in one:
        paid[i] += max(a, 0.0)
    outs = [(i, -a) for i, a in one if a < 0]
    plan, taken = hold(px, paid, outs)
    flows = taken - paid
    flows[-1] += plan[-1]
    i = np.flatnonzero(flows)
    rate = xirr((days[i] - start).astype(int) / 365.25, flows[i])
    return {"years": years, "invested": paid.cumsum(), "plan": plan, "taken": taken.sum(), "outs": outs, "xirr": rate}


def backtest(prices: pd.Series, p: Plan):
    """Run the plan (step-up, pause and one-offs included) on real prices, for at most its own length."""
    prices = prices[prices.index < prices.index[0] + pd.DateOffset(years=p.years)]
    px = prices.to_numpy()
    r = replay(prices.index.to_numpy().astype("M8[D]"), px, p)
    total, years = r["invested"][-1], r["years"]
    at_once = np.zeros(len(px))
    at_once[0] = total
    day_one, _ = hold(px, at_once, r["outs"])
    return pd.DataFrame({"invested": r["invested"], "plan": r["plan"], "day_one": day_one}, index=prices.index), {
        "invested": total,
        "taken": r["taken"],
        "final": r["plan"][-1],
        "day_one": day_one[-1],
        "xirr": r["xirr"],
        "index_cagr": (px[-1] / px[0]) ** (1 / years) - 1 if years else np.nan,
        "max_dd": (prices / prices.cummax() - 1).min(),
        "years": years,
    }


def every_start(prices: pd.Series, p: Plan) -> pd.DataFrame:
    """Run the plan from the first trading day of every month that leaves room for its full length."""
    index, px = prices.index, prices.to_numpy()
    days = index.to_numpy().astype("M8[D]")
    month = days.astype("M8[M]")
    first = np.flatnonzero(np.append(True, month[1:] != month[:-1]))
    ends = index[first] + pd.DateOffset(years=p.years)
    rows = []
    for i, j, end in zip(first, index.searchsorted(ends), ends, strict=True):
        if end > index[-1]:
            break
        if (end - index[j - 1]).days > 45:  # the prices stop well before the plan does
            continue
        r = replay(days[i:j], px[i:j], p)
        rows.append((index[i], r["invested"][-1], r["taken"], r["plan"][-1], r["xirr"]))
    return pd.DataFrame(rows, columns=["start", "invested", "taken", "final", "xirr"])


# ───────────────────────── reports ─────────────────────────
def to_excel(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def to_pdf(title: str, sections: dict, header: list, rows: list) -> bytes:
    from fpdf import FPDF

    def clean(x):
        return str(x).encode("latin-1", "replace").decode("latin-1")  # core fonts are latin-1 only

    next_line = {"new_x": "LMARGIN", "new_y": "NEXT"}
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, clean(title), **next_line)
    for name, items in sections.items():
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, clean(name), **next_line)
        pdf.set_font("Helvetica", "", 10)
        for k, v in items.items():
            pdf.cell(65, 5.5, clean(k))
            pdf.multi_cell(0, 5.5, clean(v), align="L", **next_line)
        pdf.ln(3)
    widths = [15] + [175 / (len(header) - 1)] * (len(header) - 1)
    for i, row in enumerate([header, *rows]):
        pdf.set_font("Helvetica", "" if i else "B", 8)
        for w, v in zip(widths, row, strict=True):
            pdf.cell(w, 6, clean(v), border=1, align="R")
        pdf.ln()
    return bytes(pdf.output())


def _self_check():
    close = np.isclose
    p = Plan(lump=100_000, sip=10_000, ppy=12, years=15, cagr=0.125, expense=0.005)
    i = 1.12 ** (1 / 12) - 1
    s = summarize(p, Econ(0.06, True, 10, 100_000))
    assert close(s["value"], 100_000 * 1.12**15 + 10_000 * ((1 + i) ** 180 - 1) / i * (1 + i)), "annuity-due formula"
    assert close(s["xirr"], 0.12, atol=1e-6), "XIRR equals the net return"
    assert close(s["tax"], (s["gain"] - 100_000) * 0.1)
    falling = replace(p, sip=5_000, years=40, cagr=-0.09, events=((10, 500_000.0),))
    assert close(summarize(falling, Econ(0, False, 0, 0))["xirr"], -0.095, atol=1e-6), "XIRR of a shrinking plan"
    assert close(s["real"], s["post_tax"] / 1.06**15)

    for mode in ("None", "Percent", "Amount"):
        q = replace(p, step_mode=mode, step_val=7, pause_start_m=12, pause_len_m=6)
        assert (contributions(q) == 0).sum() == 6
        g = goal_numbers(q, 2e7)
        assert close(simulate(replace(q, sip=g["sip_given_lump"])).end, 2e7), mode
        assert close(simulate(replace(q, lump=g["lump_given_sip"])).end, 2e7), mode
        assert close(simulate(replace(q, lump=0, sip=g["sip_only"])).end, 2e7), mode
    assert close(simulate(replace(p, sip=0, shock_pct=40, shock_year=3)).end, 100_000 * 1.12**15 * 0.6)

    sip_p = replace(p, lump=0, shock_year=10)
    lump_p = replace(p, lump=1_800_000, sip=0, shock_year=10)
    x = breakeven_crash(sip_p, lump_p)
    assert x is None or close(
        simulate(replace(sip_p, shock_pct=x)).end, simulate(replace(lump_p, shock_pct=x)).end, rtol=1e-3
    )

    t, bands, final, _ = monte_carlo(p, 0.0, 50, 1)
    assert close(bands[2, -1], s["value"]) and t[-1] == 15 and len(final) == 50, "no volatility = the plan"
    _, bands, *_ = monte_carlo(replace(p, sip=0), 0.15, 20_000, 1)
    assert close(bands[2, -1], 100_000 * 1.12**15, rtol=0.03), "median of a lumpsum = the plan"

    # One-offs: ₹5 L in after year 4, ₹8 L out after year 8
    q = replace(p, events=((8, -800_000.0), (4, 500_000.0)))
    r = summarize(q, Econ(0.06, False, 0, 0))
    assert close(r["value"], s["value"] + 500_000 * 1.12**11 - 800_000 * 1.12**7), "one-offs compound"
    assert close(r["xirr"], 0.12, atol=1e-6) and r["taken"] == 800_000
    assert close(r["gain"], r["value"] + 800_000 - s["invested"] - 500_000)
    assert simulate(replace(p, events=((15, 1e6),))).end == simulate(p).end, "due after the plan ends"
    broke = simulate(replace(p, sip=0, events=((2, -1e9),)))
    assert broke.end == 0 and close(broke.taken[-1], 100_000 * 1.12**2), "cannot take out more than is there"
    for target in (2e7, 1.0):  # the second goal is trivial, so the withdrawal itself decides
        g = goal_numbers(q, target)
        for key, kw in (
            ("sip_given_lump", lambda x: {"sip": x}),
            ("lump_given_sip", lambda x: {"lump": x}),
            ("sip_only", lambda x: {"lump": 0.0, "sip": x}),
            ("lump_only", lambda x: {"lump": x, "sip": 0.0}),
        ):
            if g[key] > 0:
                x = simulate(replace(q, **kw(g[key] * 1.000001)))
                assert x.end >= target and close(x.taken[-1], 800_000), (target, key)
                y = simulate(replace(q, **kw(g[key] * 0.99)))
                assert y.end < target or y.taken[-1] < 800_000, (target, key, "is the smallest amount")
    _, bands, _, taken = monte_carlo(q, 0.0, 50, 1)
    assert close(bands[2, -1], r["value"]) and close(taken, 800_000).all()

    x = spread(p, 1, 0.0)
    assert close(x["spread"], x["day_one"]).all(), "spreading over one month is day one"
    x = spread(replace(p, cagr=0.005), 12, 0.0)
    assert close(x["spread"], 100_000).all(), "no growth anywhere"
    x = spread(p, 12, 0.12)
    assert close(x["spread"], x["day_one"]).all(), "waiting money that earns the same return"
    x = spread_breakeven(p, 12, 0.06, 6)
    x = spread(replace(p, shock_pct=x, shock_year=0.5), 12, 0.06)
    assert close(x["spread"][-1], x["day_one"][-1])
    assert spread_breakeven(p, 12, 0.5, 6) == 0.0

    t, bands, lasts, safe = withdraw_futures(1e6, 5000, 0.08, 5, 0.0, 10, 10)
    table, _ = withdraw(1e6, 5000, 0.08, 5, 10)
    assert close(bands[2], table["balance"]).all() and lasts == 1, "no volatility = the steady version"
    assert close(withdraw(1e6, safe, 0.08, 5, 10)[0]["balance"].iloc[-1], 0, atol=1), "the safe amount just lasts"
    *_, safe = withdraw_futures(1e6, 5000, 0.08, 5, 0.2, 30)
    assert close(withdraw_futures(1e6, safe, 0.08, 5, 0.2, 30)[2], 0.9, atol=0.002)

    zero = replace(p, lump=0, sip=0, step_mode="Amount", step_val=500)
    assert simulate(zero).end == 0, "a step-up does not start a SIP of 0"
    taxed = Econ(0.06, True, 12.5, 100_000)
    r = summarize(q, taxed)
    assert close(yearly_table(r["path"], q, taxed)["Real value"].iloc[-1], r["real"]), "one meaning of today's money"

    table, out = withdraw(1200, 100, 0.0, 0)
    assert out == 12 and close(table["withdrawn"].iloc[-1], 1200)
    assert withdraw(1200, 0, 0.0, 0)[1] is None

    days = pd.date_range("2010-01-04", "2020-01-06", freq="B")
    px = pd.Series(1.12 ** ((days - days[0]).days / 365.25), index=days)
    for ppy in (52, 12, 1):
        _, b = backtest(px, replace(p, ppy=ppy))
        assert close(b["xirr"], 0.12, atol=1e-3) and close(b["index_cagr"], 0.12, atol=1e-6), ppy
    _, b = backtest(px, replace(q, events=((2, 500_000.0), (5, -800_000.0))))
    assert close(b["xirr"], 0.12, atol=1e-3) and close(b["taken"], 800_000)
    starts = every_start(px, replace(p, years=5))
    assert len(starts) == 61 and close(starts["xirr"], 0.12, atol=2e-3).all(), "steady market: same at every start"
    assert close(starts["invested"], 700_000).all()
    csv = pd.DataFrame({"Date": days.strftime("%d-%m-%Y"), " Close ": [f"{v * 10_000:,.2f}" for v in px]})
    back = read_price_csv(io.StringIO(csv.to_csv(index=False)))
    assert back.index.equals(days) and close(back.iloc[-1], px.iloc[-1] * 10_000, rtol=1e-5), "day-first dates, commas"

    months = pd.date_range("2010-01-01", periods=120, freq="MS")
    for style in ("%d-%m-%Y", "%m/%d/%Y", "%Y-%m-%d"):
        csv = pd.DataFrame({"Date": months.strftime(style), "Close": np.linspace(100, 300, 120)}).to_csv(index=False)
        assert read_price_csv(io.StringIO(csv)).index.equals(months), style
    few = replace(p, years=3, events=((5, 1e6),))
    d, b = backtest(px, few)
    assert close(b["invested"], 100_000 + 36 * 10_000) and d.index[-1] < days[0] + pd.DateOffset(years=3)
    yearly = pd.Series(np.linspace(100, 900, 40), index=pd.date_range("1980-01-01", periods=40, freq="YS"))
    assert every_start(yearly, replace(p, years=1)).empty, "prices too far apart"
    for bad in (yearly, px[:5]):
        try:
            check_prices(bad)
        except ValueError:
            continue
        raise AssertionError("unusable prices were accepted")
    assert len(check_prices(pd.Series(1.0, index=months))) == 120, "monthly prices are fine"

    assert (money(-0.3), money(1234567), short(1e13)) == ("₹0", "₹12,34,567", "₹10,00,000.00\u00a0Cr")
    assert money_ticks([0, 1e13])["ticktext"][-1] == "₹10,00,000\u00a0Cr"
    assert [m for _, m in milestones(simulate(p))] == [5e5, 1e6, 2e6, 5e6]
    assert markup(t"<b>{'<i> & co'}</b>{[t'<p>{1}</p>']}") == "<b>&lt;i&gt; &amp; co</b><p>1</p>", (
        "only text is escaped"
    )
    assert to_pdf("T", {"A": {"k": "₹1"}}, ["Year", "Value"], [[1, "2"]]).startswith(b"%PDF")
    print("engine self-check passed")


# ═════════════════════════ interface ═════════════════════════
BG, SURFACE, LINE, INK, MUTED = "#101C26", "#182733", "#2B3D4B", "#E8EEF2", "#9DB0BE"
# Chart colours are checked for colour-blind separation on BG. Marigold is always growth, blue is always money put in.
GROWTH, PUT_IN, OTHER = "#CC8F24", "#4B93E0", "#1FA37F"
ACCENT, UP, DOWN = "#E6AA3C", "#4CC79A", "#F08A80"  # controls, then text for better and worse
LOSS = "#CF6A60"  # bars that take money away
FONT = "'Anek Latin', 'Segoe UI', system-ui, sans-serif"  # an Indian typeface with a proper ₹; falls back offline
THEME = {
    "base": "dark",
    "primaryColor": ACCENT,
    "backgroundColor": BG,
    "secondaryBackgroundColor": SURFACE,
    "textColor": INK,
    "borderColor": LINE,
    "showWidgetBorder": True,
    "baseRadius": "6px",
    "font": FONT,
    "headingFontSizes": ["2.1rem", "1.3rem", "1.1rem", "1rem", "1rem", "1rem"],
    "headingFontWeights": [600, 600, 600, 600, 600, 600],
}
CSS = f"""<style>
@import url("https://fonts.googleapis.com/css2?family=Anek+Latin:wght@400..700&display=swap");
.stMainBlockContainer {{ max-width: 1120px; padding-top: 4.5rem; padding-bottom: 3rem; }}
.stMainBlockContainer h1 {{ text-wrap: balance; line-height: 1.15; max-width: 28ch; }}
button[kind="primary"] {{ color: {BG}; font-weight: 600; }}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button {{ padding-inline: .4rem; min-width: 0; }}
.stats {{ padding: 0 !important; display: grid;
  grid-template-columns: repeat(auto-fit, minmax(8.2rem, 1fr)); gap: 1.1rem 1.5rem;
  margin: .25rem 0 .75rem; }}
.stats > div {{ border-left: 2px solid {LINE}; padding-left: .9rem; }}
.stats dt {{ color: {MUTED}; font-size: .95rem; font-weight: 400; }}
.stats dd {{ margin: 0; }}
.stats .v {{ font-size: 1.6rem; font-weight: 600; line-height: 1.3; }}
.stats .n {{ color: {MUTED}; font-size: .9rem; line-height: 1.35; }}
.stats .up {{ color: {UP}; }}
.stats .down {{ color: {DOWN}; }}
[data-testid="stAlertContainer"] p {{ color: {INK}; }}
</style>"""

CURRENCIES = {"INR (₹)": ("₹", "INR"), "USD ($)": ("$", "USD"), "EUR (€)": ("€", "EUR"), "GBP (£)": ("£", "GBP")}
CUR = CURRENCIES["INR (₹)"]  # Streamlit re-executes this file per run, so this never leaks between users
FREQ = {"Monthly": 12, "Weekly": 52, "Yearly": 1}
EVERY = {52: "week", 12: "month", 1: "year"}
# Yearly growth of each home market's index, 13 Dec 2011 to 11 Dec 2026, closing prices from Yahoo Finance.
# shortcut: typed in so the sidebar works offline; measure again every year or so.
MARKET = {"INR": ("Nifty 50", 11.9), "USD": ("S&P 500", 12.4), "EUR": ("Euro Stoxx 50", 6.8), "GBP": ("FTSE 100", 4.6)}
MARKET_SPAN = "December 2011 to December 2026"
DEFAULT_RATES = "12, 15, 18, 20, 22, 24, 26, 28, 30"


# ───────────────────────── text ─────────────────────────
def units():  # joined by a no-break space so an amount never splits across lines
    return (
        [(1e7, "\u00a0Cr"), (1e5, "\u00a0L")]
        if CUR[1] == "INR"
        else [(1e9, "\u00a0B"), (1e6, "\u00a0M"), (1e3, "\u00a0K")]
    )


def grouped(a, decimals=0):
    """Digits with separators: 12,34,567 for rupees, 1,234,567 otherwise."""
    if CUR[1] != "INR":
        return f"{a:,.{decimals}f}"
    whole, dot, rest = f"{a:.{decimals}f}".partition(".")
    if len(whole) > 3:
        whole = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", whole[:-3]) + "," + whole[-3:]
    return whole + dot + rest


def money(x, short=False, plain=False, sign=False):
    if x is None or not np.isfinite(x):
        return "–"
    a = abs(float(x))
    minus = "" if a < 0.5 else "-" if x < 0 else "+" if sign else ""
    prefix = minus + (f"{CUR[1]} " if plain else CUR[0])
    if short:
        for div, suffix in units():
            if round(a / div, 2) >= 1:
                return f"{prefix}{grouped(a / div, 2)}{suffix}"
    return prefix + grouped(a)


def short(x):
    return money(x, short=True)


def change(x):
    return money(x, short=True, sign=True)


def pct(x, digits=2):
    return "–" if x is None or not np.isfinite(x) else f"{x * 100:,.{digits}f}%"


def duration(years):
    y, m = divmod(round(years * 12), 12)
    parts = [f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in ((y, "year"), (m, "month")) if n]
    return " ".join(parts) or "0 months"


def md(text):
    return text.replace("$", "\\$")  # a pair of bare $ would render as LaTeX


def one_off(year, amount, plain=False):
    """ "₹5 L in after year 4"."""
    return f"{money(abs(amount), not plain, plain)} {'in' if amount > 0 else 'out'} after year {year}"


def describe(p: Plan):
    parts = [f"{short(p.lump)} now"] if p.lump else []
    if p.sip:
        parts.append(f"{money(p.sip)} every {EVERY[p.ppy]}")
    used = [x for x in p.events if x[0] < p.years]
    if used:
        parts.append(one_off(*used[0]) if len(used) == 1 else f"{len(used)} one-off amounts")
    return (
        f"{' plus '.join(parts)} for {duration(p.years)}, at {p.cagr * 100:g}% a year minus {p.expense * 100:g}% fees"
    )


def tone(x):
    return "up" if x > 0 else "down" if x < 0 else ""


def markup(template: Template) -> str:
    """HTML from a template string. Text put into it is escaped; templates inside it are not."""

    def part(x):
        if isinstance(x, Template):
            return markup(x)
        return "".join(map(part, x)) if isinstance(x, list) else html.escape(str(x))

    return "".join(x if isinstance(x, str) else part(x.value) for x in template)


def stats(*items):
    """Row of figures that wraps instead of truncating. Item: (label, value[, note[, 'up' | 'down' | '']])."""
    cells = []
    for item in items:
        label, value, note, cls = (*item, "", "")[:4]
        cells.append(t'<div><dt>{label}</dt><dd class="v">{value}</dd><dd class="n {cls}">{note}</dd></div>')
    st.html(markup(t'<dl class="stats">{cells}</dl>'))


# ───────────────────────── charts and tables ─────────────────────────
# Figures are plain dictionaries: Plotly re-checks a Figure object on every change, which took half of each redraw.
def figure(*traces, **layout) -> dict:
    return {"data": list(traces), "layout": {"xaxis": {}, "yaxis": {}, **layout}}


def line(fig, x, y, name, color, fmt=short, **kw):
    x, y = np.asarray(x), np.asarray(y, float)
    i = np.unique(np.linspace(0, len(x) - 1, 400).astype(int))  # enough points for any screen
    fig["data"].append(
        {
            "type": "scatter",
            "x": x[i],
            "y": y[i],
            "name": name,
            "mode": "lines",
            "line": {"color": color, "width": 2, **kw.pop("line", {})},
            "customdata": [fmt(v) for v in y[i]],
            "hovertemplate": f"{name}  %{{customdata}}<extra></extra>",
            **kw,
        }
    )


def fan(t, bands):
    """Range of simulated outcomes; `bands` holds the 5th, 25th, 50th, 75th and 95th percentiles."""
    fig = figure()
    for lo, hi, name, alpha in ((0, 4, "9 in 10 outcomes", 0.16), (1, 3, "Half of outcomes", 0.34)):
        edge = {"type": "scatter", "x": t, "mode": "lines", "line": {"width": 0}}
        fig["data"] += [
            {**edge, "y": bands[hi], "showlegend": False, "hoverinfo": "skip"},
            {
                **edge,
                "y": bands[lo],
                "fill": "tonexty",
                "fillcolor": f"rgba(204,143,36,{alpha})",
                "name": name,
                "customdata": [f"{short(a)} to {short(b)}" for a, b in zip(bands[lo], bands[hi], strict=True)],
                "hovertemplate": f"{name}  %{{customdata}}<extra></extra>",
            },
        ]
    line(fig, t, bands[2], "Middle case", GROWTH, line={"width": 3})
    return fig


def bars(x, y, name):
    return figure(
        {
            "type": "bar",
            "x": x,
            "y": y,
            "marker": {"color": GROWTH},
            "text": [short(v) for v in y],
            "textposition": "outside",
            "textangle": 0,
            "cliponaxis": False,
            "hovertemplate": f"{name}  %{{text}}<extra></extra>",
        },
        xaxis={"type": "category"},  # otherwise "10%" is read as the number 10
    )


def money_ticks(values, zero=True):
    """Round ticks labelled in lakh/crore (or K/M/B) instead of Plotly's fixed k/M."""
    v = np.asarray(values, float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if zero:
        lo, hi = min(0.0, lo), max(0.0, hi)
    raw = (hi - lo) / 5 or 1
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw * 0.999)

    def label(x):
        for div, suffix in units():
            if abs(x) >= div * 0.999:
                number = grouped(abs(x) / div, 4).rstrip("0").rstrip(".")
                return f"{'-' if x < 0 else ''}{CUR[0]}{number}{suffix}"
        return money(x)

    ticks = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
    pad = (hi - lo) * 0.08 or 1
    return {
        "tickvals": ticks,
        "ticktext": [label(x) for x in ticks],
        "range": [lo - (pad if lo < 0 or not zero else 0), hi + pad],
    }


def show(fig, title, values=None, height=380, years=True, horizontal=False, **layout):
    """Draw a chart under a real heading. `values` sets the range of the money axis."""
    st.header(md(title))
    x, y = ({**fig["layout"][k], "zeroline": False, "automargin": True} for k in ("xaxis", "yaxis"))
    x |= {"showgrid": False, "linecolor": LINE}
    y |= {"gridcolor": LINE}
    if years:
        x |= {"ticksuffix": "y", "hoverformat": ".1f"}
    if values is not None:
        (x if horizontal else y).update(money_ticks(values))
    fig["layout"] |= {
        "height": height,
        "paper_bgcolor": BG,
        "plot_bgcolor": BG,  # not transparent: Plotly outlines the pointer line to contrast with it
        "font": {"family": FONT, "size": 14, "color": MUTED},
        "hovermode": "y unified" if horizontal else "x unified",
        "hoverlabel": {"bgcolor": SURFACE, "bordercolor": LINE, "font": {"color": INK, "size": 14}},
        "legend": {"orientation": "h", "traceorder": "normal", "x": 0, "y": 1.02, "yanchor": "bottom"},
        "margin": {"l": 8, "r": 8, "t": 36 if len(fig["data"]) > 1 else 16, "b": 8},
        "bargap": 0.35,
        "barcornerradius": 4,
        "dragmode": False,
        "xaxis": x,
        "yaxis": y,
        **layout,
    }
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, alt=title)


def table(d: pd.DataFrame, alt, cash=(), percent=()):
    fmt = {**dict.fromkeys(cash, money), **dict.fromkeys(percent, lambda v: pct(v / 100))}
    st.dataframe(d.style.format(fmt, na_rep="–"), hide_index=True, alt=alt)


# ───────────────────────── widget state ─────────────────────────
def within(key, default, lo, hi):
    """Keep a saved value inside limits that can move; Streamlit refuses one outside them. Returns the key."""
    v = st.session_state.get(key, default)
    if key not in st.session_state or not lo <= v <= hi:
        st.session_state[key] = min(max(v, lo), hi)
    return key


def pick(label, options, key, **kw):
    """Segmented control that always has a choice and remembers it."""
    return st.segmented_control(
        label, options, default=options[0], required=True, key=key, persist_state="session", **kw
    )


simulate_futures = st.cache_data(show_spinner="Simulating…", max_entries=20)(monte_carlo)
simulate_withdrawals = st.cache_data(show_spinner="Simulating…", max_entries=20)(withdraw_futures)
test_every_start = st.cache_data(show_spinner="Testing every start date…", max_entries=10)(every_start)
fetch_prices = st.cache_data(show_spinner="Downloading prices…", ttl=3600, max_entries=20, refresh_mode="background")(
    download_prices
)


# ───────────────────────── sections ─────────────────────────
def view_plan(p: Plan, e: Econ, S: dict):
    path = S["path"]
    verb = "grows" if S["gain"] >= 0 else "shrinks"
    if S["taken"]:
        verb = f"pays out {short(S['taken'])} and comes"
    st.title(md(f"{short(S['invested'])} invested {verb} to {short(S['value'])} in {duration(p.years)}"))
    st.markdown(md(f"{describe(p)}."))
    index, past = MARKET[CUR[1]]
    if p.cagr * 100 >= past + 2:
        at_past = simulate(replace(p, cagr=past / 100)).end
        st.info(
            md(
                f"You expect {p.cagr * 100:g}% a year. The {index} grew {past}% a year from {MARKET_SPAN}, "
                f"before dividends. At that rate this plan would end at **{short(at_past)}**, not {short(S['value'])}."
            ),
            icon=":material/history:",
        )
    stats(
        ("Profit", short(S["gain"]), f"{pct(S['abs_ret'], 0)} of what you put in"),
        ("Yearly return (XIRR)", pct(S["xirr"]), "After fees, counting when each instalment went in"),
        (
            "Money multiplied by",
            f"{S['multiple']:.2f}x",
            f"{short(S['invested'])} in, {short(S['value'] + S['taken'])} out",
        ),
        (
            "Worth in today's money",
            short(S["real"]),
            f"After {e.infl * 100:g}% inflation" + (f" and {short(S['tax'])} tax" if e.tax_on else ", before tax"),
        ),
    )

    fig = figure()
    line(fig, path.t, path.value, "Portfolio value", GROWTH, line={"width": 3})
    line(fig, path.t, path.invested, "You put in", PUT_IN, fill="tozeroy", fillcolor="rgba(75,147,224,.18)")
    real = "Value in today's money" + (", after tax" if e.tax_on else "")
    line(fig, path.t, todays_money(path, e), real, MUTED, line={"dash": "dot"})
    marks = [(t, m, short(m).replace(".00", "")) for t, m in milestones(path)]
    if marks:
        fig["data"].append(
            {
                "type": "scatter",
                "x": [t for t, _, _ in marks],
                "y": [path.value[np.searchsorted(path.t, t)] for t, _, _ in marks],
                "mode": "markers+text",
                "text": [f"{label}  " for _, _, label in marks],
                "textposition": "top left",
                "cliponaxis": False,
                "textfont": {"color": INK, "size": 14},
                "marker": {"color": GROWTH, "size": 10, "line": {"color": BG, "width": 2}},
                "showlegend": False,
                "hoverinfo": "skip",
            }
        )
    show(fig, "How it grows", np.append(path.value, path.invested), height=430)
    story = []
    if marks:
        story.append(f"You cross {', '.join(f'{label} after {duration(t)}' for t, _, label in marks)}.")
    behind = np.flatnonzero(path.value + path.taken <= 2 * path.invested)[-1]  # true at least on day one
    if behind < len(path.t) - 1:
        ahead = duration(path.t[behind + 1])
        story.append(f"From {ahead} on, growth is a bigger part of your money than what you paid in.")
    if story:
        st.markdown(md(" ".join(story)))

    if p.pause_len_m and p.sip:
        full = simulate(replace(p, pause_len_m=0)).end
        note = (
            f"Pausing for {p.pause_len_m} months from month {p.pause_start_m} lowers the end value by "
            f"{short(full - S['value'])} ({(full - S['value']) / full * 100:.1f}%)."
        )
        if p.pause_start_m >= p.years * 12:
            note = "Your SIP pause starts after the plan ends, so it changes nothing."
        if full - S["value"] >= 1 or p.pause_start_m >= p.years * 12:
            st.info(md(note), icon=":material/pause_circle:")

    if p.lump and p.sip and not one_offs(p):
        a = simulate(replace(p, sip=0.0, step_mode="None"))
        b = simulate(replace(p, lump=0.0))
        fig = figure()
        line(fig, a.t, a.value, "From the lumpsum", GROWTH, stackgroup="s", line={"width": 1})
        line(fig, b.t, b.value, "From the SIP", OTHER, stackgroup="s", line={"width": 1})
        show(fig, "Where the value comes from", path.value, height=300)

    st.header("Year by year")
    years = yearly_table(path, p, e)
    table(years, "Your plan year by year", [c for c in years if c not in ("Year", "Return %")], ["Return %"])
    st.download_button(
        "Download as CSV",
        lambda: years.to_csv(index=False),
        "yearly_breakdown.csv",
        "text/csv",
        on_click="ignore",
        icon=":material/download:",
    )


WHAT_IF = {"sip": 0, "lump": 0, "cagr": 0.0, "years": 0, "step": 0.0, "fee": 0.0, "pause": 0, "pause_at": 0}


def reset_what_if():
    for k, v in WHAT_IF.items():
        st.session_state[f"w_if_{k}"] = v


def view_what_if(p: Plan, e: Econ, S: dict):
    def slider(col, label, name, lo, hi, step=None, **kw):
        return col.slider(label, lo, hi, WHAT_IF[name], step, key=f"w_if_{name}", persist_state="session", **kw)

    st.markdown("Move a slider to see how the result changes. Your plan in the sidebar stays as it is.")
    c = st.columns(2, gap="large")
    d_sip = slider(c[0], "SIP amount", "sip", -100, 300, 5, format="%+d%%")
    d_lump = slider(c[1], "Lumpsum", "lump", -100, 300, 5, format="%+d%%")
    d_cagr = slider(c[0], "Yearly return", "cagr", -10.0, 10.0, 0.5, format="%+.1f points")
    d_years = slider(c[1], "Duration", "years", -20, 20, format="%+d years")
    with st.expander("Step-up, fees and pause"):
        c = st.columns(2, gap="large")
        d_step = slider(
            c[0],
            "Yearly step-up",
            "step",
            -20.0,
            30.0,
            1.0,
            format="%+.0f points",
            help="Any change here turns a fixed-amount step-up into a percentage one.",
        )
        d_fee = slider(c[1], "Fees", "fee", -2.0, 3.0, 0.05, format="%+.2f points")
        pause = slider(c[0], "Pause the SIP for", "pause", 0, 60, format="%d months", help="0 keeps your plan's pause.")
        pause_at = slider(c[1], "Pause starts after", "pause_at", 0, 600, format="%d months", disabled=not pause)
    st.button("Reset sliders", on_click=reset_what_if, icon=":material/restart_alt:")

    step0 = p.step_val if p.step_mode == "Percent" else 0.0
    w = replace(
        p,
        lump=p.lump * (1 + d_lump / 100),
        sip=p.sip * (1 + d_sip / 100),
        years=min(50, max(1, p.years + d_years)),
        cagr=max(p.cagr + d_cagr / 100, -0.2),
        expense=max(0.0, p.expense + d_fee / 100),
        step_mode="Percent" if d_step else p.step_mode,
        step_val=max(0.0, step0 + d_step) if d_step else p.step_val,
        pause_len_m=pause or p.pause_len_m,
        pause_start_m=pause_at if pause else p.pause_start_m,
    )
    W = summarize(w, e)
    if W["invested"] <= 0:
        st.warning("These changes leave nothing invested. Raise the SIP or the lumpsum.")
        return

    def versus(key):
        d = W[key] - S[key]
        return short(W[key]), f"{change(d)} vs your plan" if w != p else "Same as your plan", tone(d)

    d = W["xirr"] - S["xirr"]
    stats(
        ("End value", *versus("value")),
        ("You put in", *versus("invested")[:2]),
        ("Profit", *versus("gain")),
        ("Yearly return (XIRR)", pct(W["xirr"]), f"{d * 100:+.2f} points", tone(round(d, 6))),
        ("Worth in today's money", *versus("real")),
    )
    a, b = S["path"], W["path"]
    fig = figure()
    line(fig, b.t, b.value, "What if", GROWTH, line={"width": 3})
    line(fig, a.t, a.value, "Your plan", MUTED)
    line(fig, b.t, b.invested, "What if, put in", PUT_IN, line={"dash": "dash"})
    show(fig, "What if against your plan", np.concatenate([a.value, b.value, b.invested]))

    rows = levers(w)
    fig = figure()
    for i, name, color in ((1, "Worse", LOSS), (2, "Better", OTHER)):
        fig["data"].append(
            {
                "type": "bar",
                "y": [r[0] for r in rows],
                "x": [r[i] for r in rows],
                "orientation": "h",
                "name": name,
                "marker": {"color": color},
                "customdata": [change(r[i]) for r in rows],
                "hovertemplate": f"{name}  %{{customdata}}<extra></extra>",
            }
        )
    ends = [v for r in rows for v in r[1:]]
    show(fig, "What matters most", ends, height=340, years=False, horizontal=True, barmode="relative")
    name, worse, better = rows[-1]
    st.markdown(md(f"**{name}** moves the end value most: from {change(worse)} to {change(better)}."))


def view_compare(p: Plan, e: Econ, S: dict):
    pages = {
        "Returns": compare_returns,
        "SIP or lumpsum": compare_sip_lump,
        "Spread the lumpsum": compare_spread,
        "Grid": compare_grid,
    }
    pages[pick("Compare", list(pages), "w_compare", label_visibility="collapsed")](p, e)


def parse_rates(text):
    """Sorted list of rates, or None if the text is not usable."""
    try:
        rates = sorted({float(x) for x in re.split(r"[,;\s]+", text.replace("%", "")) if x})
    except ValueError:
        return None
    return rates[:12] if rates and rates[0] >= -50 and rates[-1] <= 100 else None


def scenario_table(p: Plan, e: Econ, rates):
    runs = [(r, summarize(replace(p, cagr=r / 100), e)) for r in rates]
    cols = {"Invested": "invested", "End value": "value", "Gain": "gain", "After tax": "post_tax", "Real value": "real"}
    rows = [{"Return %": r, **{k: s[v] for k, v in cols.items()}, "XIRR %": s["xirr"] * 100} for r, s in runs]
    return pd.DataFrame(rows).round(2), [(r, s["path"]) for r, s in runs]


def compare_returns(p: Plan, e: Econ):
    text = st.text_input(
        "Yearly returns to compare (%), separated by commas", DEFAULT_RATES, key="w_rates", persist_state="session"
    )
    rates = parse_rates(text)
    if not rates:
        st.error("Enter numbers between -50 and 100, such as 10, 12, 15.")
        return
    d, paths = scenario_table(p, e, rates)
    fig = figure()
    dark, light = np.array([78, 100, 117]), np.array([201, 214, 223])
    top, last, labels = max(x.end for _, x in paths), np.inf, []
    for i, (r, path) in reversed(list(enumerate(paths))):
        mine = np.isclose(r, p.cagr * 100)
        shade = (dark + (light - dark) * i / max(1, len(paths) - 1)).astype(int)
        line(fig, path.t, path.value, f"{r:g}%", GROWTH if mine else f"rgb{tuple(shade.tolist())}")
        if last - path.end > top * 0.05:  # skip labels that would overlap; hover and the table have them all
            last = path.end
            spot = {"x": path.t[-1], "y": last, "xanchor": "left", "xshift": 4}
            labels.append({**spot, "text": f"{r:g}%", "showarrow": False, "font": {"color": INK}})
    look = {"showlegend": False, "margin": {"l": 8, "r": 48, "t": 12, "b": 8}, "annotations": labels}
    show(fig, "Growth at each return", [top], height=430, **look)
    mine = any(np.isclose(r, p.cagr * 100) for r in rates)
    st.caption("Lighter lines are higher returns." + (" Your plan's return is the marigold line." if mine else ""))
    table(
        d,
        "Result at each yearly return",
        ["Invested", "End value", "Gain", "After tax", "Real value"],
        ["Return %", "XIRR %"],
    )


def compare_sip_lump(p: Plan, e: Econ):
    sip_p = replace(p, lump=0.0, events=())
    total = float(simulate(sip_p).invested[-1])
    if total <= 0:
        st.info("Enter a SIP amount in the sidebar to compare it with investing the same total on day one.")
        return
    st.markdown(
        md(
            f"The same {short(total)}, invested two ways: spread out as your SIP, or all on day one. "
            "Your own lumpsum and one-off amounts are left out. Add a market crash to test both."
        )
    )
    c = st.columns(2, gap="large")
    crash = c[0].slider("Market crash", 0, 70, 0, 5, format="%d%%", key="w_crash", persist_state="session")
    year = (
        c[1].slider("Crash in year", 1, p.years, key=within("w_crash_year", 3, 1, p.years), persist_state="session")
        if p.years > 1
        else 1
    )
    sip_p = replace(sip_p, shock_pct=float(crash), shock_year=float(year))
    lump_p = replace(sip_p, lump=total, sip=0.0, step_mode="None")
    a, b = simulate(sip_p), simulate(lump_p)
    stats(
        ("SIP ends at", short(a.end), f"{pct(plan_xirr(sip_p, a))} a year"),
        ("Day one ends at", short(b.end), f"{pct((b.end / total) ** (1 / p.years) - 1)} a year"),
        ("Ahead", "Day one" if b.end > a.end else "SIP", f"by {short(abs(a.end - b.end))}"),
        ("Lumpsum equal to the SIP", short(a.end / b.end * total), "Invested on day one, it ends at the same value"),
    )
    even = breakeven_crash(sip_p, lump_p)
    if even is None:
        st.markdown(f"Even a 90% crash in year {year} would not put the SIP ahead.")
    elif even == 0:
        st.markdown("The SIP is level or ahead even without a crash.")
    else:
        st.markdown(f"A crash of about **{even:.0f}%** in year {year} is where the SIP catches up.")
    fig = figure()
    line(fig, b.t, b.value, "All on day one", GROWTH)
    line(fig, a.t, a.value, "SIP", OTHER)
    line(fig, a.t, a.invested, "SIP, put in", PUT_IN, line={"dash": "dash"})
    show(fig, "Same money, two ways", np.concatenate([a.value, b.value, a.invested]))
    sizes = np.arange(0, 71, 5)
    ends = [[simulate(replace(q, shock_pct=float(x))).end for x in sizes] for q in (lump_p, sip_p)]
    fig = figure(xaxis={"ticksuffix": "%"})
    line(fig, sizes, ends[0], "All on day one", GROWTH)
    line(fig, sizes, ends[1], "SIP", OTHER)
    show(fig, f"End value by size of a crash in year {year}", ends[0] + ends[1], height=320, years=False)


def compare_spread(p: Plan, e: Econ):
    if not p.lump:
        st.info("Enter a lumpsum in the sidebar to compare investing it at once with spreading it out.")
        return
    st.markdown(
        md(
            f"Invest your {short(p.lump)} on day one, or park it somewhere safe and move it in a bit every month "
            "(a systematic transfer plan, or STP). Your SIP and one-off amounts are the same either way, "
            "so they are left out."
        )
    )
    c = st.columns(2, gap="large")
    longest = min(24, p.years * 12)
    months = c[0].slider(
        "Spread over",
        2,
        longest,
        format="%d months",
        key=within("w_stp_months", 12, 2, longest),
        persist_state="session",
    )
    park = c[1].slider(
        "Return while it waits", 0.0, 10.0, 6.0, 0.25, format="%.2f%% a year", key="w_stp_park", persist_state="session"
    )
    fall = c[0].slider("Market fall to test", 0, 70, 0, 5, format="%d%%", key="w_stp_fall", persist_state="session")
    month = c[1].slider(
        "Fall happens in month", 1, longest, key=within("w_stp_month", 6, 1, longest), persist_state="session"
    )
    q = replace(p, shock_pct=float(fall), shock_year=month / 12)
    r = spread(q, months, park / 100)
    a, b = r["day_one"][-1], r["spread"][-1]
    ahead = "Day one" if a > b else "Spreading"
    st.title(md(f"{ahead} ends {short(abs(a - b))} ahead" if abs(a - b) >= 1 else "Both end level"))
    even = spread_breakeven(p, months, park / 100, month)
    stats(
        ("Day one ends at", short(a)),
        (f"Spread over {months} months ends at", short(b), f"{change(b - a)} against day one", tone(round(b - a))),
        (
            "Fall that makes them level",
            "–" if even is None else pct(even / 100, 1),
            f"No fall in month {month} is enough" if even is None else f"If it happens in month {month}",
        ),
    )
    if even == 0:
        st.markdown("The waiting money earns at least as much as the market here, so spreading costs nothing.")
    elif even:
        st.markdown(
            f"Spreading only pays if the market drops by more than **{even:.1f}%** in month {month}. "
            "Otherwise the waiting money misses out on growth."
        )
    near = r["t"] <= min(p.years, max(months, month) / 12 + 1)  # further out the two lines look the same
    close_up = money_ticks([r["day_one"][near], r["spread"][near]], zero=False)
    fig = figure(xaxis={"title": {"text": "Month"}}, yaxis=close_up)
    line(fig, r["t"][near] * 12, r["day_one"][near], "All on day one", GROWTH)
    line(fig, r["t"][near] * 12, r["spread"][near], f"Spread over {months} months", OTHER)
    show(fig, "The first months, up close", years=False)
    rows = []
    for m in [m for m in (3, 6, 12, 18, 24) if m <= longest]:
        end, level = spread(q, m, park / 100)["spread"][-1], spread_breakeven(p, m, park / 100, month)
        level = "No fall is enough" if level is None else pct(level / 100, 1)
        rows.append(
            {"Months": m, "End value": end, "Against day one": end - a, f"Break-even fall in month {month}": level}
        )
    st.header("Other ways to spread it")
    table(pd.DataFrame(rows), "Result for each number of months", ["End value", "Against day one"])
    st.caption(
        "The fall is a one-time drop in that month; the market then grows at your expected return. "
        "Once all the money has moved in, a fall hits both ways equally. "
        "Fees apply only to money already moved in. Tax on the moves is not included."
    )


def compare_grid(p: Plan, e: Econ):
    c = st.columns(2)
    with c[0]:
        axis = pick("Yearly return against", ["Duration", "SIP amount"], "w_grid_axis")
    with c[1]:
        metric = pick("Show", ["End value", "Profit", "Multiple"], "w_grid_metric")
    if axis == "Duration":
        plans = {f"{y}y": replace(p, years=y) for y in (5, 10, 15, 20, 25, 30, 35)}
    elif p.sip:
        plans = {money(p.sip * f): replace(p, sip=p.sip * f) for f in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4)}
    else:
        st.info("Enter a SIP amount in the sidebar to compare SIP sizes.")
        return
    measure = {
        "End value": lambda x: x.end,
        "Profit": lambda x: x.end + x.taken[-1] - x.invested[-1],
        "Multiple": lambda x: (x.end + x.taken[-1]) / x.invested[-1] if x.invested[-1] else np.nan,
    }[metric]
    rates = list(range(10, 32, 2))
    z = np.array([[measure(simulate(replace(q, cagr=r / 100))) for q in plans.values()] for r in rates])
    fig = figure(
        {
            "type": "heatmap",
            "z": np.log10(np.maximum(z, 0.01)),  # values span several orders of magnitude
            "x": list(plans),
            "y": [f"{r}%" for r in rates],
            "text": [[f"{v:.1f}x" if metric == "Multiple" else short(v) for v in row] for row in z],
            "texttemplate": "%{text}",
            "textfont": {"color": INK},
            "colorscale": [[0, "#1C2E3B"], [1, "#8A6420"]],
            "showscale": False,
            "xgap": 2,
            "ygap": 2,
            "hovertemplate": "%{y} a year, %{x}<br>%{text}<extra></extra>",
        },
        xaxis={"type": "category", "side": "top"},
        yaxis={"type": "category"},
    )
    title = f"{metric} by return and {'duration' if axis == 'Duration' else 'SIP amount'}"
    show(fig, title, height=520, years=False, hovermode="closest")
    st.caption("Rows are yearly returns before fees. Brighter means more.")


def view_goal(p: Plan, e: Econ, S: dict):
    c = st.columns(2, vertical_alignment="bottom")
    target = c[0].number_input(
        "How much do you want to have?",
        1.0,
        None,
        10_000_000.0,
        100_000.0,
        "%.0f",
        key="w_goal",
        persist_state="session",
    )
    today = c[1].checkbox(
        "This is in today's money, so allow for inflation", key="w_goal_today", persist_state="session"
    )
    goal = target * (1 + e.infl) ** p.years if today else target
    gap = S["value"] - goal
    st.title(md(f"Your plan ends {short(abs(gap))} {'above' if gap >= 0 else 'short of'} {short(goal)}"))
    when = first_time(S["path"], S["path"].value >= goal)
    note = f"{short(target)} today is the same as {short(goal)} in {duration(p.years)}. " if today else ""
    if when is not None:
        if gap < 0:
            note += (
                f"You pass it after {duration(when)}, but do not stay above it."
                if when
                else "You start above it, but do not stay there."
            )
        else:
            note += f"You get there after {duration(when)}." if when else "Your lumpsum is already enough."
    if note:
        st.markdown(md(note))

    def need(x, when):
        return ("–", "") if not np.isfinite(x) else ("Nothing more", "Already enough") if x <= 0 else (money(x), when)

    g = goal_numbers(p, goal)
    every = f"every {EVERY[p.ppy]}"
    st.header(md(f"Ways to reach {short(goal)} in {duration(p.years)}"))
    stats(
        ("SIP, keeping your lumpsum", *need(g["sip_given_lump"], every)),
        ("Lumpsum, keeping your SIP", *need(g["lump_given_sip"], "today")),
        ("SIP alone", *need(g["sip_only"], every)),
        ("Lumpsum alone", *need(g["lump_only"], "today")),
    )
    rates = [10, 12, 15, 18, 20, 22, 24, 26]
    sips = [max(goal_numbers(replace(p, cagr=r / 100), goal)["sip_only"], 0) for r in rates]
    if np.isfinite(sips).all():
        fig = bars([f"{r}%" for r in rates], sips, f"SIP {every}")
        show(fig, f"SIP needed {every} at each return, with no lumpsum", sips, height=320, years=False)
    st.caption(
        "Uses your fees, step-up, pause and one-off amounts, and leaves enough for anything you take out. Before tax."
    )


def view_risk(p: Plan, e: Econ, S: dict):
    page = pick(
        "Risk", ["Simulated futures", "Real history", "Every start date"], "w_risk", label_visibility="collapsed"
    )
    if page == "Real history":
        risk_history(p)
    elif page == "Every start date":
        risk_every_start(p)
    else:
        risk_simulated(p, S)


def risk_simulated(p: Plan, S: dict):
    st.markdown("Markets do not rise in a straight line. This runs your plan through many random markets.")
    c = st.columns(2, gap="large")
    vol = c[0].slider(
        "How bumpy the market is (volatility)",
        1,
        50,
        15,
        format="%d%%",
        key="w_vol",
        persist_state="session",
        help="Typical yearly swing. Broad share indexes are often around 15 to 20%.",
    )
    target = c[1].number_input(
        "Amount you need (optional)", 0.0, step=100_000.0, format="%.0f", key="w_mc_target", persist_state="session"
    )
    with st.expander("Simulation settings"):
        c = st.columns(2, gap="large")
        runs = c[0].slider("Number of simulations", 500, 5000, 2000, 500, key="w_runs", persist_state="session")
        seed = c[1].number_input(
            "Random seed", 0, 10_000, 42, key="w_seed", persist_state="session", help="Same seed, same result."
        )
    t, bands, final, taken = simulate_futures(p, vol / 100, runs, seed)
    put_in = S["invested"]
    items = [
        ("Bad case", short(bands[0, -1]), "1 in 20 end lower"),
        ("Middle case", short(bands[2, -1]), "Half end higher, half lower"),
        ("Good case", short(bands[4, -1]), "1 in 20 end higher"),
        ("Chance of a loss", pct((final + taken < put_in).mean(), 1), "Getting back less than you put in"),
        ("Chance of matching your plan", pct((final >= S["value"]).mean(), 0), f"{short(S['value'])} or more"),
    ]
    planned = -sum(a for _, a in one_offs(p) if a < 0)
    if planned:  # more useful than the chance of matching the plan, which is always near half
        items[-1] = (
            "Chance of covering withdrawals",
            pct((taken >= planned - 1).mean(), 1),
            f"All {short(planned)} in full",
        )
    if target:
        items.append(("Chance of reaching your amount", pct((final >= target).mean(), 0), f"{short(target)} or more"))
    stats(*items)
    fig = fan(t, bands)
    line(fig, S["path"].t, S["path"].invested, "You put in", PUT_IN, line={"dash": "dash"})
    show(fig, "Range of outcomes", bands, height=430)

    counts, edges = np.histogram(final[final <= np.percentile(final, 99)], bins=40)
    at = max(0.0, put_in - S["taken"])
    edge = {"type": "line", "x0": at, "x1": at, "y0": 0, "y1": 1, "xref": "x", "yref": "y domain"}
    note = {"x": at, "y": 1, "xref": "x", "yref": "y domain", "xanchor": "left", "yanchor": "top", "showarrow": False}
    note |= {"text": "Put in, less taken out" if S["taken"] else "You put in", "font": {"color": INK}}
    fig = figure(
        {
            "type": "bar",
            "x": (edges[:-1] + edges[1:]) / 2,
            "y": counts / len(final) * 100,
            "marker": {"color": GROWTH},
            "customdata": [f"{short(a)} to {short(b)}" for a, b in pairwise(edges)],
            "hovertemplate": "%{customdata}<br>%{y:.1f}% of simulations<extra></extra>",
        },
        xaxis={k: v for k, v in money_ticks(edges).items() if k != "range"},
        yaxis={"ticksuffix": "%"},
        shapes=[{**edge, "line": {"color": PUT_IN, "dash": "dash"}}],
        annotations=[note],
    )
    show(fig, "Where simulations end up", height=320, years=False, bargap=0.1, barcornerradius=2, hovermode="closest")
    st.caption("The top 1% of results is left out of the last chart so the rest is readable. Tax is not included.")


def price_form(button, key, dates=None):
    """Ask for a ticker or a CSV. Returns (name, prices) of the last successful load, or None."""
    now = pd.Timestamp.today().normalize().date()
    first = pd.Timestamp("1950-01-01").date()
    c = st.columns(3)
    hint = "Examples: ^NSEI, ^GSPC, RELIANCE.NS, VOO"
    ticker = (
        c[0].text_input("Yahoo Finance ticker", "^NSEI", key="w_ticker", persist_state="session", help=hint).strip()
    )
    start, end = first, now
    if dates:
        start = c[1].date_input(
            "From", min_value=first, max_value=now, key=within("w_from", dates, first, now), persist_state="session"
        )
        end = c[2].date_input(
            "To", min_value=first, max_value=now, key=within("w_to", now, first, now), persist_state="session"
        )
    upload = st.file_uploader("Or use your own prices: a CSV with Date and Close columns", type="csv")
    if st.button(button, type="primary"):
        try:
            if not upload and not ticker:
                raise ValueError("no ticker was entered")
            prices = check_prices(read_price_csv(upload) if upload else fetch_prices(ticker, start, end))
            st.session_state[key] = (upload.name if upload else ticker, prices)
        except ImportError:
            st.error("Downloading needs the yfinance package. Install it, or upload a CSV instead.")
        except Exception as ex:  # network, ticker and file problems all end here
            st.error(
                md(f"Could not load prices: {ex}. Check your connection, the ticker and the dates, or upload a CSV.")
            )
    return st.session_state.get(key)


def risk_every_start(p: Plan):
    st.markdown(
        f"One stretch of history can be lucky. This runs your {p.years}-year plan from every possible start month "
        "in the market's past. Fees and tax are not included."
    )
    loaded = price_form("Test every start date", "all_prices")
    if not loaded:
        return
    name, prices = loaded
    span = (prices.index[-1] - prices.index[0]).days / 365.25
    years = min(p.years, int(span - 1))  # leave at least a year of start dates
    if years < 1:
        st.error(md(f"{name} has only {duration(span)} of prices. This test needs at least two years."))
        return
    if years < p.years:
        st.warning(
            md(
                f"{name} has {duration(span)} of prices, which is too short for your {p.years}-year plan. "
                f"Showing its first {duration(years)} instead."
            )
        )
    d = test_every_start(prices, replace(p, years=years)).dropna(subset=["xirr"]).sort_values("xirr")
    if d.empty:
        st.info("There is no return to show: nothing is invested in this period, or the prices have long gaps.")
        return
    worst, middle, best = (d.iloc[i] for i in (0, (len(d) - 1) // 2, -1))
    st.title(md(f"{pct(worst.xirr, 1)} a year from the worst start, {pct(best.xirr, 1)} from the best"))
    st.markdown(
        md(
            f"{len(d)} start months in {name}, from {d.start.min():%b %Y} to {d.start.max():%b %Y}, "
            f"each held for {duration(years)}."
        )
    )
    reached = (d.xirr >= p.cagr).mean()
    stats(
        ("Middle start", f"{pct(middle.xirr, 1)} a year", "Half did better, half did worse"),
        (
            "Ended with a loss",
            pct((d.final + d.taken < d.invested).mean(), 0),
            "Got back less than was put in",
        ),
        (f"Reached your {p.cagr * 100:g}%", pct(reached, 0), f"{round(reached * len(d))} of {len(d)} start months"),
    )
    by_date = d.sort_values("start")
    rate = {"fmt": lambda v: f"{v:.1f}%"}
    fig = figure(yaxis={"ticksuffix": "%", "rangemode": "tozero"})
    line(fig, by_date.start, by_date.xirr * 100, "Your yearly return", GROWTH, line={"width": 3}, **rate)
    line(fig, by_date.start, np.full(len(d), p.cagr * 100), "What you expect", MUTED, line={"dash": "dash"}, **rate)
    show(fig, "Yearly return by start month", height=400, years=False)
    rows = [
        {
            "Start": label,
            "Month": f"{x.start:%b %Y}",
            "You put in": x.invested,
            **({"Taken out": x.taken} if d.taken.any() else {}),
            "End value": x.final,
            "Yearly return %": x.xirr * 100,
        }
        for label, x in (("Worst", worst), ("Middle", middle), ("Best", best))
    ]
    table(
        pd.DataFrame(rows),
        "Worst, middle and best start months",
        ["You put in", "Taken out", "End value"],
        ["Yearly return %"],
    )
    st.caption(
        "Neighbouring start months share most of the same years, so this is far fewer independent tests than it looks. "
        "A market's past does not limit what it does next."
    )


def risk_history(p: Plan):
    st.markdown(
        "Runs your lumpsum, SIP, step-up, pause and one-off amounts on real market prices. "
        "Fees and tax are not included."
    )
    loaded = price_form(
        "Run on real prices", "prices", (pd.Timestamp.today() - pd.DateOffset(years=min(p.years, 15))).date()
    )
    if not loaded:
        return
    name, prices = loaded
    d, b = backtest(prices, p)
    paid_out = f"paid out {short(b['taken'])} and " if b["taken"] else ""
    st.title(md(f"{short(b['invested'])} in {name} {paid_out}became {short(b['final'])}"))
    if d.index[-1] < prices.index[-1]:
        why = f" Later prices are not used, because your plan is {duration(p.years)} long."
    elif b["years"] < p.years - 0.1:
        why = f" That is as far as the prices go; your plan is {duration(p.years)} long."
    else:
        why = ""
    st.markdown(f"{d.index[0]:%d %b %Y} to {d.index[-1]:%d %b %Y}, {duration(b['years'])}.{why}")
    stats(
        ("Your yearly return (XIRR)", pct(b["xirr"])),
        ("Market's yearly growth", pct(b["index_cagr"]), "First price to last price"),
        ("Worst fall", pct(b["max_dd"], 1), "Market, from a peak to the next low"),
        ("All on day one", short(b["day_one"]), "Same total, invested at the start"),
    )
    fig = figure()
    line(fig, d.index, d["plan"], "Your plan", GROWTH, line={"width": 3})
    line(fig, d.index, d["day_one"], "All on day one", OTHER)
    line(fig, d.index, d["invested"], "You put in", PUT_IN, line={"dash": "dash"})
    show(fig, "Your plan on real prices", d.to_numpy(), height=430, years=False)


def view_costs(p: Plan, e: Econ, S: dict):
    if S["post_tax"] <= 0:
        st.info("Nothing is left at the end of this plan, so there are no costs to break down.")
        return
    gross = simulate(replace(p, expense=0.0)).end
    fees, erosion = gross - S["value"], S["post_tax"] - S["real"]
    st.title(md(f"{short(gross)} before costs is worth {short(S['real'])} in today's money"))
    st.markdown(
        md(
            f"Fees take {fees / gross * 100:.1f}% of the end value. Inflation takes "
            f"{erosion / S['post_tax'] * 100:.1f}% of what is left. "
            + ("" if e.tax_on else "Tax is off; turn it on in the sidebar under Fees, inflation and tax.")
        )
    )
    steps = [gross, -fees, S["post_tax"] - S["value"], -erosion, S["real"]]
    fig = figure(
        {
            "type": "waterfall",
            "x": ["Before costs", "Fees", "Tax", "Inflation", "Today's money"],
            "measure": ["absolute", "relative", "relative", "relative", "total"],
            "y": steps,
            "text": [short(v) for v in steps],
            "textposition": "outside",
            "cliponaxis": False,
            "hoverinfo": "skip",
            "connector": {"line": {"color": LINE}},
            "decreasing": {"marker": {"color": LOSS}},
            "increasing": {"marker": {"color": GROWTH}},
            "totals": {"marker": {"color": GROWTH}},
        }
    )
    show(fig, "Where the money goes", [gross], height=400, years=False)
    rates = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
    ends = np.array([simulate(replace(p, expense=r / 100)).end for r in rates])
    show(bars([f"{r:g}%" for r in rates], ends, "End value"), "End value at each yearly fee", ends, 340, years=False)
    lost = ends[0] - ends
    d = pd.DataFrame(
        {"Yearly fee %": rates, "End value": ends, "Lost to fees": lost, "Share lost %": lost / ends[0] * 100}
    )
    table(d, "Cost of each yearly fee", ["End value", "Lost to fees"], ["Yearly fee %", "Share lost %"])


def view_withdraw(p: Plan, e: Econ, S: dict):
    own = st.checkbox(
        md(f"Start from a different amount than your plan's {short(S['post_tax'])}" + (" after tax" * e.tax_on)),
        key="w_own",
        persist_state="session",
    )
    corpus = S["post_tax"]
    if own:
        corpus = st.number_input(
            "Starting amount", 1.0, None, 10_000_000.0, 100_000.0, "%.0f", key="w_corpus", persist_state="session"
        )
    if corpus <= 0:
        st.info("Your plan ends with nothing left. Tick the box above to try a different amount.")
        return
    c = st.columns(3, vertical_alignment="bottom")
    monthly = c[0].number_input(
        "Take out each month", 0.0, None, 50_000.0, 1000.0, "%.0f", key="w_monthly", persist_state="session"
    )
    ret = c[1].number_input(
        "Return on what is left (% a year)", 0.0, 30.0, 8.0, 0.5, key="w_ret", persist_state="session"
    )
    step = c[2].number_input("Raise it every year by (%)", 0.0, 20.0, 5.0, 0.5, key="w_raise", persist_state="session")
    d, empty = withdraw(corpus, monthly, ret / 100, step)
    st.title(md(f"{short(corpus)} lasts {duration(empty / 12) if empty else 'more than 60 years'}"))
    stats(
        ("First-year withdrawal rate", pct(monthly * 12 / corpus), "Share of the starting amount"),
        ("Total taken out", short(d["withdrawn"].iloc[-1]), f"Over {duration((len(d) - 1) / 12)}"),
        ("Left at the end", short(d["balance"].iloc[-1])),
    )
    fig = figure()
    line(fig, d["month"] / 12, d["balance"], "Money left", GROWTH, fill="tozeroy", fillcolor="rgba(204,143,36,.16)")
    line(fig, d["month"] / 12, d["withdrawn"], "Taken out so far", PUT_IN)
    show(fig, "If the return is the same every year", d[["balance", "withdrawn"]].to_numpy())

    st.header("If markets are bumpy")
    st.markdown("A few bad years early on can empty the account even when the average return is fine.")
    c = st.columns(2, gap="large")
    years = c[0].slider("It has to last", 1, 60, 30, format="%d years", key="w_wd_years", persist_state="session")
    vol = c[1].slider(
        "How bumpy the market is (volatility)",
        0,
        40,
        10,
        format="%d%%",
        key="w_wd_vol",
        persist_state="session",
        help="Typical yearly swing. All shares is often 15 to 20%; a mix with bonds is lower.",
    )
    t, bands, lasts, safe = simulate_withdrawals(corpus, monthly, ret / 100, step, vol / 100, years)
    stats(
        (f"Chance it lasts {duration(years)}", pct(lasts, 1), "Out of 2,000 simulated markets"),
        ("Most you could take each month", short(safe), f"To last {duration(years)} in 9 of 10 markets"),
        ("Left in the middle case", short(bands[2, -1]), f"After {duration(years)}"),
        ("Left in a bad case", short(bands[0, -1]), "1 in 20 end lower"),
    )
    show(fan(t, bands), "Money left in simulated markets", bands, height=400)
    st.caption("Amounts are not adjusted for inflation. Tax on growth while you withdraw is not included.")


def view_save(p: Plan, e: Econ, S: dict):
    saved = st.session_state.setdefault("saved", [])
    c = st.columns([3, 1], vertical_alignment="bottom")
    name = c[0].text_input("Name this plan", f"{p.cagr * 100:g}% for {duration(p.years)}")
    if c[1].button("Save plan", type="primary", width="stretch"):
        row = {
            "Name": name,
            "Lumpsum": p.lump,
            "SIP": p.sip,
            "Every": EVERY[p.ppy],
            "Years": p.years,
            "Return %": p.cagr * 100,
            "Fees %": p.expense * 100,
            "Invested": S["invested"],
            "Taken out": S["taken"],
            "End value": S["value"],
            "XIRR %": S["xirr"] * 100,
            "Real value": S["real"],
        }
        saved.append((CUR[1], row, S["path"]))
        st.toast(md(f"Saved {name}"))
    same = [(row, path) for currency, row, path in saved if currency == CUR[1]]
    if len(same) < len(saved):
        others = ", ".join(sorted({currency for currency, *_ in saved} - {CUR[1]}))
        st.info(f"You also have plans saved in {others}. Switch the currency in the sidebar to see them.")
    if same:
        cash = ["Lumpsum", "SIP", "Invested", "Taken out", "End value", "Real value"]
        table(pd.DataFrame([r for r, _ in same]), "Saved plans side by side", cash, ["Return %", "Fees %", "XIRR %"])
        fig = figure()
        line(fig, S["path"].t, S["path"].value, "Plan in the sidebar", GROWTH, line={"width": 3})
        for i, (row, path) in enumerate(same):
            look = {"color": (PUT_IN, OTHER, INK)[i % 3], "dash": ("solid", "dash", "dot")[i // 3 % 3]}
            line(fig, path.t, path.value, html.escape(row["Name"]), None, line=look)
        show(fig, "Saved plans", np.concatenate([S["path"].value, *(x.value for _, x in same)]))
    if saved and st.button("Delete all saved plans"):
        st.session_state["saved"] = []
        st.rerun()
    st.caption("Saved plans last until you close or reload this page. Download a report to keep one.")

    st.header("Download a report")
    inputs = {
        "Currency": CUR[1],
        "Lumpsum": money(p.lump, plain=True),
        f"SIP every {EVERY[p.ppy]}": money(p.sip, plain=True),
        "Duration": duration(p.years),
        "Yearly return": pct(p.cagr),
        "Yearly fees": pct(p.expense),
        "Inflation": pct(e.infl),
        "Yearly step-up": {"Percent": f"{p.step_val:g}%", "Amount": money(p.step_val, plain=True)}.get(
            p.step_mode, "None"
        ),
        "SIP pause": f"{p.pause_len_m} months, after month {p.pause_start_m}" if p.pause_len_m else "None",
        "One-off amounts": ", ".join(one_off(*x, plain=True) for x in p.events if x[0] < p.years) or "None",
        "Tax": f"{e.tax_rate:g}% on gains above {money(e.exempt, plain=True)}" if e.tax_on else "Off",
    }
    results = {
        "You put in": money(S["invested"], plain=True),
        "Taken out": money(S["taken"], plain=True),
        "End value": money(S["value"], plain=True),
        "Profit": money(S["gain"], plain=True),
        "Total return": pct(S["abs_ret"]),
        "Yearly return (XIRR)": pct(S["xirr"]),
        "After tax": money(S["post_tax"], plain=True),
        "In today's money": money(S["real"], plain=True),
    }
    years = yearly_table(S["path"], p, e)

    rates = parse_rates(st.session_state.get("w_rates", "")) or parse_rates(DEFAULT_RATES)

    def excel():
        return to_excel(
            {
                "Inputs": pd.DataFrame(inputs.items(), columns=["Input", "Value"]),
                "Results": pd.DataFrame(results.items(), columns=["Result", "Value"]),
                "Yearly": years,
                "Returns compared": scenario_table(p, e, rates)[0],
            }
        )

    def pdf():
        cash = [c for c in years if c not in ("Year", "Return %")]
        rows = [[int(r["Year"]), *(money(r[k], plain=True) for k in cash)] for _, r in years.iterrows()]
        return to_pdf("Lumpsum and SIP report", {"Inputs": inputs, "Results": results}, ["Year", *cash], rows)

    # Each file is made when its button is clicked, so it does not slow down every redraw.
    look = {"icon": ":material/download:", "width": "stretch", "on_click": "ignore"}
    c = st.columns(3)
    c[0].download_button("CSV", lambda: years.to_csv(index=False), "yearly_breakdown.csv", "text/csv", **look)
    if find_spec("openpyxl"):
        c[1].download_button("Excel", excel, "sip_lumpsum_report.xlsx", **look)
    else:
        c[1].caption("Excel needs the openpyxl package.")
    if find_spec("fpdf"):
        c[2].download_button("PDF", pdf, "sip_lumpsum_report.pdf", "application/pdf", **look)
    else:
        c[2].caption("PDF needs the fpdf2 package.")


# ───────────────────────── page ─────────────────────────
VIEWS = {
    "Your plan": view_plan,
    "What if": view_what_if,
    "Compare": view_compare,
    "Goal": view_goal,
    "Risk": view_risk,
    "Costs": view_costs,
    "Withdraw": view_withdraw,
    "Save & export": view_save,
}


def one_off_form(years):
    """Add and remove one-off amounts. Returns them as (year, amount), money out being negative."""
    events = st.session_state.setdefault("one_offs", [])
    if years < 2:
        st.caption("One-off amounts need a plan of at least two years.")
        return events
    pick("Direction", ["Put in", "Take out"], "w_one_way", label_visibility="collapsed", width="stretch")
    st.number_input("Amount", 1.0, None, 500_000.0, 10_000.0, "%.0f", key="w_one_amount", persist_state="session")
    st.number_input(
        "At the end of year", 1, years - 1, key=within("w_one_year", 5, 1, years - 1), persist_state="session"
    )

    def add():  # reads the boxes at the click: values from the last redraw miss what was just typed
        now = st.session_state
        sign = -1 if now["w_one_way"] == "Take out" else 1
        events.append((int(now["w_one_year"]), sign * now["w_one_amount"]))
        events.sort()

    st.button("Add", on_click=add, icon=":material/add:", width="stretch")
    for i, (y, a) in enumerate(events):
        late = "" if y < years else " (not used: the plan ends first)"
        text = md(f"{one_off(y, a)}{late}")
        st.button(
            text, key=f"drop_{i}", on_click=events.pop, args=(i,), icon=":material/close:", help="Remove this amount"
        )
    return events


def sidebar():
    global CUR

    def echo(x):  # number boxes cannot show separators, so spell large amounts out
        if x >= 1000:
            st.caption(md(money(x) if short(x) == money(x) else f"{money(x)}, or {short(x)}"))

    with st.sidebar:
        st.header("Your plan")
        CUR = CURRENCIES[st.selectbox("Currency", list(CURRENCIES))]
        lump = st.number_input("Lumpsum to invest now", min_value=0.0, value=4_000_000.0, step=10_000.0, format="%.0f")
        echo(lump)
        sip = st.number_input("SIP amount", min_value=0.0, value=10_000.0, step=500.0, format="%.0f")
        echo(sip)
        freq = pick("SIP frequency", list(FREQ), "w_freq", width="stretch")
        years = st.slider("For how long", 1, 50, 15, format="%d years")
        cagr = st.number_input(
            "Expected return (% a year)",
            -20.0,
            60.0,
            20.0,
            0.5,
            help="Before fees. Nobody knows this in advance, so try several values under Compare.",
        )
        index, past = MARKET[CUR[1]]
        st.caption(md(f"For scale: the {index} grew {past}% a year from {MARKET_SPAN}, before dividends."))
        with st.expander("Raise the SIP every year"):
            mode = pick("Step-up", ["None", "Percent", "Amount"], "w_step_mode", label_visibility="collapsed")
            step = 0.0
            if mode == "Percent":
                step = st.number_input("Raise by (%)", 0.0, 100.0, 10.0, 1.0, key="w_step_pct", persist_state="session")
            elif mode == "Amount":
                step = st.number_input(
                    "Raise by (amount)", 0.0, None, 500.0, 100.0, "%.0f", key="w_step_amt", persist_state="session"
                )
        with st.expander("One-off money in or out"):
            events = one_off_form(years)
        with st.expander("Fees, inflation and tax"):
            fee = st.number_input("Fund fees (% a year)", 0.0, 5.0, 0.5, 0.05)
            infl = st.number_input("Inflation (% a year)", 0.0, 20.0, 7.0, 0.25)
            tax_on = st.toggle("Tax the profit at the end")
            rate = st.number_input("Tax rate (%)", 0.0, 60.0, 12.5, 0.5, disabled=not tax_on)
            exempt = st.number_input(
                "Tax-free profit", 0.0, None, 125_000.0, 5000.0, format="%.0f", disabled=not tax_on
            )
            st.caption("Check the tax figures against your own country's rules.")
        with st.expander("Pause the SIP"):
            pause_len = st.number_input("Pause for (months)", 0, 120, 0)
            pause_at = st.number_input("Starting after (months)", 0, 600, 0, disabled=not pause_len)
    plan = Plan(
        lump,
        sip,
        FREQ[freq],
        years,
        round(cagr / 100, 6),
        round(fee / 100, 6),
        mode,
        step,
        pause_at,
        pause_len,
        events=tuple(events),
    )
    return plan, Econ(infl / 100, tax_on, rate, exempt)


def main():
    st.set_page_config(page_title="Lumpsum and SIP planner", page_icon=":material/trending_up:", layout="wide")
    # Set here, not in .streamlit/config.toml, so the other apps in this folder keep their own look.
    if st_config.get_option("theme.primaryColor") != ACCENT:
        for k, v in THEME.items():
            st_config.set_option(f"theme.{k}", v)
        st.rerun()
    st.html(CSS)

    p, e = sidebar()
    view = pick("Section", list(VIEWS), "w_view", label_visibility="collapsed")
    S = summarize(p, e)
    if S["invested"] <= 0:
        st.info("Enter a lumpsum or a SIP amount in the sidebar to see your plan.")
        return
    if view != "Your plan":
        st.caption(md(f"Your plan: {describe(p)}. It ends at {short(S['value'])}."))
    planned = -sum(a for _, a in one_offs(p) if a < 0)
    if planned - S["taken"] >= 1:
        st.warning(
            md(
                f"You want to take out {short(planned)} in one-off amounts, but the plan can only cover "
                f"{short(S['taken'])}. Take out less, or later."
            )
        )
    st.fragment(VIEWS[view])(p, e, S)  # its own controls then redraw only this section, not the sidebar
    st.divider()
    st.caption("These are projections from the numbers you enter, not investment advice. Real markets go up and down.")


if __name__ == "__main__":
    if "--check" in sys.argv:
        _self_check()
    elif st.runtime.exists():
        main()
    else:  # plain `python Stremlit_SIP_lumpsum.py`
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))
