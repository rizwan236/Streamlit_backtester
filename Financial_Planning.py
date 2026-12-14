# /// script
# requires-python = ">=3.14"
# dependencies = ["streamlit>=1.68.0", "pandas", "numpy", "plotly", "openpyxl"]
# ///
"""
Financial Planning Studio: retirement, goals, home loan and one shared monthly budget, in one dark-mode app.

Run:    uv run Financial_Planning.py            (opens in your browser, on this computer only)
Check:  uv run Financial_Planning.py --check    (tests the maths, no browser)
Needs:  Python 3.14 and Streamlit 1.68 or newer. uv installs both, and the rest, from the list above.

Educational estimates only, not financial advice.
"""

import json
import math
import re
import subprocess
import sys
from collections import namedtuple
from datetime import date
from html import escape
from io import BytesIO
from string.templatelib import Template
from types import SimpleNamespace
from typing import NamedTuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import config
from streamlit.runtime.scriptrunner import get_script_run_ctx

ss = st.session_state

# ───────────────────────── look and feel ─────────────────────────
INK, PANEL, LINE = "#0F1520", "#161E2C", "#2B3648"
TEXT, MUTED = "#E8ECF3", "#A3AFC1"
GOLD, BLUE, TEAL = "#C4841D", "#4A8FE7", "#2BA36B"  # chart series, checked for colour-blind separation on INK
GOOD, BAD = "#5CCB98", "#FF8A75"  # status only, always next to an icon or words
FONT = "Anek Latin, Segoe UI, sans-serif"
OPTIONS = {
    "client.toolbarMode": "minimal",
    "global.disableWidgetStateDuplicationWarning": True,  # inputs get a default and a stored value on purpose, see field()
    "theme.base": "dark",
    "theme.primaryColor": "#F0B042",
    "theme.backgroundColor": INK,
    "theme.secondaryBackgroundColor": PANEL,
    "theme.textColor": TEXT,
    "theme.borderColor": LINE,
    "theme.baseRadius": "8px",
    "theme.showWidgetBorder": True,
    "theme.showSidebarBorder": True,
    "theme.font": "Anek Latin:https://fonts.googleapis.com/css2?family=Anek+Latin:wght@400..700&display=swap, Segoe UI, sans-serif",
}

if __name__ == "__main__" and "--check" not in sys.argv and get_script_run_ctx(suppress_warning=True) is None:
    # Started with plain python: hand over to Streamlit.
    flags = ["--server.address=localhost", *(f"--{key}={value}" for key, value in OPTIONS.items())]
    try:
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__, *flags, *sys.argv[1:]]))
    except KeyboardInterrupt:
        sys.exit()


def icon_css(color, path):
    """An SVG as a CSS background, because st.html strips inline <svg>."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2">{path}</svg>'
    return f'url("data:image/svg+xml,{quote(svg)}") center / contain no-repeat'


CSS = f"""<style>
[data-testid="stCaptionContainer"] {{ color: {MUTED}; opacity: 1; }}
[data-testid="stBaseButton-primary"] {{ color: {INK}; font-weight: 600; }}
.block-container {{ padding-top: 5rem; max-width: 1240px; }}
.verdict {{ display: flex; gap: .9rem; align-items: flex-start; }}
.verdict i {{ flex: none; width: 2rem; height: 2rem; margin-top: .35rem; }}
.verdict .good {{ background: {icon_css(GOOD, '<circle cx="12" cy="12" r="10"/><path d="m8 12.5 2.7 2.7L16 9.5"/>')}; }}
.verdict .bad {{ background: {icon_css(BAD, '<path d="M12 3 2 20.5h20z"/><path d="M12 10v5m0 2v.6"/>')}; }}
.verdict h1 {{ font-size: clamp(1.6rem, 3.4vw, 2.4rem); line-height: 1.15; font-weight: 600; margin: 0; padding: 0;
  max-width: 32ch; text-wrap: balance; letter-spacing: -.01em; }}
.verdict p {{ color: {MUTED}; font-size: 1.08rem; line-height: 1.5; margin: .5rem 0 0; max-width: 62ch; }}
.track {{ display: flex; gap: 2px; height: 14px; margin: .6rem 0 .7rem; }}
.track i {{ min-width: 3px; border-radius: 3px; }}
.key {{ display: flex; flex-wrap: wrap; gap: .3rem 1.6rem; margin: 0; padding: 0 !important; list-style: none; color: {MUTED}; }}
.key li {{ margin: 0; font-size: .95rem; }}
.key b {{ color: {TEXT}; font-weight: 600; }}
.key i {{ display: inline-block; width: .7rem; height: .7rem; border-radius: 3px; margin-right: .45rem; }}
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1rem 1.5rem; margin: .4rem 0;
  padding: 1rem 0 !important; border-block: 1px solid {LINE}; }}
.stats dt {{ color: {MUTED}; font-size: .95rem; font-weight: 400; }}
.stats dd {{ margin: .1rem 0 0; font-size: 1.55rem; font-weight: 600; line-height: 1.25; }}
.stats small {{ display: block; font-size: .88rem; font-weight: 400; color: {MUTED}; }}
@media (max-width: 768px) {{ /* the menu and inputs are behind this button on phones, so say so */
  [data-testid="stExpandSidebarButton"] {{ width: auto; padding-inline: .6rem; }}
  [data-testid="stExpandSidebarButton"]::after {{ content: "Menu and inputs"; margin-left: .4rem; color: {TEXT}; }}
}}
</style>"""
HATCH = f"repeating-linear-gradient(45deg, {BAD} 0 4px, {INK} 4px 7px)"


# ───────────────────────── inputs ─────────────────────────
# One table drives the widgets, the limits, the defaults and the save file.
# Keys match files saved by earlier versions of this app.
Field = namedtuple(
    "Field", "label default lo hi step help options money", defaults=(None, None, None, None, None, False)
)


def amount(label, default, step=1000, help=None, lo=0):
    return Field(label, default, lo, 10**13, step, help, None, True)


def percent(label, default, hi=30.0, step=0.5, help=None, lo=0.0):
    return Field(label + " (%)", default, lo, hi, step, help)


def count(label, default, lo, hi, help=None):
    return Field(label, default, lo, hi, 1, help)


CURRENCIES = ["₹ Lakh/Crore", "$ Million/Thousand", "₹ Plain", "$ Plain"]
REDUCE = ["Reduce tenure", "Reduce EMI"]
ON_RATE_CHANGE = ["Keep EMI, change tenure", "Keep tenure, change EMI"]
MAX_MONTHS = 480  # no loan runs past 40 years
RATE_CHANGES = 5
OTHER_INCOME = ["Pension or annuity", "Rent or other income"]
GOALS = [
    ("Child education", 2500000, 15, 8.0, 12.0, 200000),
    ("Car", 1200000, 5, 5.0, 9.0, 0),
    ("Wedding", 3000000, 10, 6.0, 11.0, 0),
    ("Vacation", 500000, 3, 5.0, 8.0, 0),
    ("Home renovation", 1500000, 7, 6.0, 10.0, 0),
    ("Other", 1000000, 8, 6.0, 10.0, 0),
]
FIELDS = {
    "p_cur": Field("Currency and number style", CURRENCIES[0], options=CURRENCIES),
    "p_real": Field("Show in today's money", False, help="Removes inflation, so amounts mean what they buy today."),
    "p_r_age": count("Your age now", 30, 18, 80),
    "p_r_ret": count("Retire at age", 60, 19, 90, "At least a year after your age now."),
    "p_r_life": count("Plan until age", 85, 20, 110, "How long the money has to last. Planning past 85 is safer."),
    "p_r_sav": amount("Saved so far", 1000000, 50000),
    "p_r_sip": amount("Retirement SIP a month", 30000, help="What you invest every month until you retire."),
    "p_r_su": percent("Raise SIP every year by", 5.0),
    "p_r_exp": amount("Monthly spending in retirement", 60000, help="In today's money. Inflation is added for you."),
    "p_r_pre": percent("Return before retirement", 12.0),
    "p_r_post": percent("Return after retirement", 8.0),
    "p_r_inf": percent("Inflation", 6.0, 20.0),
    "p_r_lump": amount("One-time investment", 0, 50000, "A bonus, inheritance or sale you plan to invest."),
    "p_r_la": count("Invest it at age", 30, 18, 89, "Between your age now and the year before you retire."),
    "p_r_pf": count("Pause SIP from age", 0, 0, 89, "Leave both pause ages at 0 for no break."),
    "p_r_pt": count("Restart SIP at age", 0, 0, 90),
    "p_r_ls": amount(
        "EPF, NPS or gratuity", 0, 50000, "The lump sum you expect on the day you retire, not its value today."
    ),
    "p_r_vol": percent(
        "Yearly ups and downs",
        12.0,
        40.0,
        help="Volatility. Equity funds are often 15-20%, balanced funds near 10%.",
        lo=1.0,
    ),
    "p_r_n": count("Simulated markets", 1000, 200, 5000),
    "p_r_sp": Field(
        "Best and worst case, return points either side",
        2.0,
        0.5,
        5.0,
        0.5,
        "Inflation moves half as much, the other way.",
    ),
    "p_g_n": count("Number of goals", 3, 1, len(GOALS)),
    "p_g_inc": amount("Monthly income", 150000, 5000),
    "p_g_ex": amount(
        "Monthly expenses", 80000, 5000, "Leave out SIPs and extra loan payments. They are added for you."
    ),
    "p_b_loan": Field("I have a home loan", True),
    "p_b_emi": Field("My expenses include the home loan EMI", True),
    "p_g_su": percent("Raise SIPs every year by", 5.0),
    "p_g_pf": count(
        "Pause SIPs after month", 0, 0, 600, "Months from today. Only used when the pause length is above 0."
    ),
    "p_g_pn": count("Pause length in months", 0, 0, 60),
    "p_l_p": amount("Loan amount", 5000000, 100000, lo=1000),
    "p_l_r": percent("Interest rate a year", 8.5, 25.0, 0.05),
    "p_l_y": count("Tenure in years", 20, 1, 40),
    "p_l_sy": count("First EMI year", date.today().year, 2000, 2100),
    "p_l_sm": count("First EMI month", date.today().month, 1, 12, "1 is January, 12 is December."),
    "p_l_mp": amount(
        "Extra loan payment a month", 5000, help="The amount in the loan's first year. Yearly rises are added for you."
    ),
    "p_l_mps": percent("Raise that extra every year by", 5.0, 50.0, 1.0),
    "p_l_yp": amount("Extra once a year", 100000, 10000),
    "p_l_ymo": count("Paid in month", 3, 1, 12, "1 is January, 12 is December."),
    "p_l_mode": Field(
        "Use extra payments to", REDUCE[0], options=REDUCE, help="Reducing the tenure saves the most interest."
    ),
    "p_l_rn": count("Number of rate changes", 0, 0, RATE_CHANGES, "For floating-rate loans."),
    "p_l_rmode": Field(
        "When the rate changes",
        ON_RATE_CHANGE[0],
        options=ON_RATE_CHANGE,
        help="If keeping the EMI would take the loan past 40 years, the EMI rises instead.",
    ),
    "p_l_ir": Field("Return if you invested instead, after tax (%)", 11.0, 0.0, 25.0, 0.5),
    "p_l_tax": Field("Include tax benefit", False),
    "p_l_slab": percent("Tax slab", 30.0, 50.0, 1.0),
    "p_l_li": amount("Interest deduction limit a year", 200000, 10000),
    "p_l_lp": amount("Principal deduction limit a year", 150000, 10000),
}
for i, (name, target, years, infl, ret, have) in enumerate(GOALS):
    FIELDS[f"p_g{i}_nm"] = Field("Goal name", name)
    FIELDS[f"p_g{i}_t"] = amount("Cost in today's money", target, 50000)
    FIELDS[f"p_g{i}_y"] = count("Years away", years, 1, 40)
    FIELDS[f"p_g{i}_i"] = percent("Price rise a year", infl, 20.0)
    FIELDS[f"p_g{i}_r"] = percent("Expected return a year", ret)
    FIELDS[f"p_g{i}_e"] = amount("Already saved for it", have, 50000)
for i in range(3):
    FIELDS[f"p_l_lm{i}"] = count(
        f"Payment {i + 1}: loan month", 0, 0, 480, "Month 1 is your first EMI. 0 means not used."
    )
    FIELDS[f"p_l_la{i}"] = amount(f"Payment {i + 1}: amount", 0, 50000)


for i, name in enumerate(OTHER_INCOME):
    FIELDS[f"p_r_oa{i}"] = amount(
        f"{name} a month", 0, help="The amount when it starts, in that year's money. Counted only after you retire."
    )
    FIELDS[f"p_r_os{i}"] = count("Starts at age", 60, 18, 110)
    FIELDS[f"p_r_og{i}"] = percent("Rises every year by", 0.0 if i == 0 else 5.0, 20.0)
for i in range(RATE_CHANGES):
    FIELDS[f"p_l_rr{i}"] = percent(f"Change {i + 1}: new rate", 8.5, 25.0, 0.05)
    FIELDS[f"p_l_ry{i}"] = count(f"Change {i + 1}: from year", date.today().year + 1 + i, 2000, 2140)
    FIELDS[f"p_l_rm{i}"] = count(f"Change {i + 1}: from month", 1, 1, 12, "1 is January, 12 is December.")


def clean(key, value):
    """Turn an untrusted value into one the field accepts. Raises ValueError/TypeError if it cannot."""
    f = FIELDS[key]
    if f.options:
        if value not in f.options:
            raise ValueError(key)
        return value
    if isinstance(f.default, bool):
        return bool(value)
    if isinstance(f.default, str):
        # Control characters break Excel files, and a leading = + - @ makes spreadsheets read a name as a formula.
        return re.sub(r"[\x00-\x1f\x7f\ud800-\udfff]", "", str(value)).lstrip("=+-@ ")[:60]
    value = type(f.default)(value)
    if not math.isfinite(value):
        raise ValueError(key)
    return min(max(value, f.lo), f.hi)


def goal_name(x, i):
    return clean(f"p_g{i}_nm", x[f"p_g{i}_nm"]).strip() or f"Goal {i + 1}"


def prepare_state():
    """Fill defaults and keep dependent inputs consistent. KEEP makes values survive a change of page."""
    # Write only what is missing or out of range: writing to an input resets its box, losing what is being typed there.
    for key, f in FIELDS.items():
        ss.setdefault(key, f.default)
    limit("p_r_ret", lo=ss.p_r_age + 1)
    limit("p_r_life", lo=ss.p_r_ret + 1)
    limit("p_r_la", ss.p_r_age, ss.p_r_ret - 1)
    for i in range(len(OTHER_INCOME)):
        limit(f"p_r_os{i}", lo=ss.p_r_age)
    for i in range(3):
        limit(f"p_l_lm{i}", hi=ss.p_l_y * 12)


def limit(key, lo=-math.inf, hi=math.inf):
    value = min(max(ss[key], lo), hi)
    if value != ss[key]:
        ss[key] = value


def load_inputs():
    """Upload callback: read a saved file, skipping anything unknown or unusable."""
    file = ss.get("upload")
    if not file:
        return
    try:
        data = json.load(file)
        items = data.items()
    except ValueError, AttributeError:
        ss.notice = "That file isn't a saved plan. Choose a JSON file you downloaded from this app."
        return
    loaded = 0
    for key, value in items:
        if key in FIELDS:
            try:
                ss[key] = clean(key, value)
                loaded += 1
            except ValueError, TypeError, OverflowError:
                pass
    ss.notice = f"Loaded {loaded} inputs." if loaded else "No inputs from this app were found in that file."


KEEP = {"persist_state": "session"}  # without this, Streamlit forgets an input when its page is not on screen


def field(key):
    # Every input gets its current value as its default. Streamlit sends a stored value to the browser only once, and
    # changing pages mid-update can lose that message, which left boxes empty or on the wrong choice.
    f = FIELDS[key]
    if f.options:
        return st.radio(f.label, f.options, f.options.index(ss[key]), key=key, help=f.help, **KEEP)
    if isinstance(f.default, bool):
        return st.toggle(f.label, ss[key], key=key, help=f.help, **KEEP)
    if isinstance(f.default, str):
        return st.text_input(f.label, ss[key], key=key, max_chars=60, **KEEP)
    value = st.number_input(f.label, f.lo, f.hi, ss[key], f.step, key=key, help=f.help, **KEEP)
    if f.money and value >= 1e5:
        st.caption(plain(money(value)))
    return value


def slider(key, step=None):
    f = FIELDS[key]
    return st.slider(f.label, f.lo, f.hi, ss[key], step=step or f.step, key=key, help=f.help, **KEEP)


# ───────────────────────── formatting ─────────────────────────
def money(x, short=False, exact=False):
    """Amount in the chosen currency style. short drops trailing zeros for chart axes, exact skips lakh and crore."""
    if not math.isfinite(x):
        return "n/a"
    style = ss.get("p_cur", CURRENCIES[0])
    sign, symbol, a = "-" if round(x) < 0 else "", style[0], abs(x)
    units = {"Lakh": [(1e7, "Cr"), (1e5, "L")], "Million": [(1e6, "M"), (1e3, "K")]}
    for size, unit in next((u for word, u in units.items() if word in style and not exact), []):
        if a >= size:
            text = f"{a / size:,.2f}"
            return f"{sign}{symbol}{text.rstrip('0').rstrip('.') if short else text} {unit}"
    digits = f"{a:.0f}"
    if symbol == "₹" and len(digits) > 3:  # Indian grouping: 12,34,567
        return f"{sign}₹{re.sub(r'(?<=[0-9])(?=([0-9]{2})+$)', ',', digits[:-3])},{digits[-3:]}"
    return f"{sign}{symbol}{a:,.0f}"


def plain(text):
    """Stop Streamlit markdown reading dollar signs as maths."""
    return text.replace("$", "\\$")


def span(months):
    y, m = divmod(int(round(months)), 12)
    parts = [f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in ((y, "year"), (m, "month")) if n]
    return " ".join(parts) or "0 months"


# ───────────────────────── retirement maths ─────────────────────────
class Plan(NamedTuple):
    age: int
    ret: int
    life: int
    sav: float
    sip: float
    su: float  # rates are fractions: 0.05 is 5%
    exp: float
    lump: float
    la: int
    pf: int
    pt: int
    pre: float
    post: float
    infl: float
    ls: float = 0  # received on the day of retirement
    income: tuple = ()  # (monthly amount when it starts, start age, yearly rise)

    @property
    def work(self):
        """Months until retirement."""
        return (self.ret - self.age) * 12


def contributions(p):
    y = np.arange(p.work) // 12
    paused = (p.age + y >= p.pf) & (p.age + y < p.pt)
    flow = np.where(paused, 0.0, p.sip * (1 + p.su) ** y)
    if 0 <= (p.la - p.age) * 12 < p.work:
        flow[(p.la - p.age) * 12] += p.lump
    flow[-1] += p.ls
    return flow


def yearly_returns(p):
    return np.where(np.arange(p.age, p.life) < p.ret, p.pre, p.post)


def net_spending(p, inflation):
    """Monthly spending left for savings to cover at each age, after other income. Negative means income is spare."""
    ages = np.arange(p.age, p.life)
    income = sum(np.where(ages >= start, pay * (1 + rise) ** (ages - start), 0) for pay, start, rise in p.income)
    return p.exp * (1 + np.reshape(inflation, (-1, 1))) ** (ages - p.age) - income


def simulate(p, returns, inflation):
    """Month-end balances for many paths at once.

    returns: (paths, years) yearly rates. inflation: (paths,).
    Result: balances (months + 1, paths), and the age each path first cannot pay its way (inf if never).
    """
    returns = np.atleast_2d(returns)
    grow = (1 + returns) ** (1 / 12)
    spend, flow = net_spending(p, inflation), contributions(p)
    out, broke = np.empty((returns.shape[1] * 12 + 1, len(returns))), np.full(len(returns), np.inf)
    out[0] = p.sav
    for m in range(len(out) - 1):
        y = m // 12
        step = flow[m] if m < p.work else -spend[:, y]
        balance = out[m] * grow[:, y] + step
        if m >= p.work:  # an empty pot is fine while other income covers the spending
            broke = np.where((balance <= 0) & (step < 0), np.minimum(broke, p.ret + (m - p.work + 1) / 12), broke)
        out[m + 1] = np.maximum(balance, 0)
    return out, broke


def shifted(p, d_return, d_inflation):
    """Simulate with returns and inflation moved by the given amounts. Returns balances and the age money lasts until."""
    d_return, d_inflation = np.asarray(d_return, float), np.asarray(d_inflation, float)
    h, broke = simulate(p, yearly_returns(p) + d_return[:, None], np.maximum(p.infl + d_inflation, 0))
    return h, np.minimum(broke, p.life)


def corpus_needed(p):
    """Smallest corpus at retirement that never runs dry before the planned age."""
    m = np.arange(p.work, (p.life - p.age) * 12)
    today = net_spending(p, p.infl)[0, m // 12] / (1 + p.post) ** ((m - p.work + 1) / 12)
    return max(float(today.cumsum().max()), 0.0)  # the worst point can come before the end, e.g. until a pension starts


def extra_sip(p, gap):
    """How much more SIP a month closes the gap at retirement (inf if the SIP is always paused)."""
    per_rupee = simulate(p._replace(sav=0, sip=1, lump=0, ls=0), yearly_returns(p), p.infl)[0][p.work, 0]
    return gap / per_rupee if per_rupee else math.inf


@st.cache_data(show_spinner="Simulating markets…", max_entries=30)
def monte_carlo(p, vol, n):
    """10th/50th/90th percentile balance at each age, and the share of paths that never run out."""
    years = p.life - p.age
    draws = yearly_returns(p) + vol * np.random.default_rng(42).standard_normal((n, years))
    h, broke = simulate(p, np.clip(draws, -0.9, None), p.infl)
    return np.percentile(h[::12], [10, 50, 90], axis=1), float(np.isinf(broke).mean())


def withdrawal_years(corpus, rates, post, infl, years=60):
    """Years a corpus survives for each first-year withdrawal rate, capped at `years`."""
    bal, result = np.full(len(rates), float(corpus)), np.full(len(rates), float(years))
    for m in range(years * 12):
        alive = bal > 0
        bal = bal * (1 + post) ** (1 / 12) - corpus * rates / 12 * (1 + infl) ** (m // 12)
        result[alive & (bal <= 0)] = (m + 1) / 12
        bal = np.where(alive, bal, 0)
    return result


# ───────────────────────── goal maths ─────────────────────────
def goal_math(cost, years, infl, ret, have, step_up, pause_from, pause_len):
    """Returns (future cost, covered by savings, gap, starting monthly SIP, lump sum today)."""
    future, grown = cost * (1 + infl) ** years, have * (1 + ret) ** years
    gap = max(future - grown, 0)
    m = np.arange(years * 12)
    paused = (m >= pause_from) & (m < pause_from + pause_len)
    per_rupee = (np.where(paused, 0, (1 + step_up) ** (m // 12)) * (1 + ret) ** ((years * 12 - 1 - m) / 12)).sum()
    sip = 0.0 if not gap else gap / per_rupee if per_rupee else math.inf
    return future, min(grown, future), gap, sip, gap / (1 + ret) ** years


# ───────────────────────── loan maths ─────────────────────────
def emi_for(balance, r, n):
    return balance / n if r == 0 else balance * r / (1 - (1 + r) ** -n)


def months_left(balance, r, emi):
    """Not rounded: a last part-month is a smaller last payment, and rounding up would stretch the loan."""
    return balance / emi if r == 0 else -math.log1p(-balance * r / emi) / math.log1p(r)


def extra_payments(n, start_month, monthly, step_up, yearly, yearly_month, lumps):
    """Planned prepayment for each loan month."""
    k = np.arange(n)
    plan = monthly * (1 + step_up) ** (k // 12) + np.where((start_month - 1 + k) % 12 + 1 == yearly_month, yearly, 0)
    for month, value in lumps:
        plan[month - 1] += value
    return plan


@st.cache_data(show_spinner=False, max_entries=50)  # several parts of a page need the same schedule
def amortise(principal, rates, n, extra, mode, on_change, year, month):
    """Month-by-month schedule until the loan closes. rates (yearly fractions) and extra cover MAX_MONTHS months."""
    balance, rows, end, r = float(principal), [], n, rates[0] / 12
    emi, dust = emi_for(balance, r, n), max(0.005, principal * 1e-9)
    for k, (rate, planned) in enumerate(zip(rates.tolist(), extra.tolist()), 1):
        if rate / 12 != r:
            if on_change == ON_RATE_CHANGE[0]:
                emi = max(emi, emi_for(balance, rate / 12, MAX_MONTHS - k + 1))
                left = months_left(balance, rate / 12, emi)
            else:
                left = months_left(balance, r, emi)
                emi = emi_for(balance, rate / 12, left)
            r, end = rate / 12, k - 1 + left
        interest = balance * r
        pay = min(emi, balance + interest)
        prepaid = min(planned, balance + interest - pay)
        closing = balance + interest - pay - prepaid
        closing = closing if closing >= dust else 0.0
        rows.append((k, balance, pay, interest, pay - interest, prepaid, closing))
        balance = closing
        if not balance:
            break
        if mode == "Reduce EMI" and prepaid > 0 and k < end:
            emi = emi_for(balance, r, end - k)
    df = pd.DataFrame(rows, columns=["Month #", "Opening", "EMI", "Interest", "Principal", "Prepayment", "Closing"])
    df.insert(1, "Date", pd.date_range(f"{year}-{month:02d}-01", periods=len(df), freq="MS"))
    return df


def break_even_rate(gain, rates):
    """Yearly return at which prepaying and investing tie. gain: monthly cash of prepaying minus investing.

    Prepaying earns the loan's own rate, so the answer lies between its lowest and highest effective rate.
    """
    low, high = ((1 + r / 12) ** 12 - 1 for r in (rates.min(), rates.max()))
    for _ in range(50 if high > low else 0):
        mid = (low + high) / 2
        if (gain * (1 + mid) ** (-np.arange(len(gain)) / 12)).sum() > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def grow_flows(flows, yearly):
    """Running value of monthly investments at a yearly return."""
    g, total, out = (1 + yearly) ** (1 / 12), 0.0, []
    for c in flows.tolist():
        total = total * g + c
        out.append(total)
    return np.array(out)


# ───────────────────────── results from current inputs ─────────────────────────
# x is any set of inputs: the live ones by default, or a saved plan when comparing.
def retirement_result(x=ss):
    v = lambda k: x["p_r_" + k]
    p = Plan(
        v("age"), v("ret"), v("life"), v("sav"), v("sip"), v("su") / 100, v("exp"), v("lump"),
        v("la"), v("pf"), v("pt"), v("pre") / 100, v("post") / 100, v("inf") / 100, v("ls"),
        tuple((v(f"oa{i}"), v(f"os{i}"), v(f"og{i}") / 100) for i in range(len(OTHER_INCOME)) if v(f"oa{i}")),
    )  # fmt: skip
    h, last = shifted(p, [0], [0])
    bands, chance = monte_carlo(p, v("vol") / 100, v("n"))
    corpus, need = float(h[p.work, 0]), corpus_needed(p)
    return SimpleNamespace(
        p=p, h=h[:, 0], corpus=corpus, need=need, short=need - corpus, enough=need - corpus < 1, last=float(last[0]),
        bands=bands, chance=chance, deflate=(1 + p.infl) ** (np.arange(len(h)) / 12),
    )  # fmt: skip


def loan_rates(x):
    """Yearly rate for each loan month. A change dated before the first EMI applies from the start."""
    v = lambda k: x["p_l_" + k]
    rates = np.full(MAX_MONTHS, v("r") / 100)
    changes = [((v(f"ry{i}") - v("sy")) * 12 + v(f"rm{i}") - v("sm"), i) for i in range(v("rn"))]
    for month, i in sorted(changes):
        rates[max(month, 0) :] = v(f"rr{i}") / 100
    return rates


def loan_this_month(x):
    """(EMI, monthly extra) due this month: the first month's if the loan is yet to start, nothing once it is closed."""
    if not x["p_b_loan"]:
        return 0.0, 0.0
    paid, today = loan_result(x).paid, date.today()
    k = max((today.year - x["p_l_sy"]) * 12 + today.month - x["p_l_sm"], 0)
    if k >= len(paid):
        return 0.0, 0.0
    return float(paid["EMI"].iloc[k]), x["p_l_mp"] * (1 + x["p_l_mps"] / 100) ** (k // 12)


def commitments(x=ss):
    """What each month's income pays for before any goal. Goals get the rest. Items: (name, amount, colour)."""
    emi, extra = loan_this_month(x)
    parts = [("Expenses", x["p_g_ex"], "#56657C")]
    if emi and not x["p_b_emi"]:
        parts.append(("Home loan EMI", emi, "#93A3BA"))
    paused = x["p_r_pf"] <= x["p_r_age"] < x["p_r_pt"]
    parts.append(("Retirement SIP", 0 if paused else x["p_r_sip"], BLUE))
    if emi:
        parts.append(("Extra loan payment", extra, TEAL))
    return parts


def goals_result(x=ss):
    rows = []
    for i in range(x["p_g_n"]):
        v = lambda k: x[f"p_g{i}_{k}"]
        rows.append(
            (goal_name(x, i), v("y"))
            + goal_math(v("t"), v("y"), v("i") / 100, v("r") / 100, v("e"), x["p_g_su"] / 100, x["p_g_pf"], x["p_g_pn"])
        )
    df = pd.DataFrame(
        rows,
        columns=["Goal", "Years", "Future cost", "Covered by savings", "Gap", "Monthly SIP (start)", "Lump sum today"],
    )
    sip = df["Monthly SIP (start)"]
    blocked = df.loc[np.isinf(sip), "Goal"].tolist()
    total, spare = float(sip[np.isfinite(sip)].sum()), x["p_g_inc"] - sum(a for _, a, _ in commitments(x))
    score = 0.0 if blocked or spare < 0 else 100.0 if total <= spare else spare / total * 100
    return SimpleNamespace(
        df=df, total=total, spare=spare, left=spare - total, score=score, blocked=blocked,
        note=f", not counting {', '.join(blocked)}" if blocked else "",
    )  # fmt: skip


def loan_result(x=ss):
    v = lambda k: x["p_l_" + k]
    rates = loan_rates(x)
    lumps = [(v(f"lm{i}"), v(f"la{i}")) for i in range(3) if v(f"lm{i}") and v(f"la{i}")]
    extra = extra_payments(MAX_MONTHS, v("sm"), v("mp"), v("mps") / 100, v("yp"), v("ymo"), lumps)

    def schedule(rates, extra):
        return amortise(v("p"), rates, v("y") * 12, extra, v("mode"), v("rmode"), v("sy"), v("sm"))

    base, paid = schedule(rates, np.zeros(MAX_MONTHS)), schedule(rates, extra)
    steady = schedule(np.full(MAX_MONTHS, rates[0]), extra) if (rates != rates[0]).any() else None
    # Either way the same cash leaves your pocket: EMI + planned extra. Once the loan shrinks, the rest is invested.
    longest = max(base, paid, key=len)
    n = len(longest)
    pad = lambda column: np.pad(column.to_numpy(), (0, n - len(column)))
    extra = extra[:n]
    freed = pad(base["EMI"]) + extra - pad(paid["EMI"] + paid["Prepayment"])
    yearly = paid.groupby(paid["Date"].dt.year)[["Interest", "Principal", "Prepayment"]].sum()
    return SimpleNamespace(
        base=base, paid=paid, steady=steady, rates=rates, yearly=yearly.rename_axis("Year").reset_index(),
        emi=float(base["EMI"].iloc[0]), extra=extra, freed=freed, dates=longest["Date"],
        interest=float(paid["Interest"].sum()), saved=float(base["Interest"].sum() - paid["Interest"].sum()),
        months_saved=max(len(base) - len(paid), 0), closes=paid["Date"].iloc[-1],
        prepay=grow_flows(freed, v("ir") / 100), invest=grow_flows(extra, v("ir") / 100),
        break_even=break_even_rate(freed - extra, rates[:n]),
    )  # fmt: skip


# ───────────────────────── page parts ─────────────────────────
def markup(part):
    """HTML from a t-string. Values are escaped, except t-strings, and lists of them, placed inside it."""
    match part:
        case Template():
            return "".join(x if isinstance(x, str) else markup(x.value) for x in part)
        case list():
            return "".join(map(markup, part))
        case _:
            return escape(str(part))


def verdict(good, headline, detail):
    """The answer in words, with the settings menu beside it."""
    left, right = st.columns([6, 1])
    icon = "good" if good else "bad"
    left.html(
        markup(
            t'<div class="verdict"><i class="{icon}" aria-hidden="true"></i><div><h1>{headline}</h1><p>{detail}</p></div></div>'
        )
    )
    with right.popover("Settings", icon=":material/tune:", width="stretch"):
        st.selectbox(FIELDS["p_cur"].label, CURRENCIES, CURRENCIES.index(ss.p_cur), key="p_cur", **KEEP)
        saved = json.dumps({k: ss[k] for k in FIELDS}, indent=2, ensure_ascii=False)
        st.download_button(
            "Save my inputs", saved, "planner_inputs.json", "application/json", icon=":material/download:",
            on_click="ignore", width="stretch",
        )  # fmt: skip
        st.file_uploader("Load saved inputs", type="json", key="upload", on_change=load_inputs)
    if notice := ss.pop("notice", None):
        st.toast(notice)


def track(label, parts):
    """The signature strip: one whole split into parts. parts: (name, detail, weight, css background)."""
    parts = [x for x in parts if x[2] > 0]
    bars = [t'<i style="flex:{weight};background:{color}"></i>' for _, _, weight, color in parts]
    keys = [t'<li><i style="background:{color}"></i><b>{name}</b> {detail}</li>' for name, detail, _, color in parts]
    st.html(markup(t'<div class="track" role="img" aria-label="{label}">{bars}</div><ul class="key">{keys}</ul>'))


def stats(*items):
    """Row of headline numbers. items: (label, value, optional note)."""
    cells = [t"<div><dt>{label}</dt><dd>{value}<small>{note}</small></dd></div>" for label, value, note in items]
    st.html(markup(t'<dl class="stats">{cells}</dl>'))


def view(key, options):
    """Switch between analyses. Only the chosen one is computed and drawn."""
    if ss.get(key) not in options:  # first visit, or a loaded plan took this analysis away
        ss[key] = options[0]
    return st.segmented_control(
        "Show", options, default=ss[key], key=key, required=True, label_visibility="collapsed", **KEEP
    )


def line(x, y, name, color, fill=False, **kw):
    return go.Scatter(
        x=x, y=y, name=name, mode="lines", line=dict(color=color, width=2), fill="tozeroy" if fill else None,
        fillcolor=f"rgba{(*bytes.fromhex(color[1:]), 0.12)}", customdata=[money(v) for v in y],
        hovertemplate="%{customdata}", **kw,
    )  # fmt: skip


def bar(x, y, name, color, **kw):
    return go.Bar(
        x=x, y=y, name=name, marker=dict(color=color, cornerradius=4), customdata=[money(v) for v in y],
        hovertemplate="%{customdata}", **kw,
    )  # fmt: skip


def draw(traces, title, x_title=None, amounts=True, marks=(), height=400, **layout):
    """Every chart goes through here. marks: (x, text) dashed reference lines."""
    fig = go.Figure(traces)
    fig.update_layout(
        template="none", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=14), title=dict(text=title, font=dict(color=TEXT, size=18), x=0, y=0.98),
        margin=dict(l=8, r=8, t=76 if len(fig.data) > 1 else 52, b=8), hovermode="x unified", bargap=0.35, showlegend=len(fig.data) > 1,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", traceorder="normal"),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(color=TEXT, family=FONT, size=14)),
    )  # fmt: skip
    fig.update_xaxes(title=x_title, showgrid=False, linecolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, automargin=True)
    for x, text in marks:
        fig.add_vline(
            x=x,
            line=dict(color=MUTED, width=1.5, dash="6px,4px"),
            annotation=dict(text=text, font_color=TEXT, yshift=2),
        )
    if amounts:  # Plotly's own axis labels use M/B, so write lakh and crore ourselves
        groups = {}
        for t in fig.data:
            stacked = t.type == "bar" or t.stackgroup
            groups.setdefault("stack" if stacked else id(t), []).append(np.asarray(t.y, float))
        top = max((float(np.nanmax(sum(g))) for g in groups.values()), default=0) or 1
        magnitude = 10 ** math.floor(math.log10(top / 4))
        step = next(s * magnitude for s in (1, 2, 2.5, 5, 10) if s * magnitude >= top / 4)
        ticks = np.arange(0, top + step, step)
        fig.update_yaxes(tickvals=ticks, ticktext=[money(t, short=True) for t in ticks], range=[0, top * 1.06])
    fig.update_layout(**layout)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, alt=title)


def table(df, height="auto"):
    """Numbers stay numbers, so sorting works, but read as lakh/crore."""
    amounts = [c for c in df.select_dtypes("number") if c not in ("Age", "Year", "Years", "Month #", "Tax year")]
    style = df.style.format(money, subset=amounts)
    if "Date" in df:
        style = style.format("{:%b %Y}", subset=["Date"])
    st.dataframe(style, hide_index=True, width="stretch", height=height)


# ───────────────────────── pages ─────────────────────────
def overview():
    with st.sidebar:
        st.subheader("Every month")
        field("p_g_inc")
        field("p_g_ex")
        if field("p_b_loan"):
            field("p_b_emi")
        st.subheader("Your plans")
        field("p_r_sip")
        if ss.p_b_loan:
            field("p_l_mp")

    ret, goal = retirement_result(), goals_result()
    loan = loan_result() if ss.p_b_loan else None
    left, planned, parts = goal.left, ss.p_g_inc - goal.left, commitments()
    fixed = sum(value for name, value, _ in parts if name in ("Expenses", "Home loan EMI"))
    if goal.blocked:
        blocked_verdict(goal)
    elif left >= 0:
        verdict(
            True,
            "Your plans fit your income.",
            f"Expenses and plans take {money(planned)} of the {money(ss.p_g_inc)} you earn, leaving {money(left)} a month.",
        )
    else:
        verdict(
            False,
            f"Your plans need {money(-left)} a month more than you earn.",
            f"Your expenses alone take {money(fixed)} and you earn {money(ss.p_g_inc)}, so nothing is left for these plans yet."
            if fixed >= ss.p_g_inc
            else f"Expenses and plans take {money(planned)} and you earn {money(ss.p_g_inc)}. Give a goal more years, or lower a SIP or extra payment, to close the gap.",
        )
    rest, strip = ss.p_g_inc, []
    for name, value, color in parts + [("Goals", goal.total, GOLD)]:  # income pays for each in turn, until it runs out
        paid = min(value, rest)
        rest -= paid
        strip.append((name, money(value) if paid == value else f"{money(paid)} of {money(value)}", paid, color))
    strip += [("Left over", money(left), left, "#3B4960"), ("Short", money(-left), -left, HATCH)]
    track("Monthly income split between expenses and each plan", strip)
    stats(
        ("You earn", money(ss.p_g_inc), "a month"),
        ("Expenses and plans", money(planned), "a month" + goal.note),
        ("Left over" if left >= 0 else "Short by", money(abs(left)), "a month" + goal.note),
        ("Chance retirement money lasts", f"{ret.chance:.0%}", f"to age {ret.p.life}"),
    )
    now = {name: value for name, value, _ in parts}
    rows = [("Retirement", now["Retirement SIP"], retirement_outcome(ret))]
    for name, years, cost, sip in goal.df[["Goal", "Years", "Future cost", "Monthly SIP (start)"]].itertuples(False):
        rows.append((name, sip, f"{money(cost)} in {span(years * 12)}"))
    running = "Extra loan payment" in now
    if loan:
        done = f"{'Loan-free in' if running else 'Loan closed in'} {loan.closes:%B %Y}"
        rows.append(("Extra loan payment", now.get("Extra loan payment", 0), done))
    st.subheader("What each plan gets you")
    table(pd.DataFrame(rows, columns=["Plan", "A month now", "Result"]))
    if running and ss.p_l_yp:
        st.caption(
            plain(
                f"Your once-a-year loan payment of {money(ss.p_l_yp)} isn't counted here. Pay it from a bonus, or set aside {money(ss.p_l_yp / 12)} a month for it."
            )
        )


def retirement_outcome(r):
    if r.enough:
        return f"Lasts past age {r.p.life}"
    return f"Runs out at age {int(r.last)}" if r.last < r.p.life else f"Falls just short of age {r.p.life}"


def save_plan_a():
    ss.plan_a = {k: ss[k] for k in FIELDS}


def swap_plans():
    current = {k: ss[k] for k in FIELDS}
    ss.update(ss.plan_a)
    ss.plan_a = current


def changed_inputs(a, b):
    """Rows of (input, value in plan A, value in plan B) for every input that differs."""
    rows = []
    for key, f in FIELDS.items():
        if a[key] == b[key] or key in ("p_cur", "p_real"):
            continue
        goal = re.match(r"p_g(\d)_", key)
        part = {"p_r": "Retirement", "p_l": "Home loan"}.get(key[:3], "Budget")
        part = goal_name(b, int(goal[1])) if goal else part
        values = (a[key], b[key])
        if f.money:
            values = map(money, values)
        elif isinstance(f.default, bool):
            values = ("Yes" if v else "No" for v in values)
        rows.append((f"{part}: {f.label}", *map(str, values)))
    return rows


def compare():
    with st.sidebar:
        st.subheader("Plan B, your current inputs" if "plan_a" in ss else "Your current inputs")
        field("p_r_ret")
        for k in ("p_r_sip", "p_r_exp", "p_g_inc", "p_g_ex"):
            field(k)
        if ss.p_b_loan:
            field("p_l_mp")
        st.caption("These are the common ones. Every other input is on its own page.")

    if "plan_a" not in ss:
        verdict(
            True,
            "Save this plan, then try another.",
            "Keep your current inputs as plan A. Then change anything, such as your retirement age, and see both side by side.",
        )
        st.button("Save as plan A", type="primary", icon=":material/bookmark:", on_click=save_plan_a)
        return

    plans = [ss.plan_a, {k: ss[k] for k in FIELDS}]
    changes = changed_inputs(*plans)
    ret, goal = [retirement_result(x) for x in plans], [goals_result(x) for x in plans]
    loan = [loan_result(x) if x["p_b_loan"] else None for x in plans]
    outcome = [retirement_outcome(x) for x in ret]
    if changes:
        before, after = (round(x.chance * 100) for x in ret)
        headline = (
            f"Plan B {'raises' if after > before else 'cuts'} the chance your money lasts from {before}% to {after}%."
        )
        if before == after:
            headline = f"Your retirement money is just as likely to last, at {after}%."
        say = []
        if outcome[0] != outcome[1]:
            say.append(f"At steady returns, plan B {outcome[1].lower()} and plan A {outcome[0].lower()}.")
        more = goal[1].left - goal[0].left
        for name, g in zip(("Plan A", "Plan B"), goal):
            if g.blocked:
                say.append(f"{name} can't fund {', '.join(g.blocked)}, because its SIPs are paused until then.")
        if goal[0].blocked != goal[1].blocked:
            more = 0  # the totals leave out different goals, so they can't be compared
        if abs(more) >= 1:
            say.append(f"Plan B leaves you {money(abs(more))} a month {'more' if more > 0 else 'less'} today.")
        if all(loan) and loan[0].closes != loan[1].closes:
            say.append(f"The loan closes in {loan[1].closes:%B %Y} instead of {loan[0].closes:%B %Y}.")
        verdict(
            after >= before and more > -1 and not goal[1].blocked,
            headline,
            " ".join(say) or "Your monthly budget and loan stay the same.",
        )
    else:
        verdict(True, "Both plans are the same so far.", "Plan A is saved. Change any input, here or on another page.")
    a, b, _ = st.columns([1, 1, 1])
    a.button("Replace plan A with plan B", icon=":material/bookmark:", on_click=save_plan_a, width="stretch")
    b.button("Swap the plans", icon=":material/swap_horiz:", on_click=swap_plans, width="stretch")

    rows = [
        ("Retire at age", *(str(x.p.ret) for x in ret)),
        ("Retirement money", *outcome),
        ("Saved at retirement", *(money(x.corpus) for x in ret)),
        ("Needed at retirement", *(money(x.need) for x in ret)),
        ("Chance it lasts", *(f"{x.chance:.0%}" for x in ret)),
        ("Goal SIPs a month", *(money(x.total) + x.note for x in goal)),
        ("Left over a month", *(money(x.left) + x.note for x in goal)),
        ("Loan closes", *(f"{x.closes:%B %Y}" if x else "No loan" for x in loan)),
        ("Loan interest", *(money(x.interest) if x else "No loan" for x in loan)),
    ]
    st.subheader("Results")
    st.dataframe(pd.DataFrame(rows, columns=["Result", "Plan A", "Plan B"]), hide_index=True, width="stretch")
    if changes:
        st.subheader("What you changed")
        st.dataframe(pd.DataFrame(changes, columns=["Input", "Plan A", "Plan B"]), hide_index=True, width="stretch")
    styles = (("Plan A", BLUE), ("Plan B", GOLD))
    charts = ["Retirement balance", "Loan balance"] if any(loan) else ["Retirement balance"]
    if view("v_c", charts) == "Retirement balance":
        field("p_real")
        traces = [
            line(x.p.age + np.arange(len(x.h)) / 12, x.h / (x.deflate if ss.p_real else 1), *style)
            for x, style in zip(ret, styles)
        ]
        draw(traces, "Retirement balance", "Age", xaxis_hoverformat=".1f")
    else:
        traces = [line(x.paid["Date"], x.paid["Closing"], *style) for x, style in zip(loan, styles) if x]
        draw(traces, "What you still owe", xaxis_hoverformat="%b %Y")


def retirement():
    with st.sidebar:
        st.subheader("You")
        field("p_r_age")
        field("p_r_ret")
        field("p_r_life")
        field("p_r_exp")
        st.subheader("Saving")
        for k in ("sav", "sip", "su"):
            field("p_r_" + k)
        st.subheader("Assumptions")
        for k in ("pre", "post", "inf"):
            field("p_r_" + k)
        with st.expander("One-time investment"):
            field("p_r_lump")
            field("p_r_la")
        with st.expander("Other retirement income"):
            field("p_r_ls")
            for i in range(len(OTHER_INCOME)):
                if field(f"p_r_oa{i}"):
                    field(f"p_r_os{i}")
                    field(f"p_r_og{i}")
        with st.expander("Break from SIP"):
            field("p_r_pf")
            field("p_r_pt")

    r = retirement_result()
    p, short = r.p, r.short
    scale = r.deflate if ss.p_real else np.ones_like(r.deflate)
    at_ret = scale[p.work]
    if r.enough:
        verdict(
            True,
            f"Your money lasts past age {p.life}.",
            f"You retire at {p.ret} with {money(r.corpus / at_ret)}, {money(max(-short, 0) / at_ret)} more than the plan needs.",
        )
    else:
        more = extra_sip(p, short)
        fix = (
            f"Adding {money(math.ceil(more), exact=True)} to your monthly SIP would close the gap."
            if math.isfinite(more)
            else "Your SIP is paused until you retire, so start it again to close the gap."
        )
        verdict(
            False,
            f"Your money runs out at age {int(r.last)}, {span((p.life - r.last) * 12)} too soon."
            if r.last < p.life
            else f"Your money falls just short of age {p.life}.",
            f"You retire at {p.ret} with {money(r.corpus / at_ret)} but need {money(r.need / at_ret)}. {fix}",
        )
    track(
        f"Saving from {p.age} to {p.ret}, money lasts until {int(r.last)}, plan ends at {p.life}",
        [
            ("Saving", f"age {p.age} to {p.ret}", p.ret - p.age, BLUE),
            ("Retired and covered", f"age {p.ret} to {int(r.last)}", r.last - p.ret, GOLD),
            ("Not covered", f"age {int(r.last)} to {p.life}", p.life - r.last, HATCH),
        ],
    )
    stats(
        ("Saved at retirement", money(r.corpus / at_ret), "in today's money" if ss.p_real else f"at age {p.ret}"),
        (
            "Needed at retirement",
            money(r.need / at_ret),
            "after other income" if p.income else f"to last until {p.life}",
        ),
        ("Surplus" if r.enough else "Shortfall", money(abs(short) / at_ret), "at retirement"),
        ("Chance it lasts", f"{r.chance:.0%}", f"across {ss.p_r_n:,} simulated markets"),
    )
    field("p_real")

    ages = p.age + np.arange(len(r.h)) / 12
    yearly = ages[::12]
    show = view(
        "v_r",
        [
            "Balance",
            "Where it comes from",
            "Market ups and downs",
            "Return and inflation",
            "Best and worst case",
            "Withdrawal rate",
            "Year by year",
        ],
    )
    if show == "Balance":
        marks = [(p.ret, f"Retire at {p.ret}")]
        if r.last < p.life:
            marks.append((r.last, f"Runs out at {int(r.last)}"))
        draw(
            [line(ages, r.h / scale, "Balance", GOLD, fill=True)],
            "Your balance over time",
            "Age",
            marks=marks,
            xaxis_hoverformat=".1f",
        )
    elif show == "Where it comes from":
        put_in = (p.sav + np.concatenate([[0], contributions(p).cumsum()])) / scale[: p.work + 1]
        growth = np.maximum(r.h[: p.work + 1] / scale[: p.work + 1] - put_in, 0)
        traces = [
            line(ages[: p.work + 1], y, n, c, stackgroup="1")
            for y, n, c in ((put_in, "You put in", BLUE), (growth, "Growth", GOLD))
        ]
        for t in traces:
            t.update(fill="tonexty", fillcolor=t.line.color, line=dict(width=2, color=INK))
        draw(traces, "What you put in and what it earned", "Age", xaxis_hoverformat=".1f")
    elif show == "Market ups and downs":
        c = st.columns(2)
        with c[0]:
            field("p_r_vol")
        with c[1]:
            slider("p_r_n", step=200)
        low, mid, high = r.bands / scale[::12]
        band = dict(width=0)
        traces = [
            line(yearly, high, "Good market (top 10%)", BLUE, showlegend=False),
            line(yearly, low, "Poor market (bottom 10%)", BLUE, showlegend=False),
            line(yearly, mid, "Typical market", GOLD),
        ]
        traces[0].update(line=band)
        traces[1].update(line=band, fill="tonexty", fillcolor="rgba(74,143,231,.22)")
        draw(
            traces,
            f"The money lasts in {r.chance * 100:.0f} of 100 markets",
            "Age",
            marks=[(p.ret, f"Retire at {p.ret}")],
            showlegend=False,
        )
        st.caption("The line is a typical market. The shaded band covers the middle 80% of outcomes.")
    elif show == "Return and inflation":
        choices = ["Money lasts until age", "Saved at retirement"]
        at = choices.index(ss.get("v_heat", choices[0]))
        what = st.radio("Show", choices, at, horizontal=True, key="v_heat", **KEEP)
        moves = np.array([-2, -1, 0, 1, 2])
        dr, di = (g.ravel() / 100 for g in np.meshgrid(moves, moves, indexing="ij"))
        h, last = shifted(p, dr, di)
        is_age = what.startswith("Money")
        today = (1 + np.maximum(p.infl + di, 0)) ** (p.ret - p.age) if ss.p_real else 1
        z = (last if is_age else h[p.work] / today).reshape(5, 5)
        text = [[str(int(v)) if is_age else money(v) for v in row] for row in z]
        # Labels are padded with the move so equal rates (clamped at 0% inflation) keep separate cells.
        heat = go.Heatmap(
            z=z, text=text, texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=15), xgap=2, ygap=2, showscale=False,
            colorscale=[[0, "#1B2B45"], [1, "#3A76BF"]], x=list(range(5)), y=list(range(5)),
            hovertemplate="%{text}<extra></extra>",
        )  # fmt: skip
        draw(
            [heat], what, "Inflation", amounts=False, hovermode="closest",
            xaxis_tickvals=list(range(5)), xaxis_ticktext=[f"{max(p.infl * 100 + m, 0):.1f}%" for m in moves],
            yaxis_tickvals=list(range(5)), yaxis_ticktext=[f"{p.pre * 100 + m:.1f}% / {p.post * 100 + m:.1f}%" for m in moves],
            yaxis_title="Return before / after retirement", yaxis_showgrid=False,
        )  # fmt: skip
        st.caption("Your plan is the middle cell. Lighter is better.")
    elif show == "Best and worst case":
        sp = slider("p_r_sp") / 100
        h, last = shifted(p, [-sp, 0, sp], [sp / 2, 0, -sp / 2])
        names = ["Worst case", "Your plan", "Best case"]
        draw(
            [line(ages, h[:, i], n, c) for i, (n, c) in enumerate(zip(names, (BLUE, GOLD, TEAL)))],
            "Three versions of your plan",
            "Age",
            xaxis_hoverformat=".1f",
        )
        infl = np.maximum(p.infl + np.array([sp / 2, 0, -sp / 2]), 0)
        table(
            pd.DataFrame(
                {
                    "Case": names,
                    "Return before / after": [
                        f"{(p.pre + d) * 100:.1f}% / {(p.post + d) * 100:.1f}%" for d in (-sp, 0, sp)
                    ],
                    "Inflation": [f"{i:.1%}" for i in infl],
                    "Saved at retirement": h[p.work],
                    "Lasts until age": [f"{a:.1f}" for a in last],
                }
            )
        )
        if ss.p_real:
            st.caption("This comparison uses future amounts, because each case has its own inflation.")
    elif show == "Withdrawal rate":
        first = net_spending(p, p.infl)[0, p.ret - p.age] * 12
        if r.corpus > 0:
            mine = first / r.corpus
            side = "above" if mine > 0.04 else "within"
            st.markdown(
                f"You would withdraw **{mine:.1%}** of your savings in the first year, {side} the common 4% guideline."
                if first > 0
                else "Your other income covers all your spending in the first year, so you withdraw nothing."
            )
            rates = np.arange(2, 8.1, 0.5) / 100
            years = withdrawal_years(r.corpus, rates, p.post, p.infl)
            b = bar([f"{x:.1%}" for x in rates], years, "Years", GOLD)
            b.update(
                text=[f"{y:.0f}" if y < 60 else "60+" for y in years],
                textposition="outside",
                hovertemplate="%{y:.1f} years<extra></extra>",
            )
            draw(
                [b],
                "Years your savings last at each withdrawal rate",
                "Withdrawn in the first year, then raised with inflation",
                amounts=False,
                hovermode="closest",
                yaxis_range=[0, 68],
                xaxis_type="category",
            )
        else:
            st.info("You have no savings at retirement yet. Add savings or a SIP in the sidebar to see this.")
    else:
        table(retirement_table(r), height=420)


def retirement_table(r):
    return pd.DataFrame(
        {
            "Age": r.p.age + np.arange(len(r.h[::12])),
            "Balance": r.h[::12].round(),
            "Balance (today's money)": (r.h / r.deflate)[::12].round(),
        }
    )


def blocked_verdict(goal):
    verdict(
        False,
        f"{goal.blocked[0]} can't be funded by a SIP.",
        "Your SIPs are paused until that goal is due. Shorten the break or move the goal later.",
    )


def goals():
    with st.sidebar:
        st.subheader("Your budget")
        for k in ("inc", "ex", "su"):
            field("p_g_" + k)
        st.subheader("Your goals")
        field("p_g_n")
        # Writing the choice back each time makes the picker show a new name at once. Numbers keep names unique.
        ss.v_goal = min(ss.get("v_goal") or 0, ss.p_g_n - 1)
        names = [f"{i + 1}. {goal_name(ss, i)}" for i in range(ss.p_g_n)]
        i = st.selectbox(
            "Goal to edit", range(ss.p_g_n), ss.v_goal, format_func=names.__getitem__, key="v_goal", **KEEP
        )
        for k in ("nm", "t", "y", "e", "i", "r"):
            field(f"p_g{i}_{k}")
        with st.expander("Break from SIPs"):
            field("p_g_pf")
            field("p_g_pn")

    r = goals_result()
    if r.blocked:
        blocked_verdict(r)
    elif r.total <= r.spare:
        verdict(
            True,
            "Your goals fit your budget.",
            f"They need {money(r.total)} a month. You have {money(r.spare)} after expenses and your other plans.",
        )
    elif r.spare <= 0:
        verdict(
            False,
            "There's nothing left to invest yet.",
            f"Your expenses and other plans take {money(ss.p_g_inc - r.spare)} of the {money(ss.p_g_inc)} you earn. "
            + (f"These goals need {money(r.total)} a month more." if r.total else "Your goals are already paid for."),
        )
    else:
        verdict(
            False,
            f"You're {money(r.total - r.spare)} a month short.",
            f"These goals need {money(r.total)} a month and you have {money(r.spare)} after expenses and your other plans. Give a goal more years, or lower its cost, to bring this down.",
        )
    if not r.blocked:
        spare, taken = max(r.spare, 0), ss.p_g_inc - r.spare
        track(
            "Monthly income split between expenses, goals and what is left",
            [
                ("Expenses and other plans", money(taken), taken, "#56657C"),
                ("Goals you can fund", money(min(r.total, spare)), min(r.total, spare), BLUE),
                ("Left over", money(spare - r.total), spare - r.total, TEAL),
                ("Short", money(r.total - spare), r.total - spare, HATCH),
            ],
        )
    stats(
        ("SIP needed", money(r.total), "a month to start" + r.note),
        ("Left for goals", money(r.spare), "after expenses, retirement and loan"),
        (
            "Covered by budget",
            f"{r.score:.0f}%",
            "fits" if r.score >= 100 else "a stretch" if r.score >= 70 else "not feasible yet",
        ),
        ("Lump sum instead", money(r.df["Lump sum today"].sum()), "if invested today"),
    )
    names = r.df["Goal"].tolist()
    x, ticks = (
        list(range(len(names))),
        dict(xaxis_tickvals=list(range(len(names))), xaxis_ticktext=[escape(n) for n in names]),
    )
    left, right = st.columns(2)
    with left:
        sip = r.df["Monthly SIP (start)"].replace(np.inf, np.nan).fillna(0)
        b = bar(x, sip, "Monthly SIP", GOLD, width=0.45)
        b.update(
            text=[money(v) for v in r.df["Monthly SIP (start)"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{customdata}<extra></extra>",
        )
        draw([b], "Monthly SIP for each goal", hovermode="closest", height=360, **ticks)
    with right:
        draw(
            [bar(x, r.df["Covered by savings"], "Covered by savings", BLUE, width=0.45), bar(x, r.df["Gap"], "Still to fund", GOLD, width=0.45)],
            "What each goal will cost", barmode="stack", height=360, **ticks,
        )  # fmt: skip
    table(r.df)


def rate_effect(r):
    """What the rate changes do to this loan, in words."""
    interest = r.interest - float(r.steady["Interest"].sum())
    months, peak = len(r.paid) - len(r.steady), float(r.paid["EMI"].max())
    if abs(interest) < 1:
        return "Your rate changes don't affect this loan, because it closes first."
    text = f"Your rate changes **{'add' if interest > 0 else 'save'} {money(abs(interest))}** in interest"
    if months:
        text += f" {'and' if (interest > 0) == (months > 0) else 'but'} close the loan **{span(abs(months))} {'later' if months > 0 else 'sooner'}**"
    return text + (f". Your EMI peaks at **{money(peak)}**." if peak > r.emi + 1 else ".")


def home_loan():
    with st.sidebar:
        st.subheader("Your loan")
        for k in ("p", "r", "y", "sy", "sm"):
            field("p_l_" + k)
        st.subheader("Extra payments")
        for k in ("mp", "mps", "yp", "ymo"):
            field("p_l_" + k)
        with st.expander("One-time payments"):
            for i in range(3):
                field(f"p_l_lm{i}")
                field(f"p_l_la{i}")
        field("p_l_mode")
        st.subheader("Rate changes")
        for i in range(field("p_l_rn")):
            for k in ("rr", "ry", "rm"):
                field(f"p_l_{k}{i}")
        if ss.p_l_rn:
            field("p_l_rmode")

    r = loan_result()
    if not r.extra.any():
        verdict(
            True,
            f"Your EMI is {money(r.emi)}.",
            f"You'll pay {money(r.interest)} in interest by {r.closes:%B %Y}. Add an extra payment in the sidebar to see what it saves.",
        )
    elif r.months_saved:
        verdict(
            True,
            f"You'll be loan-free {span(r.months_saved)} early.",
            f"Your extra payments save {money(r.saved)} in interest and close the loan in {r.closes:%B %Y}.",
        )
    else:
        verdict(
            True,
            f"Your extra payments save {money(r.saved)}.",
            f"The loan still closes in {r.closes:%B %Y}, but your EMI ends at {money(r.paid['EMI'].iloc[-2:].max())} instead of {money(r.base['EMI'].iloc[-2:].max())}.",
        )
    months = len(r.paid)
    track(
        f"{span(months)} of payments, then {span(r.months_saved)} without the loan",
        [
            ("Paying", f"{span(months)}, until {r.closes:%b %Y}", months, BLUE),
            ("Loan-free", f"{span(r.months_saved)} early", r.months_saved, TEAL),
        ],
    )
    stats(
        ("EMI", money(r.emi), "to start"),
        ("Interest without extras", money(r.interest + r.saved), f"over {span(len(r.base))}"),
        ("Interest with extras", money(r.interest), f"over {span(months)}"),
        (
            "Interest saved",
            money(r.saved),
            f"{r.saved / (r.interest + r.saved):.0%} less" if r.interest + r.saved else "",
        ),
    )

    if r.steady is not None:
        st.markdown(plain(rate_effect(r)))

    show = view(
        "v_l",
        ["Balance", "Interest paid", "EMI over time", "Year by year", "Prepay or invest", "Tax benefit", "Schedule"],
    )
    base, paid = r.base, r.paid
    if show == "Balance":
        draw(
            [
                line(base["Date"], base["Closing"], "Without extras", BLUE),
                line(paid["Date"], paid["Closing"], "With extras", GOLD),
            ],
            "What you still owe",
            xaxis_hoverformat="%b %Y",
        )
    elif show == "Interest paid":
        draw(
            [line(d["Date"], d["Interest"].cumsum(), n, c) for d, n, c in ((base, "Without extras", BLUE), (paid, "With extras", GOLD))],
            "Total interest paid so far", xaxis_hoverformat="%b %Y",
        )  # fmt: skip
    elif show == "EMI over time":
        emis = paid.iloc[:-1] if len(paid) > 1 else paid  # the last payment is only what is left
        moves = [k for k in range(1, len(emis)) if r.rates[k] != r.rates[k - 1]]
        draw(
            [line(emis["Date"], emis["EMI"], "EMI", GOLD, line_shape="hv")],
            "Your EMI month by month",
            # add_vline can only label date axes when the date is in milliseconds
            marks=[(emis["Date"].iloc[k].timestamp() * 1000, f"{r.rates[k] * 100:g}%") for k in moves],
            xaxis_hoverformat="%b %Y",
            xaxis_type="date",
        )
    elif show == "Year by year":
        y = r.yearly
        draw(
            [bar(y["Year"], y["Principal"], "Principal in EMI", BLUE), bar(y["Year"], y["Prepayment"], "Extra payments", TEAL), bar(y["Year"], y["Interest"], "Interest", GOLD)],
            "Where each year's payments go", barmode="stack", xaxis_tickformat="d",
        )  # fmt: skip
    elif show == "Prepay or invest":
        slider("p_l_ir")
        a, b = r.prepay[-1], r.invest[-1]
        if not r.extra.any():
            st.info("Add an extra payment in the sidebar to compare prepaying with investing.")
        else:
            winner = "Prepaying" if a > b else "Investing"
            st.markdown(
                plain(
                    f"**{winner} leaves you {money(abs(a - b))} better off** by {r.dates.iloc[-1]:%B %Y}. Prepaying wins only if your investments earn less than **{r.break_even:.2%}** a year after tax."
                )
            )
            draw(
                [
                    line(r.dates, r.prepay, "Prepay, then invest the freed EMI", GOLD),
                    line(r.dates, r.invest, "Invest the extra instead", BLUE),
                ],
                "Money you build up, for the same monthly outgo",
                xaxis_hoverformat="%b %Y",
            )
            table(
                pd.DataFrame(
                    {
                        "Choice": ["Prepay, then invest the freed EMI", "Invest the extra instead"],
                        "Value at the end": [a, b],
                    }
                )
            )
    elif show == "Tax benefit":
        if field("p_l_tax"):
            cols = st.columns(3)
            for c, k in zip(cols, ("slab", "li", "lp")):
                with c:
                    field("p_l_" + k)
            t = tax_table(r)
            draw(
                [bar(t["Tax year"], t["Tax saved"], "Tax saved", GOLD)],
                f"You save {money(t['Tax saved'].sum())} in tax over the loan",
                "Tax year, April to March",
            )
            table(t)
            st.caption(
                "An illustration. These deductions depend on your tax regime, so check the current rules with a tax professional."
            )
    else:
        monthly = view("v_sched", ["Yearly", "Monthly"]) == "Monthly"
        table(paid if monthly else r.yearly, height=420 if monthly or len(r.yearly) > 10 else "auto")


def tax_table(r):
    d = r.paid
    start = d["Date"].dt.year - (d["Date"].dt.month < 4)
    t = d.groupby(start)[["Interest", "Principal", "Prepayment"]].sum()
    deductible = t["Interest"].clip(upper=ss.p_l_li) + (t["Principal"] + t["Prepayment"]).clip(upper=ss.p_l_lp)
    return pd.DataFrame(
        {
            "Tax year": [f"{y}-{(y + 1) % 100:02d}" for y in t.index],
            "Deductible": deductible.values,
            "Tax saved": deductible.values * ss.p_l_slab / 100,
        }
    )


def export():
    ret, goal, loan = retirement_result(), goals_result(), loan_result()
    schedule = loan.paid.assign(Year=loan.paid["Date"].dt.year, Month=loan.paid["Date"].dt.month).drop(columns="Date")
    sheets = {
        "Retirement": retirement_table(ret),
        "Goals": goal.df.round(0),
    }
    if ss.p_b_loan:
        sheets.update({"Loan schedule": schedule.round(2), "Loan yearly": loan.yearly.round(2)})
    loan_text = f"""
## Home loan
- EMI: {money(loan.emi)}
- Interest saved: {money(loan.saved)}
- Closes: {loan.closes:%B %Y}, {span(loan.months_saved)} early
- If you prepay: {money(loan.prepay[-1])}. If you invest at {ss.p_l_ir:.1f}%: {money(loan.invest[-1])}
"""
    report = f"""# Financial planning summary

## Monthly budget
- You earn: {money(ss.p_g_inc)}
- Expenses and plans: {money(ss.p_g_inc - goal.left)}{goal.note}
- {"Left over" if goal.left >= 0 else "Short by"}: {money(abs(goal.left))}{goal.note}

## Retirement
- Saved at retirement (age {ret.p.ret}): {money(ret.corpus)}
- Needed at retirement: {money(ret.need)}
- Money lasts until age: {ret.last:.1f}
- Chance it lasts to {ret.p.life}: {ret.chance:.1%}

## Goals
- Monthly SIP needed: {money(goal.total)}{goal.note}
- Left for goals after expenses and other plans: {money(goal.spare)} a month
- Covered by your budget: {goal.score:.0f}%
{loan_text if ss.p_b_loan else ""}
*Amounts are in future money. Educational estimates, not financial advice.*
"""
    verdict(
        True,
        "Take your plan with you.",
        "Download the full workbook, one table, or a short summary. Everything uses your current inputs.",
    )
    book = BytesIO()
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.replace(np.inf, np.nan).to_excel(writer, sheet_name=name, index=False)
    left, mid, right = st.columns(3)
    with left:
        st.subheader("Excel workbook")
        st.caption(f"All {len(sheets)} tables, one per sheet.")
        st.download_button(
            "Download Excel", book.getvalue(), "planner.xlsx", type="primary", icon=":material/table_view:", on_click="ignore",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch",
        )  # fmt: skip
    with mid:
        st.subheader("Summary")
        st.caption("The text below, as a Markdown file.")
        st.download_button(
            "Download summary",
            report,
            "planner_summary.md",
            "text/markdown",
            icon=":material/description:",
            on_click="ignore",
            width="stretch",
        )
    with right:
        st.subheader("One table")
        pick = st.selectbox("Table", list(sheets), label_visibility="collapsed")
        # The BOM makes Excel read ₹ and other non-English text correctly.
        st.download_button(
            "Download CSV",
            sheets[pick].to_csv(index=False).encode("utf-8-sig"),
            f"{pick.replace(' ', '_')}.csv",
            "text/csv",
            icon=":material/csv:",
            on_click="ignore",
            width="stretch",
        )
    with st.container(border=True):
        st.markdown(plain(report))


# ───────────────────────── app ─────────────────────────
def main():
    st.set_page_config(page_title="Financial Planning Studio", page_icon=":material/savings:", layout="wide")
    st.html(CSS)
    page = st.navigation(
        [
            st.Page(
                overview,
                title="Overview",
                icon=":material/account_balance_wallet:",
                help="Your whole month in one place: income, expenses, SIPs, loan and what is left.",
                default=True,
            ),
            st.Page(
                retirement,
                title="Retirement",
                icon=":material/beach_access:",
                help="How long your money lasts, and what would close any gap.",
            ),
            st.Page(
                goals,
                title="Goals",
                icon=":material/flag:",
                help="What each goal will cost and the monthly SIP it needs.",
            ),
            st.Page(
                home_loan,
                title="Home loan",
                icon=":material/home:",
                help="What extra payments save you in interest and time.",
            ),
            st.Page(
                compare,
                title="Compare",
                icon=":material/compare_arrows:",
                help="Save one plan, change some inputs, and see both side by side.",
            ),
            st.Page(
                export, title="Export", icon=":material/download:", help="Download every table and a written summary."
            ),
        ],
        position="top",
    )
    if config.get_option("theme.backgroundColor") != INK:  # started with "streamlit run", so our options are missing
        for key, value in OPTIONS.items():
            config.set_option(key, value)
        st.rerun()
    prepare_state()
    page.run()
    st.caption("Educational estimates, not financial advice.")


def self_check():
    """Checks each calculation against a fact that must hold, not against its own output."""
    p = Plan(30, 60, 85, 1e6, 30000, 0.05, 60000, 2e5, 40, 45, 47, 0.12, 0.08, 0.06)
    # Arriving with exactly the corpus needed must end at zero, and a shade less must run out early.
    need = corpus_needed(p)
    for factor, ok in ((1.0001, True), (0.95, False)):
        q = p._replace(age=59, la=59, sip=0, lump=0, sav=need * factor / 1.12, exp=p.exp * 1.06**29)
        assert (shifted(q, [0], [0])[1][0] == q.life) == ok
    # Other income: a pension that matches spending needs no savings; one that starts late needs only the bridge.
    flat = p._replace(age=59, la=59, sip=0, lump=0, sav=0, infl=0.0, post=0.0, income=((60000, 60, 0.0),))
    assert corpus_needed(flat) == 0 and shifted(flat, [0], [0])[1][0] == flat.life
    late = flat._replace(income=((90000, 65, 0.0),))
    assert math.isclose(corpus_needed(late), 5 * 12 * 60000) and shifted(late, [0], [0])[1][0] < 61
    assert shifted(late._replace(ls=5 * 12 * 60000 + 1), [0], [0])[1][0] == late.life
    # Adding the suggested SIP must close the gap.
    corpus = shifted(p, [0], [0])[0][p.work, 0]
    fixed = p._replace(sip=p.sip + extra_sip(p, need - corpus))
    assert math.isclose(shifted(fixed, [0], [0])[0][p.work, 0], need, rel_tol=1e-9)
    # A goal's SIP must grow to its gap.
    _, _, gap, sip, _ = goal_math(1e6, 10, 0.06, 0.1, 0, 0.0, 12, 6)
    flow = np.full(120, sip)
    flow[12:18] = 0
    assert math.isclose(grow_flows(flow, 0.1)[-1], gap, rel_tol=1e-9)
    assert goal_math(1e6, 1, 0, 0.1, 0, 0, 0, 60)[3] == math.inf
    # Loans must repay exactly the principal, and prepaying must earn exactly the loan's own rate.
    extra = extra_payments(MAX_MONTHS, 11, 5000, 0.05, 1e5, 3, [(6, 2e5)])
    none, steady = np.zeros(MAX_MONTHS), np.full(MAX_MONTHS, 0.085)
    moving = steady.copy()
    moving[24:], moving[60:] = 0.095, 0.08
    for rates in (steady, moving):
        for mode in REDUCE:
            for on_change in ON_RATE_CHANGE:
                base, d = (amortise(5e6, rates, 240, e, mode, on_change, 2026, 11) for e in (none, extra))
                for x in (base, d):
                    assert math.isclose(x["Principal"].sum() + x["Prepayment"].sum(), 5e6, abs_tol=0.01)
                gain = np.zeros(MAX_MONTHS)
                gain[: len(base)] += base["EMI"]
                gain[: len(d)] -= d["EMI"] + d["Prepayment"]
                tie = break_even_rate(gain, rates)
                a, b = (grow_flows(f, tie)[-1] for f in (gain + extra, extra))
                assert math.isclose(a, b, rel_tol=1e-6)
    assert math.isclose(break_even_rate(gain, steady), (1 + 0.085 / 12) ** 12 - 1)
    # A rate rise moves either the tenure or the EMI, never both.
    up = np.where(np.arange(MAX_MONTHS) < 24, 0.085, 0.095)
    longer, dearer = (amortise(5e6, up, 240, none, REDUCE[0], c, 2026, 1) for c in ON_RATE_CHANGE)
    assert len(longer) > 240 and math.isclose(longer["EMI"].max(), longer["EMI"][0])
    assert len(dearer) == 240 and dearer["EMI"][24] > dearer["EMI"][23]
    # If the old EMI can't even cover the interest, it must rise so the loan still ends.
    spike = np.where(np.arange(MAX_MONTHS) < 12, 0.06, 0.25)
    assert len(amortise(5e6, spike, 360, none, REDUCE[0], ON_RATE_CHANGE[0], 2026, 1)) == MAX_MONTHS
    assert len(amortise(1.2e5, none, 12, none, REDUCE[0], ON_RATE_CHANGE[0], 2026, 1)) == 12
    # Extra payments can never cost interest or lengthen the loan, even when the rate jumps about.
    jumpy = steady.copy()
    jumpy[3:], jumpy[8:] = 0.115, 0.089
    for mode in REDUCE:
        a, b = (amortise(5e6, jumpy, 12, e, mode, ON_RATE_CHANGE[0], 2026, 12) for e in (none, none + 5000))
        assert len(b) <= len(a) and b["Interest"].sum() < a["Interest"].sum()
    # The budget uses this month's loan payments, and none once the loan is closed.
    x = {key: f.default for key, f in FIELDS.items()}
    x.update(p_l_sy=date.today().year - 2, p_l_mps=10.0)
    assert math.isclose(loan_this_month(x)[1], 5000 * 1.1**2)
    assert loan_this_month({**x, "p_l_sy": 2000, "p_l_y": 1}) == (0, 0)
    assert clean("p_g0_nm", "=Car\x01") == "Car"
    assert markup(t"<b>{'<i>&'}</b>{[t'<u>{1}</u>']}") == "<b>&lt;i&gt;&amp;</b><u>1</u>"
    assert clean("p_r_age", 999) == 80 and clean("p_r_pre", "7") == 7.0
    print("All checks passed.")


if __name__ == "__main__":
    if "--check" in sys.argv:
        self_check()
    else:
        main()
