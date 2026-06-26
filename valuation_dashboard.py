"""
=====================================================================
 INTRINSIC VALUE TERMINAL — Elite-Fundamentalbewertung
=====================================================================
Start:   streamlit run valuation_dashboard.py
Daten:   yfinance (Yahoo Finance, gratis, leicht verzoegert)
=====================================================================
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="Intrinsic Value Terminal", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")


# ===========================================================================
# 1. DATA LAYER
# ===========================================================================
def _row(df, *labels):
    if df is None or df.empty:
        return None
    for lbl in labels:
        if lbl in df.index:
            s = df.loc[lbl].dropna()
            if not s.empty:
                return float(s.iloc[0])
    return None


def _series(df, *labels):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for lbl in labels:
        if lbl in df.index:
            s = df.loc[lbl].dropna().sort_index()
            if not s.empty:
                return s.astype(float)
    return pd.Series(dtype=float)


def _info_get(info, key, default=None):
    v = info.get(key, default)
    if v in (None, 0, "Infinity") or (isinstance(v, float) and math.isnan(v)):
        return default
    return v


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_data(ticker: str) -> dict:
    t = yf.Ticker(ticker)
    info = t.info or {}
    if not info or (_info_get(info, "regularMarketPrice") is None and
                    _info_get(info, "currentPrice") is None):
        raise ValueError(f"Keine Daten fuer '{ticker}' gefunden.")

    fin = t.financials
    bs = t.balance_sheet
    cf = t.cashflow

    price = _info_get(info, "currentPrice") or _info_get(info, "regularMarketPrice")
    shares = _info_get(info, "sharesOutstanding")
    mcap = _info_get(info, "marketCap") or (price * shares if price and shares else None)

    revenue = _info_get(info, "totalRevenue") or _row(fin, "Total Revenue", "Operating Revenue")
    net_income = _info_get(info, "netIncomeToCommon") or _row(fin, "Net Income",
                                                              "Net Income Common Stockholders")
    ebitda = _info_get(info, "ebitda") or _row(fin, "EBITDA", "Normalized EBITDA")
    ebit = _row(fin, "EBIT", "Operating Income")
    pretax = _row(fin, "Pretax Income", "Income Before Tax")
    tax = _row(fin, "Tax Provision", "Income Tax Expense")
    interest = _row(fin, "Interest Expense", "Interest Expense Non Operating")

    total_debt = _info_get(info, "totalDebt") or _row(bs, "Total Debt")
    cash = _info_get(info, "totalCash") or _row(bs, "Cash And Cash Equivalents",
                                                "Cash Cash Equivalents And Short Term Investments")
    equity = _row(bs, "Stockholders Equity", "Common Stock Equity",
                  "Total Equity Gross Minority Interest")
    invested_capital = _row(bs, "Invested Capital")
    if invested_capital is None and equity is not None:
        invested_capital = equity + (total_debt or 0) - (cash or 0)

    fcf = _info_get(info, "freeCashflow")
    ocf = _info_get(info, "operatingCashflow") or _row(
        cf, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities")
    capex = _row(cf, "Capital Expenditure", "Purchase Of PPE")
    if fcf is None and ocf is not None:
        fcf = ocf + (capex or 0)

    ev = _info_get(info, "enterpriseValue")
    if ev is None and mcap is not None:
        ev = mcap + (total_debt or 0) - (cash or 0)

    net_debt = (total_debt or 0) - (cash or 0)
    growth = (_info_get(info, "earningsGrowth")
              or _info_get(info, "revenueGrowth")
              or _info_get(info, "earningsQuarterlyGrowth"))

    return {
        "ticker": ticker.upper(),
        "name": _info_get(info, "longName") or _info_get(info, "shortName") or ticker.upper(),
        "sector": _info_get(info, "sector", "n/a"),
        "industry": _info_get(info, "industry", "n/a"),
        "currency": _info_get(info, "currency", ""),
        "price": price, "shares": shares, "mcap": mcap, "ev": ev,
        "revenue": revenue, "net_income": net_income, "ebitda": ebitda,
        "ebit": ebit, "pretax": pretax, "tax": tax,
        "interest_expense": abs(interest) if interest else None,
        "total_debt": total_debt, "cash": cash, "net_debt": net_debt,
        "equity": equity, "invested_capital": invested_capital,
        "fcf": fcf, "ocf": ocf, "capex": capex, "growth": growth,
        "beta": _info_get(info, "beta", 1.0),
        "trailing_pe": _info_get(info, "trailingPE"),
        "forward_pe": _info_get(info, "forwardPE"),
        "price_to_book": _info_get(info, "priceToBook"),
        "ev_ebitda": _info_get(info, "enterpriseToEbitda"),
        "ev_sales": _info_get(info, "enterpriseToRevenue"),
        "eps": _info_get(info, "trailingEps"),
        "div_yield": _info_get(info, "dividendYield"),
        "roe": _info_get(info, "returnOnEquity"),
        "w52_high": _info_get(info, "fiftyTwoWeekHigh"),
        "w52_low": _info_get(info, "fiftyTwoWeekLow"),
        "_fin": fin, "_bs": bs, "_cf": cf,
    }


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_price_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    t = yf.Ticker(ticker)
    hist = t.history(period=period)
    if hist.empty:
        return pd.DataFrame()
    if hist.index.tzinfo is not None:
        hist.index = hist.index.tz_localize(None)
    return hist[["Close"]]


@st.cache_data(show_spinner=False, ttl=300)
def search_ticker(query: str) -> list:
    """Sucht Ticker via yfinance Search — gibt Liste von Dicts zurück."""
    try:
        results = yf.Search(query, max_results=8).quotes
        out = []
        for r in results:
            sym = r.get("symbol", "")
            name = r.get("longname") or r.get("shortname") or sym
            exch = r.get("exchange", "")
            qt = r.get("quoteType", "")
            if sym and qt in ("EQUITY", "ETF"):
                out.append({"symbol": sym, "name": name, "exchange": exch})
        return out
    except Exception:
        return []


def ticker_input(label: str, default: str = "", key: str = "ticker") -> str:
    """Ticker-Eingabe mit Namenssuche. Gibt aufgelösten Ticker-Symbol zurück."""
    query = st.text_input(
        label, value=default, key=key,
        placeholder="z.B. 'AAPL', 'Apple Inc.' oder 'SAP.DE'")
    if not query.strip():
        return ""

    results = search_ticker(query.strip())

    if not results:
        # Kein Suchergebnis — Eingabe direkt als Ticker verwenden
        return query.strip().upper()

    # Exakter Ticker-Treffer → kein Dropdown nötig
    exact = next(
        (r for r in results if r["symbol"].upper() == query.strip().upper()), None)
    if exact:
        st.caption(f"✓ {exact['name']}  ·  {exact['symbol']}  ({exact['exchange']})")
        return exact["symbol"]

    # Namenssuche → Auswahlmenü zeigen
    labels = [f"{r['name']}  —  {r['symbol']}  ({r['exchange']})" for r in results]
    idx = st.selectbox("Meinst du...?", range(len(labels)),
                       format_func=lambda i: labels[i], key=f"{key}_pick")
    return results[idx]["symbol"]


# ===========================================================================
# 2. MULTIPLES
# ===========================================================================
def compute_multiples(d: dict) -> dict:
    price, mcap, ev = d["price"], d["mcap"], d["ev"]
    ni, rev, ebitda = d["net_income"], d["revenue"], d["ebitda"]
    fcf, growth = d["fcf"], d["growth"]

    pe = None
    if ni and ni > 0:
        pe = d["trailing_pe"] or (mcap / ni if mcap else None)

    ev_ebitda = d["ev_ebitda"] or (ev / ebitda if ev and ebitda and ebitda > 0 else None)
    ev_sales = d["ev_sales"] or (ev / rev if ev and rev else None)
    pb = d["price_to_book"] or (
        mcap / d["equity"] if mcap and d["equity"] and d["equity"] > 0 else None)
    p_fcf = mcap / fcf if mcap and fcf and fcf > 0 else None

    peg = None
    if pe and growth and growth > 0:
        peg = pe / (growth * 100)

    return {
        "P/E": pe, "EV/EBITDA": ev_ebitda, "EV/Sales": ev_sales,
        "PEG": peg, "P/B": pb, "P/FCF": p_fcf,
        "is_profitable": bool(ni and ni > 0),
        "fcf_positive": bool(fcf and fcf > 0),
    }


# ===========================================================================
# 3. WACC
# ===========================================================================
def compute_wacc(d: dict, rf: float, erp: float, kd_override=None) -> dict:
    beta = d["beta"] or 1.0
    ke = rf + beta * erp

    if kd_override is not None:
        kd = kd_override
    elif d["interest_expense"] and d["total_debt"]:
        kd = d["interest_expense"] / d["total_debt"]
    else:
        kd = rf + 0.015

    tax_rate = 0.21
    if d["tax"] and d["pretax"] and d["pretax"] > 0:
        tax_rate = min(max(d["tax"] / d["pretax"], 0.0), 0.35)

    E = d["mcap"] or 0
    D = d["total_debt"] or 0
    V = E + D if (E + D) > 0 else 1
    wacc = (E / V) * ke + (D / V) * kd * (1 - tax_rate)
    wacc = max(wacc, rf + 0.01)
    return {"wacc": wacc, "ke": ke, "kd": kd, "tax_rate": tax_rate,
            "weight_equity": E / V, "weight_debt": D / V}


# ===========================================================================
# 4. DCF + REVERSE DCF
# ===========================================================================
def base_fcf(d: dict):
    cf = d["_cf"]
    s = _series(cf, "Free Cash Flow")
    if s.empty:
        ocf_s = _series(cf, "Operating Cash Flow",
                        "Cash Flow From Continuing Operating Activities")
        capex_s = _series(cf, "Capital Expenditure")
        if not ocf_s.empty:
            s = ocf_s.add(capex_s, fill_value=0)
    if not s.empty:
        return float(s.tail(3).mean())
    return d["fcf"]


def run_dcf(d: dict, wacc: float, g_high: float, years: int,
            g_term: float, fade: bool = True):
    f0 = base_fcf(d)
    if f0 is None or f0 <= 0 or wacc <= g_term:
        return None

    fcfs, pv_sum, f = [], 0.0, f0
    for yr in range(1, years + 1):
        if fade and years > 1:
            g = g_high + (g_term - g_high) * (yr - 1) / (years - 1)
        else:
            g = g_high
        f = f * (1 + g)
        pv = f / ((1 + wacc) ** yr)
        fcfs.append((yr, g, f, pv))
        pv_sum += pv

    tv = f * (1 + g_term) / (wacc - g_term)
    pv_tv = tv / ((1 + wacc) ** years)
    ev = pv_sum + pv_tv
    equity_value = ev - (d["net_debt"] or 0)
    fair_per_share = equity_value / d["shares"] if d["shares"] else None

    return {
        "fair_value": fair_per_share,
        "ev": ev, "pv_explicit": pv_sum, "pv_terminal": pv_tv,
        "tv_share_of_ev": pv_tv / ev if ev else None,
        "base_fcf": f0, "fcfs": fcfs,
        "upside": (fair_per_share / d["price"] - 1) if fair_per_share and d["price"] else None,
    }


def reverse_dcf(d: dict, wacc: float, years: int, g_term: float):
    if not d["price"] or not d["shares"]:
        return None
    target_equity = d["price"] * d["shares"]
    target_ev = target_equity + (d["net_debt"] or 0)

    def ev_for_growth(g):
        res = run_dcf(d, wacc, g, years, g_term, fade=False)
        return res["ev"] if res else -1

    lo, hi = -0.30, 0.80
    f_lo = ev_for_growth(lo) - target_ev
    f_hi = ev_for_growth(hi) - target_ev
    if f_lo * f_hi > 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        f_mid = ev_for_growth(mid) - target_ev
        if abs(f_mid) < target_ev * 1e-4:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


# ===========================================================================
# 5. ZYKLUS-ADJUSTER
# ===========================================================================
CYCLICAL_SECTORS = {"Basic Materials", "Energy"}
CYCLICAL_HINTS = ("Semiconductor", "Steel", "Oil", "Gas", "Mining", "Auto",
                  "Copper", "Aluminum", "Chemicals", "Memory", "Shipping")


def is_cyclical(d: dict) -> bool:
    if d["sector"] in CYCLICAL_SECTORS:
        return True
    ind = (d["industry"] or "").lower()
    return any(h.lower() in ind for h in CYCLICAL_HINTS)


def normalized_pe(d: dict):
    fin = d["_fin"]
    ni_s = _series(fin, "Net Income", "Net Income Common Stockholders")
    rev_s = _series(fin, "Total Revenue", "Operating Revenue")
    if ni_s.empty or rev_s.empty:
        return None
    common = ni_s.index.intersection(rev_s.index)
    if len(common) < 2:
        return None
    margins = (ni_s[common] / rev_s[common]).replace([np.inf, -np.inf], np.nan).dropna()
    if margins.empty:
        return None
    avg_margin = float(margins.mean())
    norm_ni = avg_margin * d["revenue"] if d["revenue"] else None
    if not norm_ni or norm_ni <= 0 or not d["mcap"]:
        return None
    norm_pe_val = d["mcap"] / norm_ni
    return {"avg_margin": avg_margin, "norm_earnings": norm_ni,
            "norm_pe": norm_pe_val, "years": len(margins)}


# ===========================================================================
# 6. RISIKO / QUALITAET
# ===========================================================================
def risk_metrics(d: dict, wacc: float) -> dict:
    ndr = (d["net_debt"] / d["ebitda"]) if d["ebitda"] and d["ebitda"] > 0 else None
    icr = (d["ebit"] / d["interest_expense"]) if d["ebit"] and d["interest_expense"] else None

    roic = None
    if d["ebit"] and d["invested_capital"] and d["invested_capital"] > 0:
        tax_rate = 0.21
        if d["tax"] and d["pretax"] and d["pretax"] > 0:
            tax_rate = min(max(d["tax"] / d["pretax"], 0.0), 0.35)
        nopat = d["ebit"] * (1 - tax_rate)
        roic = nopat / d["invested_capital"]
    spread = (roic - wacc) if roic is not None else None

    flags = []
    if ndr is not None and ndr > 4:
        flags.append(f"Hohe Verschuldung: Net Debt/EBITDA {ndr:.1f}x")
    if icr is not None and icr < 3:
        flags.append(f"Schwache Zinsdeckung: {icr:.1f}x")
    if spread is not None and spread < 0:
        flags.append(f"Wertvernichtung: ROIC {roic*100:.1f}% < WACC {wacc*100:.1f}%")
    return {"net_debt_ebitda": ndr, "interest_coverage": icr,
            "roic": roic, "spread": spread, "flags": flags}


# ===========================================================================
# 7. SENSITIVITAETSMATRIX
# ===========================================================================
def sensitivity_matrix(d: dict, wacc: float, g_high: float,
                        years: int, g_term: float):
    waccs = [wacc - 0.01, wacc, wacc + 0.01]
    gterms = [g_term - 0.005, g_term, g_term + 0.005]
    rows = {}
    for w in waccs:
        row = {}
        for gt in gterms:
            if w <= gt:
                row[f"g={gt*100:.1f}%"] = np.nan
                continue
            res = run_dcf(d, w, g_high, years, gt)
            row[f"g={gt*100:.1f}%"] = res["fair_value"] if res else np.nan
        rows[f"WACC={w*100:.1f}%"] = row
    return pd.DataFrame(rows).T


# ===========================================================================
# 8. HISTORISCHES BENCHMARKING
# ===========================================================================
@st.cache_data(show_spinner=False, ttl=3600)
def historical_multiples(ticker: str) -> dict:
    t = yf.Ticker(ticker)
    fin, bs = t.financials, t.balance_sheet
    ni_s = _series(fin, "Net Income", "Net Income Common Stockholders")
    rev_s = _series(fin, "Total Revenue", "Operating Revenue")
    eq_s = _series(bs, "Stockholders Equity", "Common Stock Equity")
    sh = None
    try:
        sh = t.info.get("sharesOutstanding")
    except Exception:
        pass
    if ni_s.empty:
        return {}

    hist_px = t.history(period="6y", interval="1mo")["Close"]
    if hist_px.empty:
        return {}
    hist_px.index = hist_px.index.tz_localize(None)

    def price_near(dt):
        sub = hist_px[hist_px.index <= pd.Timestamp(dt)]
        return float(sub.iloc[-1]) if not sub.empty else None

    pe_hist, ps_hist, pb_hist = [], [], []
    for dt in ni_s.index:
        px = price_near(dt)
        if px is None or not sh:
            continue
        mc = px * sh
        if dt in ni_s.index and ni_s[dt] and ni_s[dt] > 0:
            pe_hist.append(mc / ni_s[dt])
        if dt in rev_s.index and rev_s[dt] and rev_s[dt] > 0:
            ps_hist.append(mc / rev_s[dt])
        if dt in eq_s.index and eq_s[dt] and eq_s[dt] > 0:
            pb_hist.append(mc / eq_s[dt])

    def stats(arr):
        if len(arr) < 2:
            return None
        a = np.array(arr)
        return {"min": float(a.min()), "max": float(a.max()),
                "mean": float(a.mean()), "median": float(np.median(a)),
                "q1": float(np.percentile(a, 25)), "q3": float(np.percentile(a, 75)),
                "n": len(a)}

    return {"P/E": stats(pe_hist), "P/S": stats(ps_hist), "P/B": stats(pb_hist)}


def percentile_of(value, stat):
    if not stat or value is None:
        return None
    lo, hi = stat["min"], stat["max"]
    if hi <= lo:
        return 0.5
    return float(np.clip((value - lo) / (hi - lo), 0, 1))


# ===========================================================================
# 9. VERDICT-ENGINE
# ===========================================================================
def verdict_engine(d, mult, dcf, rev_g, risk, hist, norm) -> dict:
    score = 0.0
    reasons = []
    weight_used = 0.0

    if dcf and dcf.get("upside") is not None:
        up = dcf["upside"]
        w = 3.0
        if up > 0.20:
            score += w
            reasons.append(f"DCF: Fair Value {up*100:+.0f}% ueber Kurs (unterbewertet)")
        elif up < -0.20:
            score -= w
            reasons.append(f"DCF: Fair Value {up*100:+.0f}% unter Kurs (ueberbewertet)")
        else:
            reasons.append(f"DCF: Fair Value nahe Kurs ({up*100:+.0f}%) — fair")
        weight_used += w

    if rev_g is not None:
        w = 1.5
        implied = rev_g * 100
        hg = (d["growth"] or 0) * 100
        if implied > 25:
            score -= w
            reasons.append(
                f"Reverse-DCF: Markt preist {implied:.0f}% Wachstum ein — sehr ambitioniert")
        elif implied < max(hg, 4):
            score += w
            reasons.append(f"Reverse-DCF: nur {implied:.0f}% Wachstum eingepreist — konservativ")
        else:
            reasons.append(f"Reverse-DCF: {implied:.0f}% impliziertes Wachstum — vertretbar")
        weight_used += w

    pe_pctile = None
    if hist.get("P/E") and mult["P/E"]:
        pe_pctile = percentile_of(mult["P/E"], hist["P/E"])
    if pe_pctile is not None:
        w = 2.0
        if pe_pctile <= 0.25:
            score += w
            reasons.append(
                f"P/E im untersten Quartil der 5J-Range (Perzentil {pe_pctile*100:.0f}%)")
        elif pe_pctile >= 0.75:
            score -= w
            reasons.append(
                f"P/E im obersten Quartil der 5J-Range (Perzentil {pe_pctile*100:.0f}%)")
        else:
            reasons.append(f"P/E mittig in eigener Historie (Perzentil {pe_pctile*100:.0f}%)")
        weight_used += w

    if mult["PEG"] is not None:
        w = 1.0
        if mult["PEG"] < 1:
            score += w
            reasons.append(f"PEG {mult['PEG']:.2f} < 1 — Wachstum nicht voll bezahlt")
        elif mult["PEG"] > 2:
            score -= w
            reasons.append(f"PEG {mult['PEG']:.2f} > 2 — teuer relativ zum Wachstum")
        weight_used += w

    if norm and mult["P/E"]:
        if norm["norm_pe"] > mult["P/E"] * 1.5:
            reasons.append(
                f"Zyklus-Flag: optisches P/E {mult['P/E']:.0f} vs normalisiert "
                f"{norm['norm_pe']:.0f} — Peak-Earnings-Falle moeglich")

    if risk["flags"]:
        risk_penalty = min(len(risk["flags"]) * 1.0, 3.0)
        if score > 0:
            score -= risk_penalty
            reasons.append(
                f"Risiko-Abschlag: {len(risk['flags'])} rote Flagge(n) daempfen das Verdict")
    if risk["spread"] is not None and risk["spread"] > 0.05:
        score += 0.5
        reasons.append(
            f"Qualitaet: ROIC-WACC-Spread +{risk['spread']*100:.1f}pp — schafft echten Wert")

    norm_score = score / weight_used if weight_used > 0 else 0
    if norm_score >= 0.35:
        verdict, color = "UNDERVALUED", "🟢"
    elif norm_score <= -0.35:
        verdict, color = "OVERVALUED", "🔴"
    else:
        verdict, color = "FAIRLY VALUED", "🟡"

    return {"verdict": verdict, "color": color, "score": score,
            "norm_score": norm_score, "reasons": reasons, "pe_percentile": pe_pctile}


# ===========================================================================
# 10. PEER INTELLIGENCE
# ===========================================================================
PEER_MAP = {
    # ── Semiconductors ──
    "NVDA":    ["AMD", "AVGO", "INTC", "QCOM", "TSM"],
    "AMD":     ["NVDA", "INTC", "AVGO", "QCOM", "MRVL"],
    "INTC":    ["AMD", "NVDA", "AVGO", "QCOM", "TSM"],
    "AVGO":    ["NVDA", "AMD", "QCOM", "MRVL", "INTC"],
    "QCOM":    ["AVGO", "AMD", "MRVL", "NVDA", "INTC"],
    "TSM":     ["INTC", "AMAT", "LRCX", "KLAC", "ASML.AS"],
    "MRVL":    ["AVGO", "QCOM", "AMD", "NVDA"],
    "AMAT":    ["LRCX", "KLAC", "ASML.AS", "ONTO"],
    "LRCX":    ["AMAT", "KLAC", "ASML.AS", "ONTO"],
    "KLAC":    ["AMAT", "LRCX", "ASML.AS", "ONTO"],
    "ONTO":    ["AMAT", "LRCX", "KLAC", "ASML.AS"],
    "ASML":    ["AMAT", "LRCX", "KLAC", "ONTO"],
    "ASML.AS": ["AMAT", "LRCX", "KLAC", "ONTO"],
    "MU":      ["WDC", "STX", "NVDA", "MCHP"],
    "WDC":     ["MU", "STX", "NTAP"],
    "STX":     ["WDC", "MU", "NTAP"],
    "MCHP":    ["TXN", "ADI", "NXPI", "STM"],
    "TXN":     ["ADI", "MCHP", "NXPI", "STM"],
    "ADI":     ["TXN", "MCHP", "NXPI", "INTC"],
    "NXPI":    ["MCHP", "TXN", "ADI", "STM"],
    "STM":     ["NXPI", "TXN", "ADI", "MCHP"],
    # ── Big Tech ──
    "AAPL":   ["MSFT", "GOOGL", "META", "AMZN", "SSNLF"],
    "MSFT":   ["AAPL", "GOOGL", "AMZN", "META"],
    "GOOGL":  ["MSFT", "META", "AMZN", "AAPL"],
    "GOOG":   ["MSFT", "META", "AMZN", "AAPL"],
    "META":   ["GOOGL", "SNAP", "PINS", "MSFT"],
    "AMZN":   ["MSFT", "GOOGL", "WMT", "SHOP"],
    # ── Cloud / ERP / SaaS ──
    "SAP":    ["ORCL", "CRM", "NOW", "WDAY"],
    "SAP.DE": ["ORCL", "CRM", "NOW", "WDAY"],
    "CRM":    ["NOW", "WDAY", "SAP", "ORCL"],
    "NOW":    ["CRM", "WDAY", "MSFT", "ORCL"],
    "WDAY":   ["CRM", "NOW", "SAP", "ORCL"],
    "ORCL":   ["SAP", "CRM", "MSFT", "IBM"],
    "IBM":    ["ORCL", "SAP", "MSFT", "HPE"],
    "HPE":    ["IBM", "DELL", "NTAP", "ORCL"],
    "DELL":   ["HPE", "IBM", "NTAP", "STX"],
    "PLTR":   ["SNOW", "MDB", "DDOG", "NET"],
    "SNOW":   ["MDB", "DDOG", "NET", "PLTR"],
    "MDB":    ["SNOW", "DDOG", "ESTC", "PLTR"],
    "DDOG":   ["SNOW", "MDB", "NET", "ESTC"],
    "ESTC":   ["MDB", "DDOG", "SPLK", "SNOW"],
    "NET":    ["ZS", "CRWD", "DDOG", "FTNT"],
    "ZS":     ["CRWD", "NET", "FTNT", "S"],
    "CRWD":   ["ZS", "S", "NET", "FTNT"],
    "FTNT":   ["CRWD", "ZS", "NET", "PANW"],
    "PANW":   ["CRWD", "FTNT", "ZS", "NET"],
    "S":      ["CRWD", "ZS", "NET", "PANW"],
    "GTLB":   ["MSFT", "ORCL", "CRM", "ATLSY"],
    # ── AI / Data ──
    "AI":     ["PLTR", "SNOW", "DDOG", "MDB"],
    "BBAI":   ["PLTR", "AI", "SAIC", "LDOS"],
    # ── EV / Auto ──
    "TSLA":   ["RIVN", "LCID", "NIO", "GM", "F"],
    "RIVN":   ["TSLA", "LCID", "F", "GM"],
    "LCID":   ["TSLA", "RIVN", "NIO", "GM"],
    "NIO":    ["TSLA", "XPEV", "LI", "BYD"],
    "XPEV":   ["NIO", "LI", "TSLA", "BYD"],
    "LI":     ["NIO", "XPEV", "TSLA", "BYD"],
    "GM":     ["F", "TSLA", "STLA", "TM"],
    "F":      ["GM", "TSLA", "STLA", "TM"],
    "TM":     ["HMC", "GM", "F", "STLA"],
    "HMC":    ["TM", "GM", "F", "STLA"],
    "STLA":   ["GM", "F", "TM", "HMC"],
    "BMW.DE": ["MBG.DE", "VOW3.DE", "STLA", "TM"],
    "MBG.DE": ["BMW.DE", "VOW3.DE", "STLA", "TM"],
    "VOW3.DE":["BMW.DE", "MBG.DE", "STLA", "GM"],
    # ── Streaming / Entertainment ──
    "NFLX":   ["DIS", "PARA", "WBD", "AMZN"],
    "DIS":    ["NFLX", "CMCSA", "PARA", "WBD"],
    "CMCSA":  ["DIS", "PARA", "WBD", "CHTR"],
    "PARA":   ["NFLX", "DIS", "WBD", "CMCSA"],
    "WBD":    ["DIS", "NFLX", "PARA", "CMCSA"],
    # ── E-Commerce / Retail ──
    "SHOP":   ["AMZN", "WIX", "BIGC", "WMT"],
    "WMT":    ["COST", "TGT", "AMZN", "KR"],
    "COST":   ["WMT", "TGT", "BJ", "AMZN"],
    "TGT":    ["WMT", "COST", "AMZN", "KR"],
    "AMZN":   ["MSFT", "GOOGL", "WMT", "SHOP"],
    "BKNG":   ["ABNB", "EXPE", "TRIP", "MMYT"],
    "ABNB":   ["BKNG", "EXPE", "TRIP"],
    "EXPE":   ["BKNG", "ABNB", "TRIP"],
    "UBER":   ["LYFT", "DASH", "GRAB", "DIDI"],
    "LYFT":   ["UBER", "DASH", "GRAB"],
    "DASH":   ["UBER", "LYFT", "GRUB"],
    # ── Financials / Banks ──
    "JPM":    ["BAC", "WFC", "GS", "MS", "C"],
    "BAC":    ["JPM", "WFC", "C", "GS"],
    "GS":     ["MS", "JPM", "BAC", "C"],
    "MS":     ["GS", "JPM", "BAC", "C"],
    "WFC":    ["JPM", "BAC", "C", "USB"],
    "C":      ["JPM", "BAC", "GS", "MS"],
    "USB":    ["WFC", "JPM", "BAC", "PNC"],
    "PNC":    ["USB", "WFC", "JPM", "BAC"],
    "BRK-B":  ["JPM", "BAC", "GS", "AXP"],
    "AXP":    ["V", "MA", "PYPL", "COF"],
    "COF":    ["AXP", "DFS", "SYF", "JPM"],
    "DBK.DE": ["CBK.DE", "BNP.PA", "SAN.MC", "ING"],
    "CBK.DE": ["DBK.DE", "BNP.PA", "ING"],
    "BNP.PA": ["DBK.DE", "SAN.MC", "ING", "ACA.PA"],
    "ING":    ["BNP.PA", "DBK.DE", "SAN.MC", "ABN.AS"],
    "UBS":    ["GS", "MS", "C", "BNP.PA"],
    "CS":     ["UBS", "GS", "MS", "BNP.PA"],
    # ── Payments ──
    "V":      ["MA", "PYPL", "AXP", "SQ"],
    "MA":     ["V", "PYPL", "AXP", "SQ"],
    "PYPL":   ["V", "MA", "SQ", "AFRM"],
    "SQ":     ["PYPL", "V", "MA", "AFRM"],
    "AFRM":   ["SQ", "PYPL", "BNPL", "UPST"],
    "COIN":   ["HOOD", "MSTR", "MARA", "RIOT"],
    # ── Insurance ──
    "ALV.DE": ["MUV2.DE", "AXA.PA", "CB", "AIG"],
    "MUV2.DE":["ALV.DE", "AXA.PA", "CB", "PRU"],
    "AXA.PA": ["ALV.DE", "MUV2.DE", "CB", "AIG"],
    "CB":     ["ALL", "AIG", "PRU", "MET"],
    "AIG":    ["CB", "ALL", "PRU", "MET"],
    "PRU":    ["MET", "AIG", "CB", "LNC"],
    "MET":    ["PRU", "AIG", "CB", "ALL"],
    "ALL":    ["CB", "AIG", "PRU", "PGR"],
    "PGR":    ["ALL", "CB", "AIG", "TRV"],
    # ── Energy ──
    "XOM":    ["CVX", "COP", "BP", "SHEL", "TTE"],
    "CVX":    ["XOM", "COP", "BP", "SHEL"],
    "COP":    ["XOM", "CVX", "PXD", "DVN"],
    "BP":     ["SHEL", "XOM", "CVX", "TTE"],
    "SHEL":   ["BP", "XOM", "CVX", "TTE"],
    "TTE":    ["BP", "SHEL", "XOM", "CVX"],
    "ENB":    ["TRP", "KMI", "WMB", "OKE"],
    "SLB":    ["HAL", "BKR", "NOV"],
    "HAL":    ["SLB", "BKR", "NOV"],
    "RWE.DE": ["EOAN.DE", "ENGI.PA", "IBE.MC"],
    "EOAN.DE":["RWE.DE", "ENGI.PA", "IBE.MC"],
    # ── Pharma / Biotech ──
    "JNJ":    ["PFE", "MRK", "ABBV", "LLY", "AZN"],
    "PFE":    ["JNJ", "MRK", "ABBV", "LLY"],
    "LLY":    ["NVO", "PFE", "JNJ", "MRK"],
    "NVO":    ["LLY", "AZN", "PFE", "MRK"],
    "ABBV":   ["JNJ", "PFE", "MRK", "BMY"],
    "MRK":    ["PFE", "JNJ", "LLY", "ABBV"],
    "BMY":    ["ABBV", "MRK", "PFE", "JNJ"],
    "AZN":    ["NVO", "GSK", "SNY", "RHHBY"],
    "GSK":    ["AZN", "SNY", "PFE", "NVO"],
    "SNY":    ["AZN", "GSK", "NVO", "PFE"],
    "RHHBY":  ["NVO", "AZN", "GSK", "ABBV"],
    "AMGN":   ["GILD", "REGN", "BIIB", "ABBV"],
    "GILD":   ["AMGN", "REGN", "BIIB", "PFE"],
    "REGN":   ["AMGN", "GILD", "BIIB", "LLY"],
    "BIIB":   ["AMGN", "GILD", "REGN", "ABBV"],
    # ── MedTech / Healthcare ──
    "MDT":    ["ABT", "SYK", "ISRG", "EW"],
    "ABT":    ["MDT", "SYK", "BDX", "DHR"],
    "SYK":    ["MDT", "ISRG", "ZBH", "ABT"],
    "ISRG":   ["SYK", "MDT", "EW", "MASI"],
    "EW":     ["ISRG", "MDT", "SYK", "ABT"],
    "DHR":    ["TMO", "ABT", "BDX", "A"],
    "TMO":    ["DHR", "ABT", "WAT", "A"],
    "UNH":    ["CVS", "CI", "HUM", "ELV"],
    "CVS":    ["UNH", "CI", "HUM", "ELV"],
    "CI":     ["UNH", "CVS", "HUM", "ELV"],
    "HUM":    ["UNH", "CVS", "CI", "ELV"],
    "ELV":    ["UNH", "CVS", "CI", "HUM"],
    # ── Consumer Staples ──
    "KO":     ["PEP", "MNST", "MDLZ", "KDP"],
    "PEP":    ["KO", "MNST", "MDLZ", "KDP"],
    "MDLZ":   ["KO", "PEP", "CPB", "HRL"],
    "PM":     ["MO", "BTI", "IMBBY"],
    "MO":     ["PM", "BTI", "IMBBY"],
    "BTI":    ["PM", "MO", "IMBBY"],
    "PG":     ["CL", "KMB", "CHD", "UL"],
    "CL":     ["PG", "CHD", "KMB", "ENR"],
    "UL":     ["PG", "CL", "RBGLY", "NESN.SW"],
    "NESN.SW":["UL", "PG", "DANOY", "KO"],
    # ── Consumer Discretionary ──
    "NKE":    ["LULU", "ADDYY", "PUM.DE", "UAA"],
    "LULU":   ["NKE", "ADDYY", "UAA", "GPS"],
    "ADDYY":  ["NKE", "LULU", "PUM.DE", "UAA"],
    "PUM.DE": ["ADDYY", "NKE", "LULU"],
    "SBUX":   ["MCD", "CMG", "YUM", "QSR"],
    "MCD":    ["SBUX", "CMG", "YUM", "QSR"],
    "CMG":    ["MCD", "SBUX", "YUM", "SHAK"],
    "YUM":    ["MCD", "QSR", "CMG", "SBUX"],
    "QSR":    ["MCD", "YUM", "CMG", "WEN"],
    "AMZN":   ["MSFT", "GOOGL", "WMT", "SHOP"],
    "EBAY":   ["AMZN", "ETSY", "W", "SHOP"],
    "ETSY":   ["EBAY", "SHOP", "W", "AMZN"],
    "W":      ["ETSY", "EBAY", "AMZN", "TGT"],
    "HD":     ["LOW", "TGT", "WMT", "COST"],
    "LOW":    ["HD", "TGT", "WMT", "ORLY"],
    # ── Industrials / Aerospace ──
    "HON":    ["MMM", "EMR", "ROK", "SIE.DE", "ABB"],
    "MMM":    ["HON", "EMR", "ITW", "PH"],
    "EMR":    ["HON", "ROK", "ABB", "SIE.DE"],
    "ROK":    ["HON", "EMR", "ABB", "SIE.DE"],
    "SIE.DE": ["ABB", "HON", "EMR", "ROK"],
    "ABB":    ["SIE.DE", "HON", "EMR", "ROK"],
    "GE":     ["RTX", "HON", "LMT", "BA"],
    "BA":     ["RTX", "LMT", "NOC", "GD"],
    "RTX":    ["LMT", "NOC", "GD", "BA"],
    "LMT":    ["RTX", "NOC", "GD", "BA"],
    "NOC":    ["LMT", "RTX", "GD", "BA"],
    "GD":     ["LMT", "RTX", "NOC", "BA"],
    "AIR.PA": ["BA", "RTX", "LMT", "HON"],
    "CAT":    ["DE", "PCAR", "CMI", "TEX"],
    "DE":     ["CAT", "AGCO", "CNH", "PCAR"],
    "UPS":    ["FDX", "DHL", "CHRW", "ODFL"],
    "FDX":    ["UPS", "ODFL", "CHRW", "XPO"],
    # ── Telecom ──
    "T":      ["VZ", "TMUS", "CHTR", "CMCSA"],
    "VZ":     ["T", "TMUS", "CHTR"],
    "TMUS":   ["T", "VZ", "DISH"],
    "DTE.DE": ["TMUS", "T", "VZ", "TEF.MC"],
    "TEF.MC": ["DTE.DE", "T", "ORAN.PA", "BT-A.L"],
    "ORAN.PA":["TEF.MC", "DTE.DE", "T", "BT-A.L"],
    # ── Real Estate / REITs ──
    "AMT":    ["CCI", "EQIX", "SBAC", "DLR"],
    "CCI":    ["AMT", "SBAC", "DLR", "EQIX"],
    "EQIX":   ["DLR", "AMT", "CCI", "CONE"],
    "DLR":    ["EQIX", "AMT", "CCI", "CONE"],
    "PLD":    ["EGP", "FR", "STAG", "REXR"],
    "SPG":    ["MAC", "O", "NNN", "KIM"],
    # ── Mining / Materials ──
    "RIO":    ["BHP", "VALE", "FCX", "GLNCY"],
    "BHP":    ["RIO", "VALE", "FCX", "GLNCY"],
    "VALE":   ["RIO", "BHP", "FCX", "GLNCY"],
    "FCX":    ["RIO", "BHP", "VALE", "SCCO"],
    "NEM":    ["GOLD", "AEM", "KGC", "WPM"],
    "GOLD":   ["NEM", "AEM", "KGC", "WPM"],
    # ── Chemical ──
    "BAS.DE": ["LIN", "APD", "LYB", "DD"],
    "LIN":    ["APD", "BAS.DE", "CE", "DD"],
    "APD":    ["LIN", "BAS.DE", "CE", "DD"],
    # ── Luxury ──
    "LVMHF":  ["PPRUY", "CFRHF", "TIF", "RMS.PA"],
    "RMS.PA": ["LVMHF", "PPRUY", "CFRHF"],
    "PPRUY":  ["LVMHF", "RMS.PA", "CFRHF"],
    # ── Other ──
    "SPOT":   ["AAPL", "GOOGL", "AMZN", "PANDORA"],
    "SNAP":   ["META", "PINS", "TWTR"],
    "PINS":   ["META", "SNAP", "GOOGL"],
}

# Sector-level fallback (broader, used if industry string doesn't match)
SECTOR_FALLBACK = {
    "technology":    ["MSFT", "AAPL", "GOOGL", "NVDA", "META"],
    "financial":     ["JPM", "BAC", "GS", "MS", "V"],
    "healthcare":    ["LLY", "JNJ", "PFE", "UNH", "MDT"],
    "energy":        ["XOM", "CVX", "BP", "SHEL", "COP"],
    "industrial":    ["HON", "GE", "CAT", "BA", "RTX"],
    "consumer":      ["AMZN", "WMT", "MCD", "NKE", "SBUX"],
    "utility":       ["NEE", "DUK", "SO", "AEP", "D"],
    "material":      ["LIN", "BHP", "RIO", "FCX", "NEM"],
    "real estate":   ["AMT", "PLD", "EQIX", "SPG", "CCI"],
    "communication": ["GOOGL", "META", "NFLX", "DIS", "CMCSA"],
}

INDUSTRY_FALLBACK = {
    "Semiconductors":            ["NVDA", "AMD", "AVGO", "QCOM", "INTC"],
    "Semiconductor Equipment":   ["AMAT", "LRCX", "KLAC", "ASML.AS", "ONTO"],
    "Software":                  ["MSFT", "CRM", "NOW", "ORCL", "SAP"],
    "Application Software":      ["CRM", "NOW", "WDAY", "SAP", "ORCL"],
    "Infrastructure Software":   ["MSFT", "ORCL", "IBM", "VMW", "PLTR"],
    "Internet":                  ["GOOGL", "META", "AMZN", "NFLX", "SNAP"],
    "Electronic Gaming":         ["ATVI", "EA", "TTWO", "RBLX", "U"],
    "Consumer Electronics":      ["AAPL", "SSNLF", "SONY", "HPQ"],
    "Auto Manufacturers":        ["TSLA", "GM", "F", "TM", "STLA"],
    "Auto Parts":                ["APTV", "MGA", "LEA", "BWA"],
    "Banks":                     ["JPM", "BAC", "WFC", "C", "GS"],
    "Financial Services":        ["V", "MA", "AXP", "PYPL", "SQ"],
    "Insurance":                 ["CB", "ALL", "PGR", "AIG", "PRU"],
    "Asset Management":          ["BLK", "SCHW", "MS", "GS", "BX"],
    "Drug Manufacturers":        ["LLY", "PFE", "JNJ", "MRK", "ABBV"],
    "Biotechnology":             ["AMGN", "GILD", "REGN", "BIIB", "VRTX"],
    "Medical Devices":           ["MDT", "ABT", "SYK", "ISRG", "EW"],
    "Healthcare Plans":          ["UNH", "CVS", "CI", "HUM", "ELV"],
    "Diagnostics":               ["DHR", "TMO", "A", "BIO", "QGEN"],
    "Oil & Gas":                 ["XOM", "CVX", "COP", "BP", "SHEL"],
    "Oil Equipment":             ["SLB", "HAL", "BKR", "NOV"],
    "Renewable Energy":          ["NEE", "ENPH", "SEDG", "RUN", "FSLR"],
    "Utilities":                 ["NEE", "DUK", "SO", "AEP", "D"],
    "Specialty Retail":          ["AMZN", "WMT", "COST", "TGT", "HD"],
    "Restaurants":               ["MCD", "SBUX", "CMG", "YUM", "QSR"],
    "Apparel":                   ["NKE", "LULU", "ADDYY", "UAA", "PVH"],
    "Luxury Goods":              ["LVMHF", "PPRUY", "RMS.PA", "CFRHF"],
    "Beverages":                 ["KO", "PEP", "MNST", "KDP", "STZ"],
    "Food":                      ["MDLZ", "GIS", "CPB", "HRL", "SJM"],
    "Tobacco":                   ["PM", "MO", "BTI", "IMBBY"],
    "Household Products":        ["PG", "CL", "KMB", "CHD", "UL"],
    "Aerospace & Defense":       ["BA", "RTX", "LMT", "NOC", "GD"],
    "Industrial Conglomerates":  ["HON", "MMM", "SIE.DE", "ABB", "EMR"],
    "Machinery":                 ["CAT", "DE", "PH", "ITW", "EMR"],
    "Transportation":            ["UPS", "FDX", "ODFL", "CSX", "UNP"],
    "Telecom":                   ["T", "VZ", "TMUS", "CHTR", "CMCSA"],
    "Media":                     ["DIS", "NFLX", "CMCSA", "PARA", "WBD"],
    "REITs":                     ["AMT", "PLD", "EQIX", "SPG", "CCI"],
    "Data Centers":              ["EQIX", "DLR", "AMT", "CCI", "CONE"],
    "Mining":                    ["RIO", "BHP", "VALE", "FCX", "NEM"],
    "Chemicals":                 ["LIN", "APD", "BAS.DE", "DD", "LYB"],
    "Steel":                     ["NUE", "STLD", "X", "CLF", "MT"],
    "Construction":              ["VNO", "PHM", "DHI", "LEN", "TOL"],
    "Travel":                    ["BKNG", "ABNB", "EXPE", "MAR", "HLT"],
    "Cybersecurity":             ["CRWD", "PANW", "ZS", "NET", "FTNT"],
    "Cloud Computing":           ["MSFT", "AMZN", "GOOGL", "CRM", "SNOW"],
    "E-Commerce":                ["AMZN", "SHOP", "EBAY", "ETSY", "W"],
    "Payments":                  ["V", "MA", "PYPL", "SQ", "AXP"],
    "Logistics":                 ["UPS", "FDX", "ODFL", "XPO", "CHRW"],
}


# ── ETF Benchmarks ─────────────────────────────────────────────────────────
ETF_MAP = {
    # Semiconductors → SMH (sector) + QQQ (tech broad)
    "NVDA": ["SMH", "QQQ"], "AMD": ["SMH", "QQQ"], "INTC": ["SMH", "QQQ"],
    "AVGO": ["SMH", "QQQ"], "QCOM": ["SMH", "QQQ"], "TSM": ["SMH", "QQQ"],
    "MRVL": ["SMH", "QQQ"], "MU":   ["SMH", "QQQ"], "TXN": ["SMH", "QQQ"],
    "ADI":  ["SMH", "QQQ"], "NXPI": ["SMH", "QQQ"], "MCHP": ["SMH", "QQQ"],
    "AMAT": ["SMH", "QQQ"], "LRCX": ["SMH", "QQQ"], "KLAC": ["SMH", "QQQ"],
    "ONTO": ["SMH", "QQQ"], "ASML": ["SMH", "QQQ"], "ASML.AS": ["SMH", "QQQ"],
    # Big Tech → XLK + QQQ
    "AAPL": ["XLK", "QQQ"], "MSFT": ["XLK", "QQQ"],
    # Internet / Comm → XLC + QQQ
    "GOOGL": ["XLC", "QQQ"], "GOOG": ["XLC", "QQQ"],
    "META":  ["XLC", "QQQ"], "NFLX": ["XLC", "QQQ"],
    "DIS":   ["XLC", "SPY"], "CMCSA": ["XLC", "SPY"],
    "T":     ["XLC", "SPY"], "VZ": ["XLC", "SPY"],
    # ERP / SaaS → IGV (iShares Software) + QQQ
    "SAP":   ["IGV", "QQQ"], "SAP.DE": ["IGV", "QQQ"],
    "CRM":   ["IGV", "QQQ"], "NOW":    ["IGV", "QQQ"],
    "WDAY":  ["IGV", "QQQ"], "ORCL":   ["IGV", "QQQ"],
    "IBM":   ["IGV", "XLK"], "PLTR":   ["IGV", "QQQ"],
    "SNOW":  ["IGV", "QQQ"], "MDB":    ["IGV", "QQQ"],
    "DDOG":  ["IGV", "QQQ"], "ESTC":   ["IGV", "QQQ"],
    # Cybersecurity → CIBR + XLK
    "CRWD":  ["CIBR", "XLK"], "PANW": ["CIBR", "XLK"],
    "ZS":    ["CIBR", "XLK"], "NET":  ["CIBR", "XLK"],
    "FTNT":  ["CIBR", "XLK"], "S":    ["CIBR", "XLK"],
    # E-Commerce / Retail → XLY + SPY
    "AMZN":  ["XLY", "QQQ"], "SHOP": ["XLY", "QQQ"],
    "EBAY":  ["XLY", "SPY"], "ETSY": ["XLY", "SPY"],
    "WMT":   ["XLP", "SPY"], "COST": ["XLP", "SPY"],
    "TGT":   ["XLY", "SPY"], "HD":   ["XLY", "SPY"],
    # Auto / EV → KARS (Electric Vehicles ETF) + XLY
    "TSLA":  ["KARS", "XLY"], "RIVN": ["KARS", "XLY"],
    "NIO":   ["KARS", "XLY"], "GM":   ["XLY", "SPY"], "F": ["XLY", "SPY"],
    # Financials / Banks → XLF + KBE
    "JPM":   ["XLF", "KBE"], "BAC": ["XLF", "KBE"],
    "WFC":   ["XLF", "KBE"], "C":   ["XLF", "KBE"],
    "GS":    ["XLF", "SPY"], "MS":  ["XLF", "SPY"],
    "V":     ["XLF", "SPY"], "MA":  ["XLF", "SPY"],
    "PYPL":  ["XLF", "SPY"], "SQ":  ["XLF", "SPY"],
    "AXP":   ["XLF", "SPY"], "COF": ["XLF", "KBE"],
    # Healthcare / Pharma → XLV + IBB
    "JNJ":   ["XLV", "SPY"], "PFE":  ["XLV", "IBB"],
    "LLY":   ["XLV", "IBB"], "NVO":  ["XLV", "IBB"],
    "MRK":   ["XLV", "SPY"], "ABBV": ["XLV", "SPY"],
    "BMY":   ["XLV", "IBB"], "AZN":  ["XLV", "IBB"],
    "AMGN":  ["IBB", "XLV"], "GILD": ["IBB", "XLV"],
    "REGN":  ["IBB", "XLV"], "BIIB": ["IBB", "XLV"],
    "MDT":   ["XLV", "SPY"], "ABT":  ["XLV", "SPY"],
    "SYK":   ["XLV", "SPY"], "ISRG": ["XLV", "SPY"],
    "DHR":   ["XLV", "SPY"], "TMO":  ["XLV", "SPY"],
    "UNH":   ["XLV", "SPY"], "CVS":  ["XLV", "SPY"],
    # Energy → XLE + OIH
    "XOM":   ["XLE", "SPY"], "CVX":  ["XLE", "SPY"],
    "BP":    ["XLE", "SPY"], "SHEL": ["XLE", "SPY"],
    "COP":   ["XLE", "SPY"], "SLB":  ["OIH", "XLE"],
    "HAL":   ["OIH", "XLE"],
    # Consumer Staples → XLP + SPY
    "KO":    ["XLP", "SPY"], "PEP":  ["XLP", "SPY"],
    "PG":    ["XLP", "SPY"], "PM":   ["XLP", "SPY"],
    "MO":    ["XLP", "SPY"], "MDLZ": ["XLP", "SPY"],
    # Consumer Discretionary
    "MCD":   ["XLY", "SPY"], "SBUX": ["XLY", "SPY"],
    "CMG":   ["XLY", "SPY"], "NKE":  ["XLY", "SPY"],
    "LULU":  ["XLY", "SPY"],
    # Industrials → XLI + SPY
    "HON":   ["XLI", "SPY"], "GE":   ["XLI", "SPY"],
    "CAT":   ["XLI", "SPY"], "DE":   ["XLI", "SPY"],
    "BA":    ["XLI", "SPY"], "RTX":  ["XLI", "SPY"],
    "LMT":   ["XLI", "SPY"], "NOC":  ["XLI", "SPY"],
    "UPS":   ["XLI", "SPY"], "FDX":  ["XLI", "SPY"],
    # Materials → XLB + SPY
    "LIN":   ["XLB", "SPY"], "BHP":  ["XLB", "SPY"],
    "RIO":   ["XLB", "SPY"], "FCX":  ["XLB", "SPY"],
    "NEM":   ["GDX", "XLB"], "GOLD": ["GDX", "XLB"],
    # Real Estate → XLRE + VNQ
    "AMT":   ["XLRE", "VNQ"], "PLD":  ["XLRE", "VNQ"],
    "EQIX":  ["XLRE", "QQQ"], "DLR": ["XLRE", "VNQ"],
    "SPG":   ["XLRE", "VNQ"],
    # Utilities → XLU + SPY
    "NEE":   ["XLU", "SPY"], "DUK":  ["XLU", "SPY"],
}

SECTOR_ETF_MAP = {
    "technology":        ["XLK", "QQQ"],
    "communication":     ["XLC", "QQQ"],
    "financial":         ["XLF", "SPY"],
    "healthcare":        ["XLV", "SPY"],
    "energy":            ["XLE", "SPY"],
    "consumer cyclical": ["XLY", "SPY"],
    "consumer defensive":["XLP", "SPY"],
    "consumer":          ["XLY", "SPY"],
    "industrial":        ["XLI", "SPY"],
    "utility":           ["XLU", "SPY"],
    "basic materials":   ["XLB", "SPY"],
    "material":          ["XLB", "SPY"],
    "real estate":       ["XLRE", "VNQ"],
}


def get_benchmark_etfs(ticker: str, sector: str) -> list:
    """Returns [sector_etf, broad_etf] for the given ticker/sector."""
    etfs = ETF_MAP.get(ticker.upper())
    if not etfs:
        s = (sector or "").lower()
        for key, vals in SECTOR_ETF_MAP.items():
            if key in s:
                etfs = vals
                break
    return list(etfs) if etfs else ["SPY", "QQQ"]


def _normalize_str(s: str) -> str:
    return s.lower().replace("—", "-").replace("–", "-").replace("/", " ").strip()


def get_auto_peers(ticker: str, industry: str) -> list:
    """Returns up to 4 peer tickers. PEER_MAP → INDUSTRY_FALLBACK → SECTOR_FALLBACK."""
    tk = ticker.upper()
    peers = PEER_MAP.get(tk, [])

    if not peers and industry:
        ind = _normalize_str(industry)
        # Try every INDUSTRY_FALLBACK key — take the best (longest) match
        best_key, best_len = None, 0
        for key in INDUSTRY_FALLBACK:
            k = _normalize_str(key)
            if k in ind or ind in k:
                if len(k) > best_len:
                    best_key, best_len = key, len(k)
        if best_key:
            peers = [p for p in INDUSTRY_FALLBACK[best_key] if p.upper() != tk]

    if not peers and industry:
        ind_lower = industry.lower()
        for key, vals in SECTOR_FALLBACK.items():
            if key in ind_lower:
                peers = [p for p in vals if p.upper() != tk]
                break

    return [p for p in peers if p.upper() != tk][:4]


def render_peer_perf_chart(main_ticker: str, peers: list, period: str = "1y",
                           etfs: list = None):
    stock_colors = ["#6366f1", "#f97316", "#10b981", "#f59e0b", "#ef4444"]
    stock_widths = [3.0, 1.8, 1.8, 1.8, 1.8]
    etf_colors   = ["#94a3b8", "#64748b"]   # gray tones, clearly distinct

    fig = go.Figure()

    # Stock lines — solid
    all_stocks = [main_ticker] + peers
    for ticker, color, width in zip(all_stocks, stock_colors, stock_widths):
        hist = fetch_price_history(ticker, period)
        if hist.empty:
            continue
        normed = hist["Close"] / hist["Close"].iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=hist.index, y=normed,
            mode="lines", name=ticker,
            line=dict(color=color, width=width),
            hovertemplate=f"<b>{ticker}</b>  %{{y:.1f}}<extra></extra>",
        ))

    # ETF lines — dashed, clearly labeled
    for etf, color in zip(etfs or [], etf_colors):
        hist = fetch_price_history(etf, period)
        if hist.empty:
            continue
        normed = hist["Close"] / hist["Close"].iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=hist.index, y=normed,
            mode="lines", name=f"{etf} (ETF)",
            line=dict(color=color, width=1.5, dash="dash"),
            hovertemplate=f"<b>{etf} ETF</b>  %{{y:.1f}}<extra></extra>",
        ))

    fig.add_hline(y=100, line_dash="dot",
                  line_color="rgba(128,128,128,0.3)", line_width=1)
    layout = {**_CHART_LAYOUT, "height": 310,
              "yaxis": {**_CHART_LAYOUT["yaxis"], "title": "Performance (Start = 100)"}}
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)


# Gewichtungen mit analytischer Begründung
METRIC_WEIGHTS = {
    "ROIC−WACC":  0.25,   # Wertschöpfung: ROIC > WACC = echter Mehrwert
    "DCF Upside": 0.20,   # Intrinsischer Wert: wie viel Luft nach oben?
    "EV/EBITDA":  0.15,   # Relativ: kapitalstrukturneutral, M&A-Maßstab
    "PEG":        0.15,   # Wachstum fair bezahlt? Lynch-Regel
    "P/FCF":      0.12,   # Cashflow-Realität: schwerer zu fälschen als EPS
    "ROIC %":     0.08,   # Absolute Kapitalrendite: Moat-Proxy
    "ND/EBITDA":  0.05,   # Bilanzsicherheit: Schulden-Puffer
    # P/E bewusst ausgeschlossen: blind für Schulden, zyklisch verzerrt
}
SCORE_LOWER_BETTER = {"EV/EBITDA", "PEG", "P/FCF", "ND/EBITDA"}


def _composite_scores(rows: list) -> dict:
    """Normalisiert jede Metrik auf 0–100 und berechnet gewichteten Gesamtscore."""
    scores = {r["_ticker"]: 0.0 for r in rows}
    weight_used = {r["_ticker"]: 0.0 for r in rows}

    for metric, weight in METRIC_WEIGHTS.items():
        vals = {r["_ticker"]: r.get(metric)
                for r in rows if r.get(metric) is not None}
        if len(vals) < 2:
            continue
        mn, mx = min(vals.values()), max(vals.values())
        if mx == mn:
            continue
        for tk, val in vals.items():
            if metric in SCORE_LOWER_BETTER:
                norm = (mx - val) / (mx - mn) * 100
            else:
                norm = (val - mn) / (mx - mn) * 100
            scores[tk] += norm * weight
            weight_used[tk] += weight

    # Normalize by actual weight used (handles missing data gracefully)
    return {tk: (scores[tk] / weight_used[tk] if weight_used[tk] > 0 else 0.0)
            for tk in scores}


def render_peer_table(main_ticker: str, peers: list, rf: float, erp: float,
                      g_high: float, years: int, g_term: float):
    """Fetch metrics, score all peers, render ranked table with winner."""
    all_tickers = [main_ticker] + peers
    rows = []
    for tk in all_tickers:
        try:
            dp = fetch_data(tk)
        except Exception:
            continue
        mp = compute_multiples(dp)
        wp = compute_wacc(dp, rf, erp)["wacc"]
        rp = risk_metrics(dp, wp)
        dp_dcf = run_dcf(dp, wp, g_high, years, g_term)
        rows.append({
            "_ticker": tk,
            "Ticker": tk,
            "Name": dp["name"][:24] + ("…" if len(dp["name"]) > 24 else ""),
            "Mkt Cap": dp["mcap"],
            "P/E": mp["P/E"],
            "EV/EBITDA": mp["EV/EBITDA"],
            "PEG": mp["PEG"],
            "P/FCF": mp["P/FCF"],
            "ROIC %": rp["roic"] * 100 if rp["roic"] is not None else None,
            "ROIC−WACC": rp["spread"] * 100 if rp["spread"] is not None else None,
            "ND/EBITDA": rp["net_debt_ebitda"],
            "DCF Upside": dp_dcf["upside"] * 100 if dp_dcf and dp_dcf.get("upside") else None,
        })

    if not rows:
        st.info("Peer-Daten nicht verfügbar.")
        return

    # ── Composite scores ──
    comp = _composite_scores(rows)
    winner_tk = max(comp, key=comp.get)
    winner_row = next(r for r in rows if r["_ticker"] == winner_tk)
    winner_score = comp[winner_tk]
    main_score = comp.get(main_ticker, 0)
    main_rank = sorted(comp.values(), reverse=True).index(main_score) + 1

    # ── Winner card ──
    is_main_winner = winner_tk == main_ticker
    w_color = "#6366f1" if is_main_winner else "#10b981"
    rank_txt = ("— das ist die analysierte Aktie 🏆"
                if is_main_winner
                else f"— Rang #{main_rank} für {main_ticker} ({main_score:.0f}/100)")
    st.markdown(f"""
<div style="display:flex;align-items:center;gap:20px;
            background:rgba(16,185,129,0.07);border:1.5px solid {w_color};
            border-radius:14px;padding:16px 22px;margin:14px 0 18px">
  <div style="font-size:2rem">🏆</div>
  <div>
    <div style="font-size:10px;font-weight:700;letter-spacing:1.2px;
                text-transform:uppercase;color:#9ca3af;margin-bottom:2px">
      Gewichteter Peer-Gewinner
    </div>
    <div style="font-size:18px;font-weight:800;color:{w_color}">
      {winner_tk} &nbsp;<span style="font-size:13px;font-weight:500;color:#9ca3af">{winner_row["Name"]}</span>
    </div>
    <div style="font-size:12px;color:#9ca3af;margin-top:2px">
      Composite Score <b style="color:{w_color}">{winner_score:.0f}/100</b> {rank_txt}
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Score-Gewichtungen anzeigen ──
    with st.expander("⚖️ Gewichtungsmodell — wie der Score berechnet wird"):
        weight_cols = st.columns(len(METRIC_WEIGHTS))
        labels = {
            "ROIC−WACC":  "Wertschöpfung",
            "DCF Upside": "Intrins. Wert",
            "EV/EBITDA":  "Rel. Bewertung",
            "PEG":        "Wachstum/Preis",
            "P/FCF":      "FCF-Qualität",
            "ROIC %":     "Kapitalrendite",
            "ND/EBITDA":  "Bilanz-Safety",
        }
        for col, (metric, weight) in zip(weight_cols, METRIC_WEIGHTS.items()):
            direction = "↓ niedriger = besser" if metric in SCORE_LOWER_BETTER else "↑ höher = besser"
            col.markdown(
                f"<div style='text-align:center'>"
                f"<div style='font-size:20px;font-weight:800;color:#6366f1'>{int(weight*100)}%</div>"
                f"<div style='font-size:11px;font-weight:700'>{metric}</div>"
                f"<div style='font-size:10px;color:#6b7280'>{labels[metric]}</div>"
                f"<div style='font-size:9px;color:#9ca3af;margin-top:2px'>{direction}</div>"
                f"</div>", unsafe_allow_html=True)
        st.caption("P/E bewusst ausgeschlossen — blind für Schulden & zyklisch verzerrt.")

    # ── Tabelle ──
    numeric_cols = ["EV/EBITDA", "PEG", "P/FCF", "ROIC %",
                    "ROIC−WACC", "ND/EBITDA", "DCF Upside"]

    def best_ticker(col):
        vals = {r["_ticker"]: r[col] for r in rows if r[col] is not None}
        if not vals:
            return None
        return min(vals, key=vals.get) if col in SCORE_LOWER_BETTER else max(vals, key=vals.get)

    bests = {col: best_ticker(col) for col in numeric_cols}

    th = "padding:8px 12px;font-size:10px;font-weight:700;letter-spacing:1px;" \
         "text-transform:uppercase;color:#9ca3af;text-align:right;white-space:nowrap"
    header_cells = (
        f'<th style="{th};text-align:left">Ticker</th>'
        f'<th style="{th};text-align:left">Name</th>'
        f'<th style="{th}">Mkt Cap</th>'
        + "".join(f'<th style="{th}">{c}</th>' for c in numeric_cols)
        + f'<th style="{th}">Score</th>'
    )

    # Sort rows by score descending
    rows_sorted = sorted(rows, key=lambda r: comp.get(r["_ticker"], 0), reverse=True)

    body_rows = []
    for rank, row in enumerate(rows_sorted, 1):
        tk = row["_ticker"]
        is_main = tk == main_ticker
        score_val = comp.get(tk, 0)

        row_bg = "rgba(99,102,241,0.08)" if is_main else "transparent"
        border_l = "border-left:3px solid #6366f1;" if is_main else \
                   "border-left:3px solid rgba(128,128,128,0.0);"

        rank_icon = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"

        cells = [
            f'<td style="padding:9px 12px;font-weight:800;font-size:13px;white-space:nowrap">'
            f'{rank_icon} {tk}</td>',
            f'<td style="padding:9px 12px;font-size:12px;color:#9ca3af;white-space:nowrap">'
            f'{row["Name"]}</td>',
            f'<td style="padding:9px 12px;font-size:12px;text-align:right">'
            f'{fmt_big(row["Mkt Cap"])}</td>',
        ]

        for col in numeric_cols:
            val = row[col]
            is_best = bests.get(col) == tk
            suf = "%" if col in ("ROIC %", "ROIC−WACC", "DCF Upside") else "x"
            txt = (f"{val:+.1f}{suf}" if col in ("ROIC−WACC", "DCF Upside") and val is not None
                   else f"{val:.1f}{suf}" if val is not None else "—")
            cell_style = ("background:rgba(16,185,129,0.15);color:#10b981;"
                          "border-radius:6px;padding:2px 7px;" if is_best else "")
            cells.append(
                f'<td style="padding:9px 12px;text-align:right;font-size:12px">'
                f'<span style="{cell_style}">{txt}</span></td>'
            )

        # Score cell with mini progress bar
        s_color = "#10b981" if score_val >= 65 else "#f59e0b" if score_val >= 35 else "#ef4444"
        score_cell = (
            f'<td style="padding:9px 12px;text-align:right;min-width:90px">'
            f'<div style="display:flex;align-items:center;gap:6px;justify-content:flex-end">'
            f'<div style="flex:1;max-width:52px;height:5px;background:rgba(128,128,128,0.2);'
            f'border-radius:99px;overflow:hidden">'
            f'<div style="width:{score_val:.0f}%;height:100%;background:{s_color};'
            f'border-radius:99px"></div></div>'
            f'<span style="font-size:13px;font-weight:800;color:{s_color}">'
            f'{score_val:.0f}</span>'
            f'</div></td>'
        )
        cells.append(score_cell)

        body_rows.append(
            f'<tr style="background:{row_bg};{border_l}'
            f'border-bottom:1px solid rgba(128,128,128,0.07)">'
            + "".join(cells) + "</tr>"
        )

    table_html = f"""
<div style="overflow-x:auto;border-radius:14px;
            border:1px solid rgba(255,255,255,0.08);margin-top:4px">
<table style="width:100%;border-collapse:collapse;font-family:Inter,sans-serif">
  <thead>
    <tr style="border-bottom:1px solid rgba(255,255,255,0.09)">{header_cells}</tr>
  </thead>
  <tbody>{''.join(body_rows)}</tbody>
</table>
</div>
<div style="display:flex;gap:20px;font-size:11px;color:#6b7280;margin-top:8px">
  <span>🟣 Analysierte Aktie</span>
  <span>🟢 Bester Einzelwert je Spalte</span>
  <span>Score: 🟢 ≥65 · 🟡 35–64 · 🔴 &lt;35</span>
</div>"""
    st.markdown(table_html, unsafe_allow_html=True)


# ===========================================================================
# 10b. UI HELPERS
# ===========================================================================
def fmt(v, suffix="", prefix="", dec=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{prefix}{v:,.{dec}f}{suffix}"


def fmt_big(v, cur=""):
    if v is None:
        return "—"
    for unit, div in [("T", 1e12), ("Mrd", 1e9), ("Mio", 1e6)]:
        if abs(v) >= div:
            return f"{v/div:,.1f} {unit} {cur}".strip()
    return f"{v:,.0f} {cur}".strip()


# ===========================================================================
# 11. CSS + HTML COMPONENTS
# ===========================================================================
def inject_css():
    st.markdown("""<style>
#MainMenu, footer, header { visibility: hidden; }
button[data-baseweb="tab"] { font-weight: 600 !important; font-size: 13px !important; }
hr { opacity: 0.12 !important; margin: 20px 0 !important; }
section[data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,0.12) !important; }
</style>""", unsafe_allow_html=True)


def _card(label: str, value: str, delta: str = "", delta_pos=None,
          accent_color: str = "") -> str:
    """Single metric card as HTML string."""
    if delta_pos is True:
        d_color, d_icon = "#10b981", "▲ "
    elif delta_pos is False:
        d_color, d_icon = "#ef4444", "▼ "
    else:
        d_color, d_icon = "#9ca3af", ""
    delta_block = (
        f'<div style="color:{d_color};font-size:11.5px;font-weight:600;margin-top:5px">'
        f'{d_icon}{delta}</div>'
    ) if delta else '<div style="height:17px"></div>'
    border_top = (f"border-top:3px solid {accent_color};" if accent_color else
                  "border-top:3px solid rgba(255,255,255,0.06);")
    return f"""<div style="
        background:rgba(255,255,255,0.04);
        border:1px solid rgba(255,255,255,0.09);
        {border_top}
        border-radius:14px;
        padding:18px 16px 14px;
        box-shadow:0 2px 14px rgba(0,0,0,0.15),0 1px 3px rgba(0,0,0,0.1);
    ">
      <div style="color:#9ca3af;font-size:10px;font-weight:700;
                  letter-spacing:1.4px;text-transform:uppercase;margin-bottom:7px">{label}</div>
      <div style="font-size:21px;font-weight:800;letter-spacing:-0.5px;line-height:1.15">{value}</div>
      {delta_block}
    </div>"""


def kpi_row(cards: list):
    """Render a horizontal row of metric cards. Each card = dict from _card()."""
    cols = f"repeat({len(cards)},1fr)"
    inner = "".join(cards)
    st.markdown(
        f'<div style="display:grid;grid-template-columns:{cols};gap:12px;margin:20px 0 26px">'
        f'{inner}</div>',
        unsafe_allow_html=True)


def company_header(name: str, ticker: str, sector: str, industry: str,
                   is_cyclical: bool = False):
    badge = ('<span style="background:rgba(245,158,11,0.15);color:#f59e0b;'
             'font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;'
             'padding:2px 8px;border-radius:99px;margin-left:10px">ZYKLIKER</span>'
             if is_cyclical else "")
    st.markdown(f"""
<div style="margin-bottom:4px">
  <div style="font-size:26px;font-weight:800;letter-spacing:-0.04em;line-height:1.2">
    {name}
    <span style="font-size:14px;font-weight:500;color:#6b7280;margin-left:10px">{ticker}</span>
    {badge}
  </div>
  <div style="color:#6b7280;font-size:12.5px;font-weight:500;margin-top:4px">
    {sector} &nbsp;·&nbsp; {industry}
  </div>
</div>""", unsafe_allow_html=True)


# ===========================================================================
# 12. CHARTS
# ===========================================================================
_CHART_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, -apple-system, sans-serif", size=12),
    margin=dict(l=0, r=10, t=12, b=0),
    xaxis=dict(showgrid=False, zeroline=False,
               showline=False, tickfont=dict(size=11)),
    yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.10)",
               zeroline=False, showline=False, tickfont=dict(size=11)),
    hovermode="x unified",
    legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12, weight=600)),
    hoverlabel=dict(bgcolor="rgba(20,20,20,0.85)", font_size=12,
                    font_family="Inter, sans-serif", bordercolor="rgba(255,255,255,0.1)"),
)


def render_price_chart(ticker: str, dcf_fair_value=None, currency: str = "",
                       period: str = "5y"):
    hist = fetch_price_history(ticker, period)
    if hist.empty:
        st.info("Kursverlauf nicht verfügbar.")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist.index, y=hist["Close"],
        mode="lines", name=ticker,
        line=dict(color="#4C8BF5", width=2.5),
        fill="tozeroy", fillcolor="rgba(76,139,245,0.06)",
        hovertemplate=f"<b>{ticker}</b>  %{{y:,.2f}} {currency}<extra></extra>",
    ))

    if dcf_fair_value is not None and dcf_fair_value > 0:
        price_last = float(hist["Close"].iloc[-1])
        diff_pct = (dcf_fair_value / price_last - 1) * 100
        color = "#10b981" if diff_pct >= 0 else "#ef4444"
        fig.add_hline(
            y=dcf_fair_value,
            line_dash="dash", line_color=color, line_width=2,
            annotation_text=f"  DCF Fair Value  {dcf_fair_value:.2f} {currency}  ({diff_pct:+.1f}%)",
            annotation_position="top right",
            annotation_font=dict(color=color, size=11, weight=700),
            annotation_bgcolor="rgba(0,0,0,0)",
        )

    layout = {**_CHART_LAYOUT, "height": 280,
              "yaxis": {**_CHART_LAYOUT["yaxis"], "title": f"Kurs ({currency})"}}
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)


def render_peer_chart(t1: str, t2: str, period: str = "3y"):
    h1 = fetch_price_history(t1, period)
    h2 = fetch_price_history(t2, period)

    fig = go.Figure()
    for hist, ticker, color in [(h1, t1, "#4C8BF5"), (h2, t2, "#f97316")]:
        if hist.empty:
            continue
        normed = hist["Close"] / hist["Close"].iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=hist.index, y=normed,
            mode="lines", name=ticker,
            line=dict(color=color, width=2.5),
            hovertemplate=f"<b>{ticker}</b>  %{{y:.1f}}<extra></extra>",
        ))

    fig.add_hline(y=100, line_dash="dot",
                  line_color="rgba(128,128,128,0.35)", line_width=1)
    layout = {**_CHART_LAYOUT, "height": 300,
              "yaxis": {**_CHART_LAYOUT["yaxis"], "title": "Performance (Start = 100)"}}
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# CSS + SIDEBAR & NAVIGATION
# ===========================================================================
inject_css()

with st.sidebar:
    st.markdown("### 📊 Intrinsic Value Terminal")
    st.divider()
    page = st.radio(
        "nav", ["🔍 Single Stock Deep Dive", "⚖️ Peer Comparison", "📚 KPI Education Hub"],
        label_visibility="collapsed"
    )
    st.divider()

    if page in ("🔍 Single Stock Deep Dive", "⚖️ Peer Comparison"):
        with st.expander("⚙️ Modell-Annahmen", expanded=False):
            rf = st.number_input("Risikofreier Zins (10J)", 0.0, 0.10, 0.045, 0.001,
                                 format="%.3f")
            erp = st.number_input("Equity Risk Premium", 0.0, 0.12, 0.050, 0.001,
                                  format="%.3f")
            st.divider()
            g_high = st.number_input("DCF Wachstum Jahr 1", -0.20, 0.60, 0.10, 0.01,
                                     format="%.2f")
            years = st.slider("Projektionsjahre", 5, 15, 10)
            g_term = st.number_input("Terminal Growth", 0.0, 0.05, 0.025, 0.005,
                                     format="%.3f")
            if page == "🔍 Single Stock Deep Dive":
                st.divider()
                fade = st.checkbox("Wachstum ausfaden", value=True)
                wacc_override = st.number_input("WACC-Override (0 = auto)", 0.0, 0.30, 0.0,
                                                0.005, format="%.3f")
                force_cyclical = st.checkbox("Als Zykliker behandeln", value=False)
    else:
        # Page 3 has no model inputs — set defaults so variables always exist
        rf, erp, g_high, years, g_term = 0.045, 0.050, 0.10, 10, 0.025
        fade, wacc_override, force_cyclical = True, 0.0, False

    if page == "🔍 Single Stock Deep Dive":
        chart_period = st.selectbox("Chart-Zeitraum", ["1y", "3y", "5y", "10y"], index=2)
    elif page == "⚖️ Peer Comparison":
        peer_period = st.selectbox("Chart-Zeitraum", ["1y", "3y", "5y"], index=1)

    st.divider()
    st.caption("Daten via Yahoo Finance · Kein Anlageberatung")


# ===========================================================================
# PAGE 1: SINGLE STOCK DEEP DIVE
# ===========================================================================
if page == "🔍 Single Stock Deep Dive":
    st.title("🔍 Single Stock Deep Dive")

    ticker_in = ticker_input(
        "🔎 Ticker oder Unternehmensname",
        key="p1_ticker")

    if not ticker_in:
        st.info("Gib einen Ticker (AAPL, SAP.DE) oder Unternehmensnamen (Apple, Microsoft, SAP) ein.")
        st.stop()

    try:
        with st.spinner(f"Lade Daten für {ticker_in}…"):
            d = fetch_data(ticker_in)
    except Exception as e:
        st.error(f"❌ {e} — Ticker prüfen (Yahoo-Schreibweise) oder erneut versuchen.")
        st.stop()

    mult = compute_multiples(d)
    wacc_pack = compute_wacc(d, rf, erp)
    wacc = wacc_override if wacc_override > 0 else wacc_pack["wacc"]
    dcf = run_dcf(d, wacc, g_high, years, g_term, fade=fade)
    rev_g = reverse_dcf(d, wacc, years, g_term)
    cyclical = force_cyclical or is_cyclical(d)
    norm = normalized_pe(d) if cyclical else None
    risk = risk_metrics(d, wacc)
    sens = sensitivity_matrix(d, wacc, g_high, years, g_term)
    try:
        hist = historical_multiples(d["ticker"])
    except Exception:
        hist = {}
    verdict = verdict_engine(d, mult, dcf, rev_g, risk, hist, norm)

    # ── Company header ──
    company_header(d["name"], d["ticker"], d["sector"], d["industry"], cyclical)

    # ── KPI cards (pure HTML — no CSS selector fragility) ──
    w52_d = w52_dp = None
    if d["price"] and d["w52_high"]:
        pct = (d["price"] / d["w52_high"] - 1) * 100
        w52_d, w52_dp = f"{pct:.1f}% vom 52W-High", pct >= 0

    fv_str = fmt(dcf["fair_value"], f" {d['currency']}", dec=2) if dcf else "—"
    fv_d = fv_dp = None
    if dcf and dcf.get("upside") is not None:
        fv_d = f"{dcf['upside']*100:+.1f}% vs Kurs"
        fv_dp = dcf["upside"] >= 0

    roic_str = fmt(risk["roic"] * 100 if risk["roic"] else None, "%", dec=1)
    sp_d = sp_dp = None
    if risk["spread"] is not None:
        sp_d = f"{risk['spread']*100:+.1f}pp vs WACC"
        sp_dp = risk["spread"] >= 0

    v_accent = ("#10b981" if verdict["verdict"] == "UNDERVALUED"
                else "#ef4444" if verdict["verdict"] == "OVERVALUED" else "#f59e0b")

    kpi_row([
        _card("Kurs", fmt(d["price"], f" {d['currency']}", dec=2),
              w52_d, w52_dp, "#6366f1"),
        _card("Market Cap", fmt_big(d["mcap"], d["currency"]), accent_color="#6366f1"),
        _card("DCF Fair Value", fv_str, fv_d, fv_dp, v_accent),
        _card("WACC", fmt(wacc * 100, "%", dec=2), accent_color="#6366f1"),
        _card("ROIC", roic_str, sp_d, sp_dp,
              "#10b981" if (risk["spread"] or 0) >= 0 else "#ef4444"),
    ])

    # ── Price chart ──
    render_price_chart(
        ticker_in,
        dcf_fair_value=dcf["fair_value"] if dcf else None,
        currency=d["currency"],
        period=chart_period,
    )

    # ── Verdict box ──
    v = verdict["verdict"]
    v_color = "#10b981" if v == "UNDERVALUED" else "#ef4444" if v == "OVERVALUED" else "#f59e0b"
    v_bg = (
        "rgba(16,185,129,0.07)" if v == "UNDERVALUED"
        else "rgba(239,68,68,0.07)" if v == "OVERVALUED"
        else "rgba(245,158,11,0.07)"
    )
    score_bar_w = int(abs(verdict["norm_score"]) * 100)
    score_bar_color = v_color

    def _reason_icon(r: str) -> str:
        low = r.lower()
        if any(k in low for k in ("unterbewertet", "konservativ", "nicht voll bezahlt",
                                   "quartil ✅", "schafft", "echten wert")):
            return "✅"
        if any(k in low for k in ("überbewertet", "ueberbewertet", "ambitioniert",
                                   "vernichtung", "wertvernichtung", "peak-earnings",
                                   "daempfen", "abschlag", "quartil ⚠")):
            return "⚠️"
        return "◾"

    reason_html = "".join(
        f"<li style='margin:5px 0;line-height:1.5'>"
        f"<span style='margin-right:6px'>{_reason_icon(r)}</span>{r}</li>"
        for r in verdict["reasons"]
    )

    st.markdown(f"""
<div style="
    border:1.5px solid {v_color};
    border-radius:16px;
    background:{v_bg};
    padding:24px 28px;
    margin: 8px 0 20px 0;
    display:flex; gap:32px; align-items:flex-start;
">
  <div style="min-width:200px">
    <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.1em;
                text-transform:uppercase;color:#8b949e;margin-bottom:4px">
      Verdict
    </div>
    <div style="font-size:2rem;font-weight:800;color:{v_color};
                letter-spacing:-0.02em;line-height:1.1">
      {v}
    </div>
    <div style="margin-top:12px;font-size:0.72rem;color:#8b949e;font-weight:600">
      Konvergenz-Score
    </div>
    <div style="background:rgba(128,128,128,0.15);border-radius:99px;
                height:6px;margin-top:4px;overflow:hidden">
      <div style="width:{score_bar_w}%;height:100%;
                  background:{score_bar_color};border-radius:99px"></div>
    </div>
    <div style="font-size:0.85rem;font-weight:700;color:{v_color};margin-top:4px">
      {verdict['norm_score']:+.2f} <span style="color:#8b949e;font-weight:400">(−1…+1)</span>
    </div>
  </div>
  <div style="flex:1;border-left:1px solid rgba(128,128,128,0.15);padding-left:28px">
    <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.1em;
                text-transform:uppercase;color:#8b949e;margin-bottom:10px">
      Begründung · Konvergenzsignale
    </div>
    <ul style="margin:0;padding:0;list-style:none;font-size:0.88rem">
      {reason_html}
    </ul>
  </div>
</div>
""", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📐 Multiples", "💰 DCF & Reverse", "🛡️ Risiko & Qualität",
         "📉 Sensitivität", "📜 Historie & Summary"])

    with tab1:
        st.subheader("Relativ-Bewertung")
        if not mult["is_profitable"]:
            st.warning("⚠️ Verlustfirma — P/E wird ignoriert. Fokus auf EV/Sales & P/FCF.")
        cols = st.columns(6)
        items = [("P/E", mult["P/E"], "x"), ("EV/EBITDA", mult["EV/EBITDA"], "x"),
                 ("EV/Sales", mult["EV/Sales"], "x"), ("PEG", mult["PEG"], ""),
                 ("P/B", mult["P/B"], "x"), ("P/FCF", mult["P/FCF"], "x")]
        for col, (name, val, suf) in zip(cols, items):
            col.metric(name, fmt(val, suf, dec=2))
        st.caption("EV/EBITDA = Kapitalstruktur-neutral. P/FCF = Wahrheitstrüffel. PEG < 1 ⇒ Wachstum nicht voll bezahlt.")
        if not mult["fcf_positive"]:
            st.info("Hinweis: FCF ≤ 0 — P/FCF nicht aussagekräftig.")
        if d["sector"] == "Financial Services":
            st.success("🏦 Financials erkannt — P/B ist hier die Leit-Kennzahl.")

    with tab2:
        st.subheader("Discounted Cash Flow")
        if dcf:
            a, b, c = st.columns(3)
            a.metric("Fair Value / Aktie",
                     fmt(dcf["fair_value"], dec=2, suffix=f" {d['currency']}"))
            b.metric("Enterprise Value (DCF)", fmt_big(dcf["ev"], d["currency"]))
            c.metric("Terminal-Anteil am EV",
                     fmt(dcf["tv_share_of_ev"] * 100, "%", dec=0))
            st.caption(
                f"Start-FCF (Ø 3J geglättet): {fmt_big(dcf['base_fcf'], d['currency'])} · "
                f"WACC {wacc*100:.2f}% · g₁ {g_high*100:.1f}% → g∞ {g_term*100:.1f}% · "
                f"{years} Jahre")
            df_proj = pd.DataFrame(dcf["fcfs"], columns=["Jahr", "Wachstum", "FCF", "Barwert"])
            df_proj["Wachstum"] = (df_proj["Wachstum"] * 100).round(1).astype(str) + "%"
            df_proj["FCF"] = df_proj["FCF"].apply(lambda x: fmt_big(x, d["currency"]))
            df_proj["Barwert"] = df_proj["Barwert"].apply(lambda x: fmt_big(x, d["currency"]))
            st.dataframe(df_proj, hide_index=True, use_container_width=True)
            if dcf["tv_share_of_ev"] and dcf["tv_share_of_ev"] > 0.75:
                st.warning("⚠️ Über 75% des Werts im Terminal Value — hohe Modell-Sensitivität.")
        else:
            st.error("DCF nicht berechenbar (negativer/fehlender FCF oder WACC ≤ Terminal Growth).")

        st.divider()
        st.subheader("Reverse DCF — was preist der Markt ein?")
        if rev_g is not None:
            st.metric("Impliziertes jährliches Wachstum", fmt(rev_g * 100, "%", dec=1))
            hg = (d["growth"] or 0) * 100
            st.caption(
                f"Vergleich: aktueller Wachstums-Schätzer ≈ {hg:.1f}%. "
                "Liegt das Implizite weit darüber, sind die Erwartungen aggressiv.")
        else:
            st.info("Reverse DCF außerhalb plausibler Range (−30%…+80%) oder Daten fehlen.")

    with tab3:
        st.subheader("Downside Protection & Value Creation")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Net Debt / EBITDA", fmt(risk["net_debt_ebitda"], "x", dec=2))
        r2.metric("Interest Coverage", fmt(risk["interest_coverage"], "x", dec=1))
        r3.metric("ROIC",
                  fmt(risk["roic"] * 100 if risk["roic"] is not None else None, "%", dec=1))
        r4.metric("ROIC − WACC",
                  fmt(risk["spread"] * 100 if risk["spread"] is not None else None, "pp", dec=1))
        if risk["spread"] is not None:
            if risk["spread"] > 0:
                st.success(
                    f"✅ ROIC > WACC um {risk['spread']*100:.1f}pp — Wachstum schafft Shareholder Value.")
            else:
                st.error(
                    f"❌ ROIC < WACC um {abs(risk['spread'])*100:.1f}pp — Kapital wird vernichtet.")
        if risk["flags"]:
            st.error("**Rote Flaggen:**")
            for flag in risk["flags"]:
                st.markdown(f"- 🚩 {flag}")
        else:
            st.success("Keine akuten Bilanz-/Solvenz-Flaggen.")

        if norm:
            st.divider()
            st.subheader("🔁 Zyklus-Adjuster (normalisierte Earnings)")
            n1, n2, n3 = st.columns(3)
            n1.metric("Optisches P/E", fmt(mult["P/E"], "x", dec=1))
            n2.metric("Normalisiertes P/E", fmt(norm["norm_pe"], "x", dec=1))
            n3.metric(f"Ø Nettomarge ({norm['years']}J)",
                      fmt(norm["avg_margin"] * 100, "%", dec=1))
            st.caption("Zykliker sind bei Peak-Earnings optisch billig. "
                       "Normalisiertes P/E glättet das über den Zyklus.")

    with tab4:
        st.subheader("Sensitivitätsmatrix — Fair Value bei WACC × Terminal Growth")
        if sens is not None and not sens.isna().all().all():
            styled = sens.style.format(
                lambda x: fmt(x, dec=2)).background_gradient(cmap="RdYlGn", axis=None)
            st.dataframe(styled, use_container_width=True)
            flat = sens.values.flatten()
            flat = flat[~np.isnan(flat)]
            if len(flat) and d["price"]:
                bear = float(np.min(flat))
                base = float(np.median(flat))
                bull = float(np.max(flat))
                s1, s2, s3 = st.columns(3)
                s1.metric("🐻 Bear", fmt(bear, dec=2),
                           delta=f"{(bear/d['price']-1)*100:+.0f}%")
                s2.metric("⚖️ Base", fmt(base, dec=2),
                           delta=f"{(base/d['price']-1)*100:+.0f}%")
                s3.metric("🐂 Bull", fmt(bull, dec=2),
                           delta=f"{(bull/d['price']-1)*100:+.0f}%")
            st.caption("±1pp WACC, ±0,5pp Terminal Growth. Zeigt Robustheit des DCF-Werts.")
        else:
            st.info("Sensitivität nicht berechenbar (DCF nicht verfügbar).")

    with tab5:
        st.subheader("Historisches Benchmarking (≈5J Eigen-Range)")
        if hist and any(hist.values()):
            rows = []
            cur = {"P/E": mult["P/E"], "P/S": mult["EV/Sales"], "P/B": mult["P/B"]}
            for k, stat in hist.items():
                if not stat:
                    continue
                pc = percentile_of(cur.get(k), stat)
                rows.append({
                    "Multiple": k,
                    "Aktuell": fmt(cur.get(k), dec=1),
                    "Min": fmt(stat["min"], dec=1),
                    "Median": fmt(stat["median"], dec=1),
                    "Max": fmt(stat["max"], dec=1),
                    "Perzentil heute": fmt(pc * 100, "%", dec=0) if pc is not None else "—",
                    "Lage": ("untersten Quartil ✅" if pc is not None and pc <= 0.25
                             else "oberstes Quartil ⚠️" if pc is not None and pc >= 0.75
                             else "Mitte"),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("Undervalued-Verdict auf Multiples-Basis nur im untersten Quartil "
                       "der eigenen Historie.")
        else:
            st.info("Historische Multiples nicht verfügbar (zu wenig yfinance-Historie).")

        st.divider()
        st.subheader("🏦 Investment Banking Summary")
        up_txt = (f"{dcf['upside']*100:+.0f}% zum DCF-Fair-Value"
                  if dcf and dcf.get("upside") is not None else "kein belastbarer DCF")
        pe_txt = f"{mult['P/E']:.0f}x P/E" if mult["P/E"] else "kein P/E (Verlust)"
        spread_txt = (f"ROIC−WACC {risk['spread']*100:+.1f}pp"
                      if risk["spread"] is not None else "ROIC n/a")
        rev_txt = (f"Markt preist ~{rev_g*100:.0f}% Wachstum ein"
                   if rev_g is not None else "Reverse-DCF n/a")
        flag_txt = f"{len(risk['flags'])} rote Flagge(n)" if risk["flags"] else "saubere Bilanz"

        st.markdown(f"""
**{d['name']} ({d['ticker']})** handelt bei **{pe_txt}**, {up_txt}.
{rev_txt}. Kapitalrendite: {spread_txt}. Bilanz: {flag_txt}.

**Verdict: {verdict['color']} {verdict['verdict']}** — Konvergenz-Score {verdict['norm_score']:+.2f}.
""")
        with st.expander("Volle Begründungs-Kette"):
            for r in verdict["reasons"]:
                st.markdown(f"- {r}")
        st.caption("⚠️ Screening-Modell — keine Anlageberatung.")

    # ── Peer Benchmark ──────────────────────────────────────────────────────
    st.divider()
    st.markdown(
        "<h3 style='margin-bottom:4px'>🏆 Market Segment — Peer Benchmark</h3>"
        "<p style='color:#6b7280;font-size:13px;margin-top:0'>Automatisch erkannte "
        "Wettbewerber im selben Marktsegment</p>",
        unsafe_allow_html=True)

    auto_peers = get_auto_peers(d["ticker"], d["industry"])
    benchmark_etfs = get_benchmark_etfs(d["ticker"], d.get("sector", ""))

    # Reset peer input whenever the main ticker changes
    if st.session_state.get("_peer_ticker") != d["ticker"]:
        st.session_state["peer_edit"] = ", ".join(auto_peers)
        st.session_state["_peer_ticker"] = d["ticker"]

    peer_input = st.text_input(
        "Peers anpassen (kommagetrennt):",
        key="peer_edit",
        placeholder="z.B. AMD, INTC, AVGO")
    custom_peers = [p.strip().upper() for p in peer_input.split(",") if p.strip()][:4]

    if not custom_peers:
        st.info("Keine Peers erkannt. Gib Ticker manuell ein.")
    else:
        peer_chart_period = st.radio(
            "Chart-Zeitraum:", ["3M", "6M", "1y", "3y"], index=2,
            horizontal=True, key="peer_period_radio",
            label_visibility="collapsed")
        period_map = {"3M": "3mo", "6M": "6mo", "1y": "1y", "3y": "3y"}
        yf_period = period_map[peer_chart_period]

        st.markdown(
            f"<div style='font-size:11px;color:#6b7280;margin-bottom:6px'>"
            f"Zeitraum: <b>{peer_chart_period}</b> &nbsp;·&nbsp; "
            f"ETF-Benchmarks: <b>{' · '.join(benchmark_etfs)}</b> (gestrichelt)</div>",
            unsafe_allow_html=True)

        col_chart, col_sep, col_info = st.columns([5, 0.1, 2])
        with col_chart:
            render_peer_perf_chart(
                d["ticker"], custom_peers,
                period=yf_period, etfs=benchmark_etfs)

        with col_info:
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            # Stocks
            for tk in [d["ticker"]] + custom_peers:
                ph = fetch_price_history(tk, yf_period)
                if ph.empty:
                    continue
                ret = (ph["Close"].iloc[-1] / ph["Close"].iloc[0] - 1) * 100
                c = "#10b981" if ret >= 0 else "#ef4444"
                arrow = "▲" if ret >= 0 else "▼"
                bold = "font-weight:800;" if tk == d["ticker"] else ""
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'align-items:center;padding:5px 0;border-bottom:1px solid '
                    f'rgba(128,128,128,0.08);{bold}">'
                    f'<span style="font-size:13px">{tk}</span>'
                    f'<span style="color:{c};font-size:13px;font-weight:600">'
                    f'{arrow} {abs(ret):.1f}%</span></div>',
                    unsafe_allow_html=True)
            # ETF separator + rows
            st.markdown(
                '<div style="font-size:10px;font-weight:700;letter-spacing:1px;'
                'text-transform:uppercase;color:#64748b;margin:10px 0 4px">'
                'ETF-Benchmarks</div>',
                unsafe_allow_html=True)
            for etf in benchmark_etfs:
                ph = fetch_price_history(etf, yf_period)
                if ph.empty:
                    continue
                ret = (ph["Close"].iloc[-1] / ph["Close"].iloc[0] - 1) * 100
                c = "#10b981" if ret >= 0 else "#ef4444"
                arrow = "▲" if ret >= 0 else "▼"
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'align-items:center;padding:5px 0;border-bottom:1px solid '
                    f'rgba(128,128,128,0.06);opacity:0.75">'
                    f'<span style="font-size:12px;color:#94a3b8">{etf}</span>'
                    f'<span style="color:{c};font-size:12px">'
                    f'{arrow} {abs(ret):.1f}%</span></div>',
                    unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        with st.spinner("Lade Peer-Kennzahlen…"):
            render_peer_table(d["ticker"], custom_peers, rf, erp, g_high, years, g_term)


# ===========================================================================
# PAGE 2: PEER COMPARISON
# ===========================================================================
elif page == "⚖️ Peer Comparison":
    st.title("⚖️ Peer Comparison — Head-to-Head")

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        t1 = ticker_input("Ticker / Name 1", default="NVDA", key="p2_t1")
    with col_t2:
        t2 = ticker_input("Ticker / Name 2", default="AMD", key="p2_t2")

    if not t1 or not t2:
        st.info("Bitte beide Ticker eingeben.")
        st.stop()

    err1 = err2 = None
    d1 = d2 = None
    with st.spinner(f"Lade {t1} & {t2}…"):
        try:
            d1 = fetch_data(t1)
        except Exception as e:
            err1 = str(e)
        try:
            d2 = fetch_data(t2)
        except Exception as e:
            err2 = str(e)

    if err1:
        st.error(f"❌ {t1}: {err1}")
    if err2:
        st.error(f"❌ {t2}: {err2}")
    if d1 is None or d2 is None:
        st.stop()

    wacc1 = compute_wacc(d1, rf, erp)["wacc"]
    wacc2 = compute_wacc(d2, rf, erp)["wacc"]
    mult1 = compute_multiples(d1)
    mult2 = compute_multiples(d2)
    dcf1 = run_dcf(d1, wacc1, g_high, years, g_term)
    dcf2 = run_dcf(d2, wacc2, g_high, years, g_term)
    risk1 = risk_metrics(d1, wacc1)
    risk2 = risk_metrics(d2, wacc2)

    # Quick header
    h1, h2 = st.columns(2)
    with h1:
        st.subheader(f"{d1['name']}  ({t1})")
        st.caption(f"{d1['sector']} · {d1['industry']}")
    with h2:
        st.subheader(f"{d2['name']}  ({t2})")
        st.caption(f"{d2['sector']} · {d2['industry']}")

    st.divider()

    # Relative performance chart
    st.subheader("📈 Relative Performance (normiert auf Start = 100)")
    render_peer_chart(t1, t2, peer_period)

    st.divider()
    st.subheader("📊 Head-to-Head Kennzahlen-Matrix")
    st.caption("✅ = besserer Wert im direkten Vergleich")

    def w_cell(v1, v2, lower_better=True, suffix="x", dec=1):
        s1 = fmt(v1, suffix, dec=dec)
        s2 = fmt(v2, suffix, dec=dec)
        if v1 is None or v2 is None:
            return s1, s2
        better1 = (v1 < v2) if lower_better else (v1 > v2)
        better2 = not better1
        return (f"**{s1} ✅**" if better1 else s1,
                f"**{s2} ✅**" if better2 else s2)

    def build_section(title, rows):
        st.markdown(f"**{title}**")
        df = pd.DataFrame(rows, columns=["Kennzahl", t1, t2])
        st.dataframe(df, hide_index=True, use_container_width=True)

    # --- Basics ---
    basics = []
    v1, v2 = fmt(d1["price"], f" {d1['currency']}", dec=2), fmt(d2["price"], f" {d2['currency']}", dec=2)
    basics.append(["Kurs", v1, v2])
    basics.append(["Market Cap", fmt_big(d1["mcap"], d1["currency"]),
                   fmt_big(d2["mcap"], d2["currency"])])
    basics.append(["EV", fmt_big(d1["ev"], d1["currency"]),
                   fmt_big(d2["ev"], d2["currency"])])
    c1v, c2v = w_cell(wacc1*100, wacc2*100, lower_better=True, suffix="%", dec=2)
    basics.append(["WACC", c1v, c2v])
    c1v, c2v = w_cell(d1["beta"], d2["beta"], lower_better=True, suffix="", dec=2)
    basics.append(["Beta", c1v, c2v])
    build_section("📌 Basics", basics)

    # --- Multiples ---
    multiples = []
    for label, k, lb in [("P/E", "P/E", True), ("EV/EBITDA", "EV/EBITDA", True),
                          ("EV/Sales", "EV/Sales", True), ("PEG", "PEG", True),
                          ("P/B", "P/B", True), ("P/FCF", "P/FCF", True)]:
        c1v, c2v = w_cell(mult1[k], mult2[k], lower_better=lb, suffix="x", dec=1)
        multiples.append([label, c1v, c2v])
    build_section("📐 Bewertungs-Multiples", multiples)

    # --- Intrinsic Value ---
    intrinsic = []
    fv1 = dcf1["fair_value"] if dcf1 else None
    fv2 = dcf2["fair_value"] if dcf2 else None
    up1 = dcf1["upside"] * 100 if dcf1 and dcf1.get("upside") is not None else None
    up2 = dcf2["upside"] * 100 if dcf2 and dcf2.get("upside") is not None else None
    c1v = fmt(fv1, f" {d1['currency']}", dec=2)
    c2v = fmt(fv2, f" {d2['currency']}", dec=2)
    intrinsic.append(["DCF Fair Value", c1v, c2v])
    c1v, c2v = w_cell(up1, up2, lower_better=False, suffix="%", dec=1)
    intrinsic.append(["DCF Upside", c1v, c2v])
    build_section("💰 Intrinsic Value (DCF)", intrinsic)

    # --- Quality & Risk ---
    quality = []
    roic1 = risk1["roic"] * 100 if risk1["roic"] is not None else None
    roic2 = risk2["roic"] * 100 if risk2["roic"] is not None else None
    sp1 = risk1["spread"] * 100 if risk1["spread"] is not None else None
    sp2 = risk2["spread"] * 100 if risk2["spread"] is not None else None
    dy1 = d1["div_yield"] * 100 if d1["div_yield"] else None
    dy2 = d2["div_yield"] * 100 if d2["div_yield"] else None

    for label, v1, v2, lb, suf, dec in [
        ("ROIC", roic1, roic2, False, "%", 1),
        ("ROIC−WACC Spread", sp1, sp2, False, "pp", 1),
        ("Net Debt/EBITDA", risk1["net_debt_ebitda"], risk2["net_debt_ebitda"], True, "x", 2),
        ("Interest Coverage", risk1["interest_coverage"], risk2["interest_coverage"], False, "x", 1),
        ("Dividendenrendite", dy1, dy2, False, "%", 2),
    ]:
        c1v, c2v = w_cell(v1, v2, lower_better=lb, suffix=suf, dec=dec)
        quality.append([label, c1v, c2v])
    build_section("🛡️ Qualität & Risiko", quality)

    # Risk flags
    st.divider()
    st.subheader("🚩 Risiko-Flaggen")
    rf1c, rf2c = st.columns(2)
    with rf1c:
        st.markdown(f"**{t1}**")
        if risk1["flags"]:
            for flag in risk1["flags"]:
                st.error(f"🚩 {flag}")
        else:
            st.success("Keine roten Flaggen")
    with rf2c:
        st.markdown(f"**{t2}**")
        if risk2["flags"]:
            for flag in risk2["flags"]:
                st.error(f"🚩 {flag}")
        else:
            st.success("Keine roten Flaggen")


# ===========================================================================
# PAGE 3: KPI EDUCATION HUB
# ===========================================================================
elif page == "📚 KPI Education Hub":
    st.title("📚 KPI Education Hub")
    st.caption("Das Methodik-Lexikon — wie das Terminal denkt und warum.")

    KPIS = {
        "📐 Bewertungs-Multiples": [
            {
                "name": "P/E Ratio (Kurs-Gewinn-Verhältnis)",
                "emoji": "📊",
                "what": "Misst, wie viel Investoren pro Euro Nettogewinn zahlen. "
                        "P/E = Marktkapitalisierung ÷ Nettogewinn. "
                        "Das meistgenannte Multiple der Finanzwelt.",
                "limits": [
                    "**Genial** bei stabilen, reifen Unternehmen (Konsumgüter, Versorger) mit vorhersehbaren Gewinnen.",
                    "**Nutzlos** bei Verlustfirmen — negativer Nenner macht das Multiple bedeutungslos.",
                    "**Gefährlich bei Zyklikern**: In Boom-Phasen sehen Gewinne exzellent aus, das P/E wirkt billig — obwohl die Peak-Earnings-Falle zuschnappt.",
                    "**Blind für Schulden**: Ein hochverschuldetes und ein schuldenfreies Unternehmen können identisches P/E haben.",
                ],
                "benchmark": "**< 15x** = historisch günstig (S&P 500 Ø ≈ 17x langfristig). "
                             "**< 10x** = Deep Value. Wachstumsaktien: P/E allein unzureichend → PEG verwenden.",
            },
            {
                "name": "EV/EBITDA",
                "emoji": "🏭",
                "what": "Enterprise Value ÷ EBITDA. Misst den Gesamtunternehmenswert relativ zum "
                        "operativen Cash-Earning-Potenzial — kapitalstrukturneutral, da EV "
                        "Schulden und Cash bereits enthält.",
                "limits": [
                    "**Genial für Kapitalstrukturvergleiche**: Unternehmen mit unterschiedlicher Verschuldung vergleichbar.",
                    "**Genial für M&A**: Akquisiteure zahlen EV, nicht Marktkapitalisierung.",
                    "**Schwäche**: Wenn Capex hoch ist, überschätzt EBITDA die echte Ertragskraft — FCF-basierte Multiples ehrlicher.",
                    "**Stock-Based Compensation Blindspot**: EBITDA ignoriert SBC, die echter Aufwand für Aktionäre ist.",
                ],
                "benchmark": "**< 10x** = attraktiv für reife Industrien. **< 6x** = potenzielles Deep Value. "
                             "Wachstums-Tech: 15–25x normal. Stets Sektor-Benchmark heranziehen.",
            },
            {
                "name": "EV/Sales (EV/Revenue)",
                "emoji": "📈",
                "what": "Enterprise Value ÷ Umsatz. Das 'KGV für unprofitable Firmen' — "
                        "bewertet den Topline-Wert unabhängig von Profitabilität.",
                "limits": [
                    "**Genial** bei Verlustfirmen oder Unternehmen in der Investitionsphase, wo P/E und EV/EBITDA versagen.",
                    "**Sanity-Check**: EV/Sales von 20x erfordert massive Margenexpansion zur Rechtfertigung.",
                    "**Gefährlich allein betrachtet**: Ignoriert Profitabilität komplett.",
                    "**Branchenabhängig**: SaaS mit 80% Margen rechtfertigt 8–15x. Handel mit 2% Marge max. 0,3x.",
                ],
                "benchmark": "**< 1x** = Substanzperle-Kandidat. **1–3x** = fair für Industrieunternehmen. "
                             "**> 10x** = Wachstumsprämie die Margenexpansion zwingend erfordert.",
            },
            {
                "name": "PEG Ratio",
                "emoji": "⚡",
                "what": "PEG = P/E ÷ Gewinnwachstum (%). Verbindet Bewertung mit Wachstum. "
                        "Peter Lynch's Lieblingsformel: Ein P/E von 30x bei 30% Wachstum = PEG 1,0 "
                        "— gleich fair bewertet wie P/E 15x bei 15% Wachstum.",
                "limits": [
                    "**Genial zum Wachstumsvergleich**: Enttarnt, ob ein hohes P/E durch Wachstum gerechtfertigt ist.",
                    "**Screening-Filter**: PEG < 1 signalisiert, dass der Markt das Wachstumspotenzial unterschätzt.",
                    "**Garbage-Wachstum-Annahmen**: PEG mit unrealistischen Konsensschätzungen ist wertlos.",
                    "**Nutzlos bei Value Stocks ohne Wachstum**: Eine Tabakfirma mit 2% Wachstum braucht kein PEG.",
                ],
                "benchmark": "**PEG < 1** = unterbewertet relativ zum Wachstum (Lynch-Regel). "
                             "**PEG 1–2** = fair. **PEG > 2** = Wachstum voll eingepreist.",
            },
            {
                "name": "P/B Ratio (Kurs-Buchwert-Verhältnis)",
                "emoji": "🏦",
                "what": "Kurs ÷ Buchwert je Aktie (= bilanzielles Eigenkapital je Aktie). "
                        "Misst die Marktprämie über den bilanzierten Substanzwert.",
                "limits": [
                    "**Genial für Banken & Versicherungen**: Das KGV versagt hier, P/B ist die Leit-Kennzahl.",
                    "**Nutzlos für Asset-Light-Unternehmen**: Patente, Marken, Netzwerkeffekte tauchen im Buchwert kaum auf.",
                    "**Goodwill-Falle**: Nach Übernahmen kann ein aufgeblähter Buchwert täuschen.",
                    "**Zykliker-Check**: P/B unter Buchwert bei Zyklikern bedeutet oft, dass Assets im Abschwung wertlos sind.",
                ],
                "benchmark": "**< 1x** = unter Buchwert — klassisches Einstiegssignal für Financials. "
                             "**1–2x** = faire Substanzbewertung. **> 5x** = Asset-Light-Prämie oder Überbewertung.",
            },
            {
                "name": "P/FCF (Kurs-Free-Cashflow-Verhältnis)",
                "emoji": "💵",
                "what": "Marktkapitalisierung ÷ Free Cash Flow. FCF = Operating Cash Flow − Capex. "
                        "Das echte Geld, das für Dividenden, Buybacks oder Schuldenabbau verfügbar ist.",
                "limits": [
                    "**Wahrheitsprüfer**: Gewinne lassen sich durch Buchhaltungswahlrechte manipulieren — Cashflows weniger.",
                    "**Capex-Verschleierungs-Detektor**: Niedriges P/E + hohes P/FCF = hoher Capex frisst Gewinne.",
                    "**Nutzlos in Investitionsphasen**: Wachstumsunternehmen mit negativem FCF haben kein aussagekräftiges Ratio.",
                    "**Working-Capital-Rauschen**: Einmaliger Lageraufbau täuscht über nachhaltige FCF-Kraft.",
                ],
                "benchmark": "**< 15x** = attraktiv. **< 10x** = Deep Value FCF-Basis. "
                             "**> 40x** = massives Wachstum oder Überbewertung eingepreist.",
            },
        ],
        "🏗️ Kapitalkosten & Kapitalrendite": [
            {
                "name": "WACC (Weighted Average Cost of Capital)",
                "emoji": "⚖️",
                "what": "Gewichteter Kapitalkostensatz = die Mindestrendite, die ein Unternehmen "
                        "für seine Kapitalgeber erwirtschaften muss. "
                        "WACC = (E/V)×ke + (D/V)×kd×(1−t). Hürde für ROIC.",
                "limits": [
                    "**Der kritischste DCF-Parameter**: ±1pp WACC verschiebt Fair Value um 20–40%.",
                    "**CAPM-Schwäche**: Beta misst historische Volatilität, nicht fundamentales Risiko.",
                    "**Zirkelschluss**: WACC hängt vom Marktwert ab, den man via DCF erst ermitteln will.",
                    "**Niedrigzins-Verzerrung**: Historisch niedrige WACC-Werte (2019–2021) haben strukturelle Überbewertungen erzeugt.",
                ],
                "benchmark": "**6–8%** = Large Cap Industrie. **8–12%** = erhöhtes Risiko / Small Cap. "
                             "**> 12%** = hohes operatives oder finanzielles Risiko. Floor-Regel: WACC ≥ rf + 1%.",
            },
            {
                "name": "ROIC (Return on Invested Capital)",
                "emoji": "🎯",
                "what": "ROIC = NOPAT ÷ Invested Capital. NOPAT = EBIT × (1 − Steuersatz). "
                        "Misst, wie effizient das eingesetzte Kapital verzinst wird. "
                        "Die wichtigste Qualitätskennzahl überhaupt.",
                "limits": [
                    "**Wertschöpfungs-Detektor**: ROIC > WACC = Wert wird geschaffen. ROIC < WACC = Kapital wird vernichtet.",
                    "**Moat-Proxy**: Nachhaltig hoher ROIC signalisiert strukturellen Wettbewerbsvorteil (Pricing Power, Netzwerkeffekte).",
                    "**Goodwill-Verzerrung**: Übernahmen erhöhen Invested Capital → drücken ROIC nach unten.",
                    "**Kurzfristig manipulierbar**: Unterinvestition erhöht ROIC temporär, zerstört langfristig Wettbewerbsfähigkeit.",
                ],
                "benchmark": "**ROIC > WACC** = Mindestanforderung. **> 15%** = exzellent. "
                             "**> 25%** = Moat-Qualität (Amazon, Visa, MSFT-Level). "
                             "**ROIC−WACC Spread > 5pp** = unsere Qualitäts-Hürde.",
            },
        ],
        "🛡️ Bilanz & Solvenz": [
            {
                "name": "Net Debt / EBITDA",
                "emoji": "🏋️",
                "what": "Nettoverschuldung (Schulden − Cash) ÷ EBITDA. Wie viele Jahre bei "
                        "konstantem EBITDA würde das Unternehmen brauchen, um netto schuldenfrei zu werden.",
                "limits": [
                    "**Kreditrisiko-Schnelltest**: Ratingagenturen verwenden dieses Multiple als primären Verschuldungsindikator.",
                    "**> 4x ist rote Flagge**: Refinanzierungsrisiko und mögliche Covenant-Verletzungen.",
                    "**Sektorabhängig**: Utilities können 5–7x tragen. Zykliker sollten < 2x bleiben.",
                    "**EBITDA überschätzt Schuldentilgungskapazität** wenn Capex-Bedarf hoch ist.",
                ],
                "benchmark": "**< 1x** = Festung. **1–2x** = solide. **2–4x** = akzeptabel je nach Sektor. "
                             "**> 4x** = rote Flagge in unserem System.",
            },
            {
                "name": "Interest Coverage Ratio",
                "emoji": "🛡️",
                "what": "EBIT ÷ Zinsaufwand. Wie oft das operative Ergebnis den Zinsaufwand deckt. "
                        "Je höher, desto sicherer der Schuldendienst.",
                "limits": [
                    "**Solvenz-Frühwarnsystem**: Rückgang unter 2x ist oft Vorbote von Kreditproblemen.",
                    "**EBIT ist konservativer als EBITDA**: Manche verwenden EBITDA-Coverage — EBIT ist ehrlicher.",
                    "**Zinsrisiko**: Variable Schulden lassen Coverage schnell einbrechen bei Zinsanstieg.",
                    "**Nicht für Banken**: Deren Geschäftsmodell basiert auf Zinsmargen — Kennzahl strukturell unpassend.",
                ],
                "benchmark": "**> 5x** = komfortabel. **3–5x** = solide. **< 3x** = rote Flagge. "
                             "**< 1,5x** = akute Insolvenzgefahr.",
            },
        ],
        "🔬 Fortgeschrittene Methoden": [
            {
                "name": "DCF (Discounted Cash Flow)",
                "emoji": "💰",
                "what": "Berechnet den Barwert aller zukünftigen Free Cash Flows + Terminal Value, "
                        "diskontiert mit WACC. Einziger Ansatz, der intrinsischen Wert direkt misst "
                        "statt über Marktpreise zu relativieren.",
                "limits": [
                    "**Anker gegen Markt-Hysterie**: Verhindert, dass man sich nur auf Multiples verlässt — die selbst falsch gepreist sein können.",
                    "**Garbage-in, garbage-out**: Qualität hängt komplett von WACC, Wachstum und Base-FCF ab.",
                    "**Terminal Value Dominanz**: 60–80% des Werts stecken oft im Terminal Value — einer einzigen Zahl über ferne Zukunft.",
                    "**Kein Market Timing**: DCF zeigt ob etwas fair bewertet ist — nicht wann der Markt das erkennt.",
                ],
                "benchmark": "**Upside > 20%** = Kaufzone (Margin of Safety). **Upside < −20%** = Verkaufssignal. "
                             "Stets mit Sensitivitätsmatrix validieren — Bear/Base/Bull-Range beachten.",
            },
            {
                "name": "Reverse DCF",
                "emoji": "🔄",
                "what": "Dreht die DCF-Logik um: Welches Wachstum ist beim aktuellen Kurs bereits eingepreist? "
                        "Kurs → impliziertes Wachstum. Dekonstruiert Markterwartungen.",
                "limits": [
                    "**Erwartungs-Dekonstruktion**: Statt 'Ist NVDA teuer?' fragen wir 'Was muss NVDA liefern?'",
                    "**Reality-Check**: > 25% p.a. über 10 Jahre nachhaltig? Historisch schaffen das < 5% aller Firmen.",
                    "**WACC-abhängig**: Annahmen beeinflussen impliziertes Wachstum stark.",
                    "**Kein Timing-Signal**: Zeigt Erwartungen — nicht wann der Markt sie korrigiert.",
                ],
                "benchmark": "**Impliziertes Wachstum < Consensus** = Markt ist konservativ → potenzielle Upside. "
                             "**> 25%** = aggressive Erwartungen eingepreist → Enttäuschungsrisiko hoch.",
            },
            {
                "name": "Normalisiertes P/E (Zyklus-Adjuster)",
                "emoji": "🔁",
                "what": "Ersetzt aktuellen Gewinn durch Ø-Gewinn über mehrere Jahre (via Ø-Nettomarge × "
                        "aktueller Umsatz). Schützt vor der Peak-Earnings-Falle bei Zyklikern. "
                        "Ähnlich Shillers CAPE — aber auf Einzeltitel-Ebene.",
                "limits": [
                    "**Zykliker-Pflicht**: Öl, Stahl, Halbleiter — in Boom-Phasen ist optisches P/E oft täuschend niedrig.",
                    "**Shiller-Logik**: Langfristige Normalisierung glättet konjunkturelle Schwankungen.",
                    "**Strukturbruch-Risiko**: Hat sich das Geschäftsmodell fundamental verändert, ist der Ø-Gewinn nicht mehr repräsentativ.",
                    "**Datenlimit**: yfinance liefert nur ≈4 Jahre — ideal wären 7–10 Jahre.",
                ],
                "benchmark": "**Norm. P/E < 15x** bei Zyklikern = attraktiv. "
                             "**Norm. P/E > 2× optisches P/E** = Vorsicht, Peak-Earnings-Falle.",
            },
        ],
    }

    for section, kpis in KPIS.items():
        st.subheader(section)
        for kpi in kpis:
            with st.expander(f"{kpi['emoji']}  {kpi['name']}"):
                st.markdown("**📌 Was sagt die KPI aus?**")
                st.markdown(kpi["what"])
                st.divider()
                st.markdown("**⚡ Aussagekraft & Limitationen:**")
                for lim in kpi["limits"]:
                    st.markdown(f"- {lim}")
                st.divider()
                st.markdown("**🎯 Unser Benchmark:**")
                st.info(kpi["benchmark"])
        st.divider()
