"""Paper trading: pretend portfolios, tracked honestly. Nothing here ever places a real order.

Every run (every trading day, once the app runs daily) the app logs the portfolio it would hold: the model's top
picks, and the growth portfolio. This module turns those logs into a track record:

  * each portfolio is "bought" at the close ENTRY_DELAY trading days after its signal date, and held until the next
    run's portfolio is bought, so every run is a real sell-and-buy;
  * to stop daily trading eating the returns, two rules decide what is actually traded (see `execute`): a holding
    already close to its target is left alone, and a stock that slips out of the list is kept until it falls well
    down the ranking;
  * trading costs (COST_BPS on everything that changes, plus UK stamp duty on purchases of London shares) come off
    every period;
  * results are compared with two yardsticks over the same days: the S&P 500, and an equal-weight basket of every
    stock the app was following that day (the fair test of "did the picking help?");
  * a closed period is written to data/paper_<name>.csv once and never changed afterwards, so a later data
    correction cannot rewrite history; the period in progress is only marked to market;
  * the verdict and the t-statistic use calendar weeks (days compounded into weeks), because consecutive days of
    one portfolio are not independent observations; no verdict is shown until PAPER_MIN_WEEKS weeks have passed.

The ledger is built from the forecast logs and from prices only, so it can be rebuilt, audited, or compared against
what the logs say at any time. A ledger written by the weekly version keeps working: its rows are never touched and
the daily rows continue from where the last one ended.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import opts

LEDGER_COLS = ["run_date", "entry_date", "exit_date", "ret_gross", "cost", "ret_net", "spx", "basket", "turnover",
               "n_held", "n_unpriced", "cash", "weights", "end_weights"]
LOGS = {"model": "log_stocks.csv", "growth": "log_growth.csv"}


# ---------------------------------------------------------------- reading and writing
def read_ledger(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_COLS)
    try:
        df = pd.read_csv(path, parse_dates=["run_date", "entry_date", "exit_date"])
        return df[LEDGER_COLS].sort_values("run_date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=LEDGER_COLS)


def _write_ledger(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _prep(slog):
    """The weights log as a tidy frame with real dates, or None."""
    if slog is None or len(slog) == 0:
        return None
    df = slog.copy()
    df["run_date"] = pd.to_datetime(df["run_date"])
    df["as_of"] = pd.to_datetime(df["as_of"])
    df["final_w"] = pd.to_numeric(df["final_w"], errors="coerce").fillna(0.0)
    return df


def held_tickers(log_dir):
    """Tickers the latest logged run of each paper portfolio holds. They are downloaded even if the watchlist no longer
    lists them, so the portfolio can still be priced when it is sold."""
    out = []
    for name, fname in LOGS.items():
        p = Path(log_dir) / fname
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, usecols=["run_date", "ticker", "final_w"])
            last = df[df["run_date"] == df["run_date"].max()]
            out += last.loc[pd.to_numeric(last["final_w"], errors="coerce").fillna(0) > 0, "ticker"].astype(str).tolist()
        except Exception:
            continue
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- runs and periods
def pick_weeks(slog, cal, min_gap_days):
    """The runs the ledger trades on: the earliest logged run, then each later one whose data date is at least
    `min_gap_days` after the last kept one (1 = every run, 5 = about one a week). Each has the run date, the data date
    (as_of) and the date the portfolio would actually be bought (or None if that trading day has not happened yet)."""
    df = _prep(slog)
    if df is None:
        return []
    asof = df.groupby("run_date")["as_of"].max().sort_index()
    out, last = [], None
    for run, a in asof.items():
        if last is not None and (a - last).days < min_gap_days:
            continue
        pos = int(cal.searchsorted(a, side="right")) - 1
        e = pos + C.ENTRY_DELAY
        out.append({"run_date": run, "as_of": a, "entry": cal[e] if (pos >= 0 and 0 <= e < len(cal)) else None})
        last = a
    return out


pick_runs = pick_weeks


def _weights(df, run):
    g = df[df["run_date"] == run]
    w = g.groupby("ticker")["final_w"].sum()
    return {t: float(v) for t, v in w.items() if v > 1e-9}


def _universe(df, run):
    return df.loc[df["run_date"] == run, "ticker"].astype(str).unique().tolist()


def _rank(df, run):
    """Ticker -> rank (1 = best) from that run's score (the growth score, or the model's probability)."""
    g = df[df["run_date"] == run]
    col = next((c for c in ("score", "p") if c in g.columns and g[c].notna().any()), None)
    if col is None:
        return {}
    s = pd.to_numeric(g.set_index("ticker")[col], errors="coerce").dropna()
    s = s.groupby(level=0).first().sort_values(ascending=False, kind="mergesort")
    return {str(t): i + 1 for i, t in enumerate(s.index)}


def _ret(px, t, e0, e1):
    if t not in px.columns:
        return None
    a, b = px.at[e0, t], px.at[e1, t]
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        return None
    return float(b / a - 1)


def _is_uk(t):
    return str(t).upper().endswith(".L")


def _stamp(priced, prev_end, stamp_bps):
    """UK stamp duty on what is bought of London-listed shares, as a share of the account."""
    if not stamp_bps or stamp_bps <= 0:
        return 0.0
    return float(sum(max(0.0, w - prev_end.get(t, 0.0)) for t, w in priced.items() if _is_uk(t))) * stamp_bps / 1e4


def execute(target, prev, rank, band=None, buffer=None):
    """What is actually bought, given the target weights from the log and the holdings (`prev`, as shares of the account
    after drifting with prices). Two rules keep a portfolio that is re-ranked every day from trading itself to death:

      1. a holding already within `band` of its target weight is left alone (no trade);
      2. a held stock that has dropped out of the target list is kept while it still ranks within `buffer` x N places
         of the top N, in place of the weakest newcomer, and sold once it falls further.

    The rest of the portfolio is scaled so that the total stays what the target asked for (the rest is cash). With
    nothing held, the target is bought as it stands."""
    band = opts.get("PAPER_TRADE_BAND") if band is None else band
    frac = opts.get("PAPER_HOLD_BUFFER") if buffer is None else buffer
    target = {t: float(w) for t, w in target.items() if w > 1e-9}
    prev = {t: float(w) for t, w in (prev or {}).items() if w > 1e-9}
    if not prev or not target or (band <= 0 and frac <= 0):
        return dict(target)
    n = len(target)
    spare = int(math.ceil(frac * n)) if frac > 0 else 0
    kept = {}
    dropped = []
    for t, p in prev.items():
        tw = target.get(t)
        if tw is not None:
            if band > 0 and abs(tw - p) < band:
                kept[t] = p
        elif spare > 0 and rank.get(t, 10 ** 9) <= n + spare:
            dropped.append(t)
    newcomers = sorted((t for t in target if t not in prev), key=lambda t: (rank.get(t, 10 ** 9), -target[t]))
    dropped = sorted(dropped, key=lambda t: rank.get(t, 10 ** 9))[:len(newcomers)]   # never more kept stocks than there are newcomers to replace
    room = max(0, len(newcomers) - len(dropped))               # each kept stock takes the place of the weakest newcomer
    newcomers = newcomers[:room]
    for t in dropped:
        kept[t] = prev[t]
    free = {t: target[t] for t in target if t in prev and t not in kept}
    free.update({t: target[t] for t in newcomers})
    exposure = sum(target.values())
    held = sum(kept.values())
    if held > exposure > 0:                                      # the market-risk scaler asked for more cash: trim what is kept
        kept = {t: w * exposure / held for t, w in kept.items()}
        held = exposure
    budget = max(0.0, exposure - held)
    tot = sum(free.values())
    out = dict(kept)
    if free and tot > 0:
        for t, w in free.items():
            out[t] = w * budget / tot
    return {t: w for t, w in out.items() if w > 1e-9}


def _period(target, universe, e0, e1, px, spx, prev_end, cost_bps, stamp_bps=None):
    """One holding period. `target` are the weights bought at e0 (after the previous period's drift `prev_end`)."""
    stamp_bps = opts.get("PAPER_STAMP_UK_BPS") if stamp_bps is None else stamp_bps
    rets = {t: _ret(px, t, e0, e1) for t in set(target) | set(universe)}
    priced = {t: w for t, w in target.items() if rets.get(t) is not None}
    unpriced = [t for t in target if rets.get(t) is None]
    gross = float(sum(w * rets[t] for t, w in priced.items()))
    end = {t: w * (1 + rets[t]) / (1 + gross) for t, w in priced.items()}
    turn = float(sum(abs(priced.get(t, 0.0) - prev_end.get(t, 0.0)) for t in set(priced) | set(prev_end)))
    cost = turn * cost_bps / 1e4 + _stamp(priced, prev_end, stamp_bps)
    uni = [rets[t] for t in universe if rets.get(t) is not None]
    s0, s1 = spx.at[e0], spx.at[e1]
    return {"ret_gross": gross, "cost": cost, "ret_net": gross - cost, "turnover": turn,
            "spx": float(s1 / s0 - 1) if (s0 > 0 and np.isfinite(s0) and np.isfinite(s1)) else float("nan"),
            "basket": float(np.mean(uni)) if uni else float("nan"),
            "n_held": int(len(priced)), "n_unpriced": int(len(unpriced)), "cash": float(max(0.0, 1 - sum(priced.values()))),
            "weights": json.dumps({t: round(w, 6) for t, w in priced.items()}),
            "end_weights": json.dumps({t: round(w, 6) for t, w in end.items()})}


def _loads(s):
    try:
        d = json.loads(s) if isinstance(s, str) else {}
        return {str(k): float(v) for k, v in d.items()}
    except Exception:
        return {}


def _drift_w(w, e0, until, px):
    """Holdings `w` (shares of the account, bought at e0) after drifting with prices until `until`."""
    if not w or e0 is None or until <= e0:
        return dict(w or {})
    out = {}
    for t, x in w.items():
        r = _ret(px, t, e0, until)
        out[t] = x * (1 + (r if r is not None else 0.0))
    tot = sum(out.values()) + max(0.0, 1 - sum(w.values()))
    return {t: v / tot for t, v in out.items()} if tot > 0 else dict(w)


def closed_weeks(ledger, df, weeks, px, spx, cost_bps):
    """Append every period that can now be closed (its sell day has happened). Rows already in the ledger are kept as
    they are, and a run that would start before the last row ended (a mid-week re-run from the weekly days) is skipped,
    so periods never overlap. Returns the new ledger."""
    have = set(pd.to_datetime(ledger["run_date"])) if len(ledger) else set()
    rows = [r for _, r in ledger.iterrows()]
    prev_end = _loads(rows[-1]["end_weights"]) if rows else {}
    last_exit = rows[-1]["exit_date"] if rows else None
    new = []
    for k in range(len(weeks) - 1):
        wk, nxt = weeks[k], weeks[k + 1]
        if wk["run_date"] in have:
            continue
        e0, e1 = wk["entry"], nxt["entry"]
        if e0 is None or e1 is None or e0 not in px.index or e1 not in px.index or e1 <= e0:
            break
        if last_exit is not None and e0 < last_exit:
            continue
        run = wk["run_date"]
        bought = execute(_weights(df, run), prev_end, _rank(df, run))
        res = _period(bought, _universe(df, run), e0, e1, px, spx, prev_end, cost_bps)
        new.append({"run_date": run, "entry_date": e0, "exit_date": e1, **res})
        prev_end, last_exit = _loads(res["end_weights"]), e1
    if not new:
        return ledger
    out = pd.concat([ledger, pd.DataFrame(new)[LEDGER_COLS]], ignore_index=True) if len(ledger) else pd.DataFrame(new)[LEDGER_COLS]
    return out.sort_values("run_date").reset_index(drop=True)


def _tail(ledger, df, weeks, px, spx, cost_bps):
    """The runs with no ledger row yet. Normally that is the portfolio held right now (bought, period still open) and
    the newest signal (waiting to be bought at the next close). Returns {"held", "waiting", "last"}."""
    last = px.index.max()
    have = set(pd.to_datetime(ledger["run_date"])) if len(ledger) else set()
    rows = [r for _, r in ledger.iterrows()]
    last_exit = rows[-1]["exit_date"] if rows else None
    base = _loads(rows[-1]["end_weights"]) if rows else {}
    held, waiting = None, None
    for wk in weeks:
        if wk["run_date"] in have:
            continue
        e = wk["entry"]
        if last_exit is not None and e is not None and e < last_exit:
            continue
        run = wk["run_date"]
        target, rank = _weights(df, run), _rank(df, run)
        if e is not None and e <= last:
            prior = base if held is None else _drift_w(held["executed"], held["entry"], e, px)
            held = {"week": wk, "executed": execute(target, prior, rank), "prior": prior, "entry": e, "target": target}
        else:
            prior = base if held is None else _drift_w(held["executed"], held["entry"], last, px)
            waiting = {"week": wk, "target": target, "prior": prior, "preview": execute(target, prior, rank)}
    return {"held": held, "waiting": waiting, "last": last}


def _mark(h, df, px, spx, cost_bps):
    """Mark a held portfolio to market from its purchase day to the latest price day."""
    wk = h["week"]
    last = px.index.max()
    r = _period(h["executed"], _universe(df, wk["run_date"]), h["entry"], last, px, spx, h["prior"], cost_bps)
    return {"run_date": wk["run_date"].strftime("%Y-%m-%d"), "since": h["entry"].strftime("%Y-%m-%d"),
            "through": last.strftime("%Y-%m-%d"), "ret_pct": 100 * r["ret_net"], "spx_pct": 100 * r["spx"],
            "basket_pct": 100 * r["basket"], "n": r["n_held"]}


def open_position(ledger, df, weeks, px, spx, cost_bps):
    """The latest portfolio: waiting to be bought (and then the one before it is still held), or bought and marked to
    market. `mark` is always the portfolio actually held right now, if there is one."""
    if not weeks:
        return None
    wk = weeks[-1]
    target = _weights(df, wk["run_date"])
    out = {"run_date": wk["run_date"].strftime("%Y-%m-%d"), "n": len(target),
           "top": [{"ticker": t, "w": round(w, 4)} for t, w in sorted(target.items(), key=lambda x: -x[1])[:5]]}
    tl = _tail(ledger, df, weeks, px, spx, cost_bps)
    h, w = tl["held"], tl["waiting"]
    if h is not None:
        out["mark"] = _mark(h, df, px, spx, cost_bps)
    if w is not None or h is None:
        out.update({"status": "waiting to be bought", "buy_on": "the next trading day's close"})
    elif h["entry"] == tl["last"]:
        out["status"] = "bought at the latest close"
    else:
        out["status"] = "held"
    return out


# ---------------------------------------------------------------- the next orders
def trades(ledger, df, weeks, px, spx, cost_bps):
    """The orders that turn the holdings into the newest target: tomorrow's orders while the newest signal waits to be
    bought, otherwise the orders just placed. Prices are the latest close, for reference."""
    if not weeks:
        return None
    tl = _tail(ledger, df, weeks, px, spx, cost_bps)
    w, h = tl["waiting"], tl["held"]
    if w is not None:
        prev, tgt, listed, buy_on = w["prior"], w["preview"], w["target"], "the next trading day's close"
    elif h is not None:
        prev, tgt, listed, buy_on = h["prior"], h["executed"], h["target"], "the latest close"
    else:
        return None
    rows = []
    for t in sorted(set(tgt) | set(prev)):
        a, b = prev.get(t, 0.0), tgt.get(t, 0.0)
        d = b - a
        if a <= 1e-9 and b > 1e-9:
            act = "buy"
        elif b <= 1e-9 and a > 1e-9:
            act = "sell"
        elif abs(d) < 1e-6:
            act = "hold"
        else:
            act = "add" if d > 0 else "trim"
        last = px[t].dropna().iloc[-1] if (t in px.columns and px[t].notna().any()) else float("nan")
        rows.append({"ticker": t, "action": act, "from_w": round(a, 4), "to_w": round(b, 4), "change": round(d, 4),
                     "kept": bool(b > 1e-9 and t not in listed), "target_w": round(listed.get(t, 0.0), 4),
                     "px": None if not np.isfinite(last) else round(float(last), 2)})
    order = {"sell": 0, "buy": 1, "trim": 2, "add": 3, "hold": 4}
    rows.sort(key=lambda r: (order[r["action"]], -abs(r["change"])))
    turn = float(sum(abs(r["change"]) for r in rows))
    stamp = _stamp({t: x for t, x in tgt.items()}, prev, opts.get("PAPER_STAMP_UK_BPS"))
    return {"first": not prev, "rows": rows, "turnover": turn, "est_cost_pct": (turn * cost_bps / 1e4 + stamp) * 100,
            "n_buy": sum(r["action"] == "buy" for r in rows), "n_sell": sum(r["action"] == "sell" for r in rows),
            "n_adjust": sum(r["action"] in ("add", "trim") for r in rows),
            "n_hold": sum(r["action"] == "hold" for r in rows), "n_kept": sum(r["kept"] for r in rows),
            "buy_on": buy_on, "as_of": w["week"]["as_of"].strftime("%Y-%m-%d") if w is not None else h["week"]["as_of"].strftime("%Y-%m-%d")}


# ---------------------------------------------------------------- weeks, years and the dashboard view
def _comp(s):
    return float((1 + pd.Series(s, dtype=float).fillna(0.0)).prod() - 1)


def _weekly(r):
    """The closed periods grouped into calendar weeks (by the week the period ended in), compounded."""
    g = r.assign(_wk=r["exit_date"].dt.to_period("W"))
    rows = []
    for wk, x in g.groupby("_wk", sort=True):
        rows.append({"week": wk, "entry": x["entry_date"].min(), "exit": x["exit_date"].max(), "net": _comp(x["ret_net"]),
                     "basket": _comp(x["basket"]), "spx": _comp(x["spx"]), "cost": float(x["cost"].sum()),
                     "turnover": float(x["turnover"].sum()), "n_held": float(x["n_held"].mean()),
                     "cash": float(x["cash"].mean()), "periods": int(len(x))})
    return pd.DataFrame(rows)


def _span_weeks(days):
    """Calendar days -> trading weeks (five or more days over a whole week count as another week)."""
    days = max(int(days), 0)
    return days // 7 + (1 if days % 7 >= 5 else 0)


def _curve(ledger, open_pos, tail=104):
    """Equity curves for the chart: the value at the end of each calendar week, starting from 100."""
    if not len(ledger):
        return []
    r = ledger.sort_values("exit_date").reset_index(drop=True)
    pts = [{"date": r["entry_date"].iloc[0].strftime("%Y-%m-%d"), "paper": 100.0, "basket": 100.0, "spx": 100.0}]
    p = b = s = 100.0
    wk = r["exit_date"].dt.to_period("W")
    for i, x in r.iterrows():
        p *= 1 + x["ret_net"]
        b *= 1 + (0.0 if not np.isfinite(x["basket"]) else x["basket"])
        s *= 1 + (0.0 if not np.isfinite(x["spx"]) else x["spx"])
        if i == len(r) - 1 or wk.iloc[i + 1] != wk.iloc[i]:
            pts.append({"date": x["exit_date"].strftime("%Y-%m-%d"), "paper": round(p, 3), "basket": round(b, 3), "spx": round(s, 3)})
    mk = (open_pos or {}).get("mark")
    if mk and mk.get("since") != mk.get("through"):
        pts.append({"date": mk["through"], "paper": round(p * (1 + mk["ret_pct"] / 100), 3),
                    "basket": round(b * (1 + mk["basket_pct"] / 100), 3),
                    "spx": round(s * (1 + mk["spx_pct"] / 100), 3), "open": True})
    return pts[-tail:]


def _years(r):
    """Return per calendar year (by the year each period ended in). A year the record does not fully cover is partial."""
    out = []
    for y, x in r.groupby(r["exit_date"].dt.year):
        first, last = x["entry_date"].min(), x["exit_date"].max()
        partial = bool(first > pd.Timestamp(year=int(y), month=1, day=10) or last < pd.Timestamp(year=int(y), month=12, day=20))
        out.append({"year": int(y), "paper_pct": 100 * _comp(x["ret_net"]), "basket_pct": 100 * _comp(x["basket"]),
                    "spx_pct": 100 * _comp(x["spx"]), "from": first.strftime("%Y-%m-%d"), "to": last.strftime("%Y-%m-%d"),
                    "partial": partial})
    return out


def _pa(total, days):
    """A total return over `days` calendar days, as a yearly rate."""
    if days <= 0 or total <= -1:
        return None
    return float((1 + total) ** (365.25 / days) - 1)


def annual_view(r, wk, tot, tb, ts, days):
    """The per-year tracker. Numbers are shown as yearly rates only once the record is long enough to mean something;
    before a full year they are an early pace, not a result."""
    min_days = int(opts.get("ANNUAL_MIN_DAYS"))
    lo, hi = float(opts.get("GOAL_ANNUAL_LOW")), float(opts.get("GOAL_ANNUAL_HIGH"))
    ok, full = days >= min_days, days >= 365
    out = {"days": int(days), "years": round(days / 365.25, 2), "ok": bool(ok), "full_year": bool(full),
           "min_days": min_days, "paper_pa_pct": None, "basket_pa_pct": None, "spx_pa_pct": None,
           "vs_basket_pa_pts": None, "vs_spx_pa_pts": None, "cost_drag_pa_pct": None, "vol_pa_pct": None,
           "trailing_12m": None, "years_table": _years(r),
           "goal": {"low": lo, "high": hi, "status": "too early"}}
    if len(wk) >= 8 and float(wk["net"].std(ddof=1)) > 0:
        out["vol_pa_pct"] = 100 * float(wk["net"].std(ddof=1)) * math.sqrt(52)
    if ok:
        pa, bpa, spa = _pa(tot, days), _pa(tb, days), _pa(ts, days)
        if pa is not None:
            out["paper_pa_pct"] = 100 * pa
        if bpa is not None:
            out["basket_pa_pct"] = 100 * bpa
        if spa is not None:
            out["spx_pa_pct"] = 100 * spa
        if pa is not None and bpa is not None:
            out["vs_basket_pa_pts"] = 100 * (pa - bpa)
        if pa is not None and spa is not None:
            out["vs_spx_pa_pts"] = 100 * (pa - spa)
        out["cost_drag_pa_pct"] = 100 * float(r["cost"].sum()) / (days / 365.25)
        if pa is not None:
            v = 100 * pa
            out["goal"]["status"] = ("early: " if not full else "") + ("below" if v < lo else "within" if v <= hi else "above")
    if full:
        end = r["exit_date"].max()
        t = r[r["exit_date"] > end - pd.Timedelta(days=365)]
        out["trailing_12m"] = {"paper_pct": 100 * _comp(t["ret_net"]), "basket_pct": 100 * _comp(t["basket"]),
                               "spx_pct": 100 * _comp(t["spx"]), "from": t["entry_date"].min().strftime("%Y-%m-%d"),
                               "to": end.strftime("%Y-%m-%d")}
    return out


def view(ledger, open_pos, min_weeks):
    n = int(len(ledger))
    out = {"weeks": 0, "periods": n, "weeks_counted": 0, "min_weeks": int(min_weeks), "open": open_pos}
    if n == 0:
        out.update({"curve": [], "recent": [], "verdict": "too early", "total_pct": None, "annual": None})
        return out
    r = ledger.sort_values("exit_date").reset_index(drop=True)
    for c in ("ret_net", "basket", "spx", "cost", "turnover", "cash"):
        r[c] = r[c].astype(float)
    net, bk, sp = r["ret_net"], r["basket"].fillna(0.0), r["spx"].fillna(0.0)
    eq = (1 + net).cumprod()
    tot, tb, ts = float(eq.iloc[-1] - 1), float((1 + bk).prod() - 1), float((1 + sp).prod() - 1)
    start, end = r["entry_date"].iloc[0], r["exit_date"].iloc[-1]
    days = (end - start).days
    weeks = _span_weeks(days)
    wk = _weekly(r)
    nw = int(len(wk))
    ex = wk["net"] - wk["basket"]
    t = None
    if nw >= 8 and float(ex.std(ddof=1)) > 0:
        t = float(ex.mean() / (ex.std(ddof=1) / math.sqrt(nw)))
    dd = float((eq / eq.cummax() - 1).min())
    i_best, i_worst = int(wk["net"].idxmax()), int(wk["net"].idxmin())
    if weeks < min_weeks:
        verdict = "too early"
    elif t is not None and t >= 2 and tot > tb:
        verdict = "positive so far"
    elif t is not None and t <= -2:
        verdict = "negative so far"
    else:
        verdict = "no clear edge"
    out.update({
        "weeks": int(weeks), "weeks_counted": nw,
        "curve": _curve(ledger, open_pos),
        "recent": [{"entry": x["entry"].strftime("%Y-%m-%d"), "exit": x["exit"].strftime("%Y-%m-%d"),
                    "ret_pct": 100 * float(x["net"]), "basket_pct": 100 * float(x["basket"]),
                    "spx_pct": 100 * float(x["spx"]), "n_held": int(round(x["n_held"])),
                    "turnover_pct": 100 * float(x["turnover"]), "days": int(x["periods"])}
                   for _, x in wk.tail(8).iloc[::-1].iterrows()],
        "total_pct": 100 * tot, "basket_total_pct": 100 * tb, "spx_total_pct": 100 * ts,
        "vs_basket_pts": 100 * (tot - tb), "vs_spx_pts": 100 * (tot - ts),
        "weeks_beat_basket": int((wk["net"] > wk["basket"]).sum()), "max_drawdown_pct": 100 * dd,
        "best": {"ret_pct": 100 * float(wk.loc[i_best, "net"]), "exit": wk.loc[i_best, "exit"].strftime("%Y-%m-%d")},
        "worst": {"ret_pct": 100 * float(wk.loc[i_worst, "net"]), "exit": wk.loc[i_worst, "exit"].strftime("%Y-%m-%d")},
        "avg_cash_pct": 100 * float(r["cash"].mean()), "avg_turnover_pct": 100 * float(wk["turnover"].mean()),
        "t": t, "verdict": verdict,
        "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d"),
        "annual": annual_view(r, wk, tot, tb, ts, days),
    })
    return out


def _cadence(weeks):
    """"daily" when the runs the ledger trades on are a few days apart or less, else "weekly"."""
    gaps = [(b["as_of"] - a["as_of"]).days for a, b in zip(weeks[-8:], weeks[-7:])]
    if gaps:
        return "daily" if float(np.median(gaps)) <= 4 else "weekly"
    return "daily" if opts.get("PAPER_MIN_GAP_DAYS") <= 2 else "weekly"


def _notes(v, min_weeks):
    notes = []
    if v["weeks"] < min_weeks:
        notes.append(f"{v['weeks']} of {min_weeks} weeks passed. A handful of weeks cannot tell skill from luck, "
                     "so no verdict is given yet.")
    if v.get("open") and v["open"].get("n_unpriced"):
        notes.append("Some holdings had no price and were treated as cash.")
    return notes


def update(log_dir, slog, close_all, asof, log=print, name="model", label=None):
    """Close any finished periods, mark the open one, and return the dashboard block for this paper portfolio.
    Never raises: a problem here must not stop the run."""
    block = {"name": name, "label": label or name, "available": False, "weeks": 0, "periods": 0,
             "min_weeks": int(opts.get("PAPER_MIN_WEEKS")), "cost_bps": C.COST_BPS,
             "stamp_uk_bps": opts.get("PAPER_STAMP_UK_BPS")}
    try:
        df = _prep(slog)
        if df is None:
            block["reason"] = "No portfolio has been logged yet."
            return block
        px = close_all.copy()
        px.index = pd.DatetimeIndex(px.index).normalize()
        px = px.sort_index()
        spx_t = C.MARKETS["spx"]
        if spx_t not in px.columns:
            block["reason"] = "No S&P 500 prices to compare against."
            return block
        cal = px[spx_t].dropna().index
        spx = px[spx_t].ffill()
        px = px.drop(columns=[spx_t]).ffill(limit=10).reindex(cal)
        spx = spx.reindex(cal)
        path = Path(log_dir) / f"paper_{name}.csv"
        weeks = pick_weeks(df, cal, opts.get("PAPER_MIN_GAP_DAYS"))
        ledger = read_ledger(path)
        grown = closed_weeks(ledger, df, weeks, px, spx, C.COST_BPS)
        if len(grown) != len(ledger):
            _write_ledger(path, grown)
            log(f"Paper portfolio '{name}': {len(grown) - len(ledger)} period(s) closed, {len(grown)} in total.")
        ledger = grown
        op = open_position(ledger, df, weeks, px, spx, C.COST_BPS)
        v = view(ledger, op, block["min_weeks"])
        block.update(v)
        block["available"] = True
        block["trades"] = trades(ledger, df, weeks, px, spx, C.COST_BPS)
        block["cadence"] = _cadence(weeks)
        block["notes"] = _notes(v, block["min_weeks"])
        block["asof"] = pd.Timestamp(asof).strftime("%Y-%m-%d") if asof is not None else None
    except Exception as e:
        log(f"Paper portfolio '{name}' skipped ({type(e).__name__}: {e})")
        block["reason"] = "The paper portfolio could not be updated this time."
    return block
