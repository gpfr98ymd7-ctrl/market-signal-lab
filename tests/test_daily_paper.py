"""Tests for daily paper trading and the per-year tracker: the don't-churn rules, a ledger that chains day after day
(and continues cleanly from a weekly one), UK stamp duty, yearly figures, and statistics that stay honest when runs
are a day apart."""
import math

import numpy as np
import pandas as pd
import pytest

from helpers import fake_company, patched, silent
from marketlab import config as C
from marketlab import opts, paper, synthetic, universe, util
import run_weekly

SPX = C.MARKETS["spx"]
SMALL = dict(MIN_TRAIN_YEARS_MARKET=3, MIN_TRAIN_YEARS_STOCK=2, HEALTH_REFRESH_DAYS=10 ** 6)
PLAIN = dict(PAPER_TRADE_BAND=0.0, PAPER_HOLD_BUFFER=0.0, PAPER_STAMP_UK_BPS=0)     # plain rebalancing, no taxes


def _prices(n=90):
    cal = pd.bdate_range("2026-01-05", periods=n)
    k = np.arange(n)
    return pd.DataFrame({"AAA": 100 * 1.01 ** k, "BBB": np.full(n, 50.0), "CCC": 80 * 0.99 ** k,
                         "DDD": 20 * 1.005 ** k, "BARC.L": 200 * 1.002 ** k, SPX: 4000 * 1.002 ** k}, index=cal)


def _log(cal, runs, scores=None):
    """runs: {signal day position: {ticker: weight}}; scores: optional {position: {ticker: score}}."""
    rows = []
    for pos, w in runs.items():
        for t in ("AAA", "BBB", "CCC", "DDD", "BARC.L"):
            row = {"run_date": cal[pos], "ticker": t, "as_of": cal[pos], "px": 1.0, "final_w": w.get(t, 0.0)}
            if scores is not None:
                row["score"] = scores[pos].get(t, 0.0)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the don't-churn rules
def test_execute_buys_the_target_when_nothing_is_held_or_the_rules_are_off():
    tgt = {"A": 0.6, "B": 0.4}
    assert paper.execute(tgt, {}, {}) == tgt
    assert paper.execute(tgt, {"A": 0.9}, {}, band=0.0, buffer=0.0) == tgt


def test_execute_leaves_a_holding_inside_the_band_alone_and_trades_one_outside_it():
    close = paper.execute({"A": 0.5, "B": 0.5}, {"A": 0.505, "B": 0.495}, {}, band=0.01, buffer=0.0)
    assert close == {"A": 0.505, "B": 0.495}                                                  # nothing to trade
    far = paper.execute({"A": 0.5, "B": 0.5}, {"A": 0.62, "B": 0.38}, {}, band=0.01, buffer=0.0)
    assert math.isclose(far["A"], 0.5) and math.isclose(far["B"], 0.5)                        # both moved to target


def test_execute_keeps_a_stock_that_slipped_a_little_and_sells_one_that_fell_far():
    target = {"A": 0.4, "B": 0.3, "C": 0.3}
    prev = {"A": 0.4, "X": 0.3, "Y": 0.3}                       # X and Y dropped out of the list
    rank = {"A": 1, "B": 2, "C": 3, "X": 4, "Y": 9}             # buffer of ceil(0.5 * 3) = 2 places: X may stay, Y may not
    out = paper.execute(target, prev, rank, band=0.01, buffer=0.5)
    assert set(out) == {"A", "X", "B"}                           # X took the place of the weakest newcomer (C)
    assert math.isclose(out["A"], 0.4) and math.isclose(out["X"], 0.3) and math.isclose(out["B"], 0.3)
    assert "Y" not in out and "C" not in out


def test_execute_never_holds_more_names_than_the_list_or_more_than_the_account():
    rng = np.random.default_rng(1)
    names = [f"S{i}" for i in range(30)]
    for _ in range(300):
        n = int(rng.integers(3, 12))
        order = list(rng.permutation(names))
        rank = {t: i + 1 for i, t in enumerate(order)}
        top = order[:n]                                          # the target list is the top n by rank
        exposure = float(rng.uniform(0.4, 1.0))
        target = dict(zip(top, rng.dirichlet(np.ones(n)) * exposure))
        k = int(rng.integers(0, n + 1))                          # a portfolio built earlier holds up to n names
        held = list(rng.choice(names, k, replace=False))
        prev = dict(zip(held, rng.dirichlet(np.ones(k)) * float(rng.uniform(0.4, 1.0)))) if k else {}
        out = paper.execute(target, prev, rank, band=0.01, buffer=0.5)
        assert sum(out.values()) <= max(exposure, 1e-12) + 1e-9 or not prev    # never more invested than the target asks for
        assert all(v > 0 for v in out.values())
        assert all(t in target for t in out if t not in prev)    # only listed stocks are ever newly bought
        assert len(out) <= n                                     # the number of holdings never grows beyond the list size
        kept_extra = [t for t in out if t not in target]
        assert all(rank[t] <= n + math.ceil(0.5 * n) for t in kept_extra)    # and a stock outside the list is only ever one close to it


def test_a_rank_free_log_still_trades_normally(tmp_path):
    px = _prices()
    log = _log(px.index, {4: {"AAA": 0.5, "BBB": 0.5}, 5: {"AAA": 0.5, "CCC": 0.5}, 6: {"AAA": 0.5, "CCC": 0.5}})
    blk = paper.update(tmp_path, log, px.iloc[:9], px.index[8], log=silent, name="t")
    assert blk["available"] and blk["periods"] >= 1


# ---------------------------------------------------------------- a daily ledger
def test_daily_runs_close_one_period_per_day_and_never_overlap(tmp_path):
    px = _prices()
    cal = px.index
    runs = {p: ({"AAA": 0.5, "DDD": 0.5} if p % 2 == 0 else {"AAA": 0.5, "CCC": 0.5}) for p in range(4, 41)}
    with patched(**PLAIN):
        blk = paper.update(tmp_path, _log(cal, runs), px.iloc[:42], cal[41], log=silent, name="d")
    led = paper.read_ledger(tmp_path / "paper_d.csv")
    assert len(led) == 36 and blk["periods"] == 36 and blk["cadence"] == "daily"
    assert (led["exit_date"].iloc[:-1].values == led["entry_date"].iloc[1:].values).all()     # each period starts where the last ended
    assert (led["entry_date"].diff().dropna() > pd.Timedelta(0)).all()
    assert (led["exit_date"] - led["entry_date"]).max() <= pd.Timedelta(days=3)               # a day, or a weekend
    assert math.isclose(blk["total_pct"], 100 * ((1 + led["ret_net"]).prod() - 1), rel_tol=1e-9)
    assert blk["weeks"] == 7 and 7 <= blk["weeks_counted"] <= 9                               # days are counted as weeks of calendar time
    assert blk["open"]["status"] == "bought at the latest close" and blk["open"]["mark"]["through"] == cal[41].strftime("%Y-%m-%d")


def test_the_first_daily_period_matches_a_hand_calculation(tmp_path):
    px = _prices()
    cal = px.index
    log = _log(cal, {4: {"AAA": 0.5, "BBB": 0.5}, 5: {"AAA": 0.25, "CCC": 0.75}, 6: {"DDD": 1.0}})
    with patched(**PLAIN):
        paper.update(tmp_path, log, px.iloc[:9], cal[8], log=silent, name="d")
    led = paper.read_ledger(tmp_path / "paper_d.csv")
    cost = C.COST_BPS / 1e4
    assert len(led) == 2
    assert math.isclose(led.loc[0, "ret_gross"], 0.5 * 0.01, rel_tol=1e-9)                    # AAA +1% for half the account, bought day 5, sold day 6
    assert math.isclose(led.loc[0, "ret_net"], 0.5 * 0.01 - cost, rel_tol=1e-9)
    wa, wb = 0.5 * 1.01 / 1.005, 0.5 / 1.005
    turn = abs(0.25 - wa) + wb + 0.75
    assert math.isclose(led.loc[1, "turnover"], turn, rel_tol=1e-9)
    assert math.isclose(led.loc[1, "ret_gross"], 0.25 * 0.01 + 0.75 * -0.01, rel_tol=1e-9)


def test_a_weekly_ledger_continues_as_a_daily_one_without_touching_history(tmp_path):
    px = _prices()
    cal = px.index
    weekly = {4: {"AAA": 1.0}, 9: {"BBB": 1.0}, 11: {"CCC": 1.0}, 14: {"AAA": 0.5, "DDD": 0.5}, 19: {"AAA": 1.0}}
    with patched(PAPER_MIN_GAP_DAYS=5, **PLAIN):                                              # the old weekly behaviour
        paper.update(tmp_path, _log(cal, weekly), px.iloc[:21], cal[20], log=silent, name="w")
    before = paper.read_ledger(tmp_path / "paper_w.csv")
    assert list(before["run_date"]) == [cal[4], cal[9], cal[14]]                              # the mid-week run (day 11) was skipped

    daily = dict(weekly)
    daily.update({p: {"AAA": 0.5, "DDD": 0.5} for p in range(20, 31)})
    with patched(**PLAIN):                                                                    # now every day counts
        blk = paper.update(tmp_path, _log(cal, daily), px.iloc[:32], cal[31], log=silent, name="w")
    after = paper.read_ledger(tmp_path / "paper_w.csv")
    pd.testing.assert_frame_equal(after.iloc[:3].reset_index(drop=True), before.reset_index(drop=True))   # history untouched
    assert cal[11] not in set(after["run_date"])                                              # the old mid-week run does not double count
    assert (after["exit_date"].iloc[:-1].values == after["entry_date"].iloc[1:].values).all()  # no gaps, no overlaps
    assert len(after) == 14 and blk["cadence"] == "daily"
    assert after.loc[3, "entry_date"] == before.loc[2, "exit_date"]


def test_the_ledger_is_frozen_and_rerunning_changes_nothing(tmp_path):
    px = _prices()
    cal = px.index
    runs = {p: {"AAA": 0.5, "DDD": 0.5} for p in range(4, 20)}
    paper.update(tmp_path, _log(cal, runs), px.iloc[:21], cal[20], log=silent, name="d")
    first = paper.read_ledger(tmp_path / "paper_d.csv")
    paper.update(tmp_path, _log(cal, runs), px.iloc[:21], cal[20], log=silent, name="d")
    pd.testing.assert_frame_equal(paper.read_ledger(tmp_path / "paper_d.csv"), first)


def test_next_orders_use_the_keep_rules_and_say_what_was_kept(tmp_path):
    px = _prices()
    cal = px.index
    # day 5: hold AAA/BBB/CCC. Day 6: the list is AAA/DDD/BBB and CCC dropped to 4th (still close). The order list keeps CCC.
    runs = {5: {"AAA": 0.34, "BBB": 0.33, "CCC": 0.33}, 6: {"AAA": 0.34, "BBB": 0.33, "DDD": 0.33}}
    scores = {5: {"AAA": 9, "BBB": 8, "CCC": 7, "DDD": 3}, 6: {"AAA": 9, "BBB": 8, "DDD": 7, "CCC": 6}}
    with patched(PAPER_STAMP_UK_BPS=0):
        blk = paper.update(tmp_path, _log(cal, runs, scores), px.iloc[:7], cal[6], log=silent, name="d")
    t = blk["trades"]
    rows = {r["ticker"]: r for r in t["rows"]}
    assert t["buy_on"] == "the next trading day's close" and t["first"] is False
    assert rows["CCC"]["kept"] is True and rows["CCC"]["action"] != "sell"                    # kept: ranks 4th, inside 3 + 2
    assert "DDD" not in rows or rows["DDD"]["action"] in ("hold", "buy") and t["n_kept"] >= 1


# ---------------------------------------------------------------- UK stamp duty
def test_uk_stamp_duty_is_charged_on_purchases_of_london_shares_only(tmp_path):
    px = _prices()
    cal = px.index
    log = _log(cal, {4: {"BARC.L": 1.0}, 5: {"AAA": 1.0}, 6: {"AAA": 1.0}})
    with patched(PAPER_TRADE_BAND=0.0, PAPER_HOLD_BUFFER=0.0, PAPER_STAMP_UK_BPS=50):
        paper.update(tmp_path, log, px.iloc[:9], cal[8], log=silent, name="u")
    led = paper.read_ledger(tmp_path / "paper_u.csv")
    assert math.isclose(led.loc[0, "cost"], 1.0 * C.COST_BPS / 1e4 + 0.005, rel_tol=1e-9)    # buying London shares: 0.5% on top
    assert math.isclose(led.loc[1, "cost"], led.loc[1, "turnover"] * C.COST_BPS / 1e4, rel_tol=1e-9)   # selling them, buying AAA: none


def test_stamp_duty_can_be_switched_off(tmp_path):
    px = _prices()
    cal = px.index
    log = _log(cal, {4: {"BARC.L": 1.0}, 5: {"BARC.L": 1.0}})
    with patched(PAPER_TRADE_BAND=0.0, PAPER_HOLD_BUFFER=0.0, PAPER_STAMP_UK_BPS=0):
        paper.update(tmp_path, log, px.iloc[:8], cal[7], log=silent, name="u")
    assert math.isclose(paper.read_ledger(tmp_path / "paper_u.csv").loc[0, "cost"], C.COST_BPS / 1e4, rel_tol=1e-9)


# ---------------------------------------------------------------- the per-year tracker
def _daily_ledger(daily_ret, periods, basket=0.0004, spx=0.0003, start="2025-01-06", cost=0.0001, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, periods=periods + 1)
    net = daily_ret + rng.normal(0, noise, periods)
    return pd.DataFrame({"run_date": d[:-1], "entry_date": d[:-1], "exit_date": d[1:], "ret_gross": net + cost, "cost": cost,
                         "ret_net": net, "spx": spx, "basket": basket + (net - daily_ret), "turnover": 0.2, "n_held": 20,
                         "n_unpriced": 0, "cash": 0.0, "weights": "{}", "end_weights": "{}"})


def test_a_short_record_shows_no_yearly_rate_and_says_why():
    v = paper.view(_daily_ledger(0.002, 40), None, 26)
    a = v["annual"]
    assert a["ok"] is False and a["paper_pa_pct"] is None and a["goal"]["status"] == "too early"
    assert v["total_pct"] > 0 and v["verdict"] == "too early" and v["weeks"] < 26


def test_the_yearly_rate_is_the_compounded_total_scaled_to_a_year():
    led = _daily_ledger(0.0008, 270)
    v = paper.view(led, None, 26)
    a = v["annual"]
    days = (led["exit_date"].iloc[-1] - led["entry_date"].iloc[0]).days
    tot = (1 + led["ret_net"]).prod() - 1
    assert a["ok"] and a["full_year"] and a["days"] == days
    assert math.isclose(a["paper_pa_pct"], 100 * ((1 + tot) ** (365.25 / days) - 1), rel_tol=1e-9)
    btot = (1 + led["basket"]).prod() - 1
    assert math.isclose(a["basket_pa_pct"], 100 * ((1 + btot) ** (365.25 / days) - 1), rel_tol=1e-9)
    assert math.isclose(a["vs_basket_pa_pts"], a["paper_pa_pct"] - a["basket_pa_pct"], rel_tol=1e-9)
    assert math.isclose(a["cost_drag_pa_pct"], 100 * led["cost"].sum() / (days / 365.25), rel_tol=1e-9)
    t12 = led[led["exit_date"] > led["exit_date"].iloc[-1] - pd.Timedelta(days=365)]
    assert math.isclose(a["trailing_12m"]["paper_pct"], 100 * ((1 + t12["ret_net"]).prod() - 1), rel_tol=1e-9)


def test_years_are_listed_with_part_years_flagged():
    a = paper.view(_daily_ledger(0.0008, 270), None, 26)["annual"]
    assert [y["year"] for y in a["years_table"]] == [2025, 2026]
    assert [y["partial"] for y in a["years_table"]] == [False, True]
    assert all(y["paper_pct"] > 0 for y in a["years_table"])


@pytest.mark.parametrize("daily, status", [(0.0004, "below"), (0.00085, "within"), (0.0016, "above")])
def test_the_goal_marker_compares_a_full_year_with_the_20_to_30_percent_band(daily, status):
    a = paper.view(_daily_ledger(daily, 262), None, 26)["annual"]
    assert a["full_year"] and a["goal"]["status"] == status, a["paper_pa_pct"]


def test_before_a_full_year_the_figure_is_labelled_an_early_pace():
    a = paper.view(_daily_ledger(0.0008, 130), None, 26)["annual"]
    assert a["ok"] and not a["full_year"] and a["goal"]["status"].startswith("early: ") and a["trailing_12m"] is None


def test_days_are_compounded_into_calendar_weeks_before_any_statistics():
    led = _daily_ledger(0.001, 10)                           # two trading weeks
    wk = paper._weekly(led)
    assert len(wk) in (2, 3) and wk["periods"].sum() == 10
    first = led[led["exit_date"].dt.to_period("W") == led["exit_date"].dt.to_period("W").iloc[0]]
    assert math.isclose(wk.loc[0, "net"], (1 + first["ret_net"]).prod() - 1, rel_tol=1e-12)
    assert math.isclose(wk["turnover"].sum(), led["turnover"].sum())


def test_the_verdict_waits_for_the_weeks_and_does_not_count_days_as_weeks():
    led = _daily_ledger(0.0012, 140, noise=0.0004, seed=3)   # 140 trading days = 28 weeks, clearly ahead of the basket
    assert paper.view(led, None, 26)["verdict"] == "positive so far"
    assert paper.view(led.iloc[:60], None, 26)["verdict"] == "too early"                      # 60 days: plenty of rows, not enough weeks
    v = paper.view(led.iloc[:60], None, 8)
    assert v["weeks"] == 12 and v["weeks_counted"] <= 13


def test_weekly_runs_keeps_the_last_run_of_each_week_and_leaves_a_weekly_log_alone():
    days = pd.bdate_range("2026-09-07", periods=15)                                            # three Mon-Fri weeks
    daily = pd.DataFrame({"run_date": days, "k": range(15)})
    w = util.weekly_runs(daily)
    assert list(w["run_date"].dt.strftime("%a")) == ["Fri", "Fri", "Fri"] and list(w["k"]) == [4, 9, 14]
    fridays = daily[daily["run_date"].dt.weekday == 4]
    pd.testing.assert_frame_equal(util.weekly_runs(fridays), fridays)
    assert util.weekly_runs(None) is None and len(util.weekly_runs(daily.iloc[:0])) == 0


# ---------------------------------------------------------------- the rest of the app on a daily schedule
def test_company_data_is_snapshotted_weekly_even_when_the_app_runs_daily(tmp_path):
    from helpers import make_ds
    from marketlab import fundamentals
    calls = []
    ds0 = make_ds("2026-06-30")
    b0 = fundamentals.update(tmp_path, ds0, pd.Timestamp("2026-06-30 21:30"), fetcher=fake_company("2026-06-30", calls), pause=0, log=silent)
    n0 = len(calls)
    assert b0["available"] and n0 == len(ds0.stocks)
    for day in ("2026-07-01", "2026-07-02", "2026-07-03"):                                      # three more daily runs
        b = fundamentals.update(tmp_path, make_ds(day), pd.Timestamp(day + " 21:30"), fetcher=fake_company(day, calls), pause=0, log=silent)
        assert b["available"] and b["fresh"] and b["as_of"] == "2026-06-30"
    assert len(calls) == n0                                                                    # nothing fetched on those days
    b = fundamentals.update(tmp_path, make_ds("2026-07-06"), pd.Timestamp("2026-07-06 21:30"), fetcher=fake_company("2026-07-06", calls), pause=0, log=silent)
    assert len(calls) == 2 * n0 and b["as_of"] == "2026-07-06"                                  # the next Monday: a new snapshot
    b = fundamentals.update(tmp_path, make_ds("2026-07-07"), pd.Timestamp("2026-07-07 21:30"), fetcher=fake_company("2026-07-07", calls), pause=0, log=silent)
    assert len(calls) == 2 * n0 and b["as_of"] == "2026-07-06"                                  # and the day after reuses it


def test_a_whole_week_of_daily_runs_trades_every_day_and_counts_weeks_honestly(tmp_path, monkeypatch):
    from marketlab import models
    for d in (models.MARKET_PARAMS, models.STOCK_PARAMS):
        monkeypatch.setitem(d, "n_estimators", 25)
        monkeypatch.setitem(d, "learning_rate", 0.1)
    tickers, _ = universe.parse(open(__import__("pathlib").Path(__file__).resolve().parent.parent / "watchlist.txt").read())
    (tmp_path / "watchlist.txt").write_text("\n".join(tickers[:32]) + "\n")
    calls = []
    with patched(STOCKS=C.STOCKS[:14], **SMALL):
        def go(end):
            return run_weekly.run(tmp_path, downloader=synthetic.make_downloader(end=end),
                                  now=pd.Timestamp(end) + pd.Timedelta(hours=21, minutes=30), sleep=0, log=silent, use_outlook=False,
                                  use_headlines=False, use_news=False, use_fundamentals=True, fund_fetcher=fake_company(now=end, calls=calls))

        days = ["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11", "2026-09-14"]
        out = [go(d) for d in days]
        p = out[3]                                                                               # Thursday: four runs so far
        g = p["paper"]["growth"]
        assert g["available"] and g["cadence"] == "daily" and g["periods"] == 2                  # run k closes k-2 periods
        assert g["trades"]["first"] is False and g["trades"]["buy_on"] == "the next trading day's close"
        assert out[1]["growth"]["available"] and out[1]["growth"]["n"] == 20
        last = out[5]["paper"]["growth"]
        assert last["periods"] == 4 and last["weeks"] <= 1                                       # days old, not weeks old
        assert last["annual"]["ok"] is False and last["annual"]["goal"]["status"] == "too early"
        assert last["trades"]["n_kept"] >= 0 and last["trades"]["turnover"] < 2.0
        # one growth-log row group per day, but the scorecard counts one run per week
        lg = pd.read_csv(tmp_path / "data" / "log_growth.csv")
        assert lg["run_date"].nunique() == 6
        assert out[5]["scorecard"]["runs"] == 2                                                  # Friday 11th and the Monday run
        # the same day again changes nothing
        led = paper.read_ledger(tmp_path / "data" / "paper_growth.csv")
        go("2026-09-14")
        pd.testing.assert_frame_equal(paper.read_ledger(tmp_path / "data" / "paper_growth.csv"), led)
    assert len(calls) > 0
    per_snapshot = len(calls) // 2
    assert len(calls) == 2 * per_snapshot                                                        # first Monday and the next Monday only
    import json
    json.loads((tmp_path / "docs" / "data" / "latest.json").read_text())
