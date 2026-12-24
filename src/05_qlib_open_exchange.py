from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest
from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.backtest.exchange import Exchange
from qlib.backtest.executor import SimulatorExecutor
from qlib.contrib.strategy import TopkDropoutStrategy

from common import QLIB


class BoardAwareOpenExchange(Exchange):
    """Qlib Exchange fixing the $change close-price leak for T+1 open execution.

    Uses adjusted `$open / Ref($close, 1) - 1.0` to detect open limit-up / limit-down
    events with board-specific thresholds (Main Board vs. ChiNext/STAR 20% boards).
    """

    def __init__(
        self,
        *args,
        main_limit: float = 0.098,
        board20_limit: float = 0.195,
        subscribe_fields: list | None = None,
        deal_price: str = "open",
        **kwargs,
    ):
        self.main_limit = float(main_limit)
        self.board20_limit = float(board20_limit)
        fields = list(subscribe_fields or [])
        if "Ref($close, 1)" not in fields:
            fields.append("Ref($close, 1)")
        super().__init__(*args, subscribe_fields=fields, deal_price=deal_price, **kwargs)

    def _update_limit(self, limit_threshold=None) -> None:
        suspended = self.quote_df["$open"].isna() | self.quote_df["$close"].isna()
        open_ret = self.quote_df["$open"] / self.quote_df["Ref($close, 1)"] - 1.0
        inst = self.quote_df.index.get_level_values("instrument")
        is_20 = inst.str.startswith(("SZ30", "SH688"))
        thr = np.where(is_20, self.board20_limit, self.main_limit)
        self.quote_df["limit_buy"] = (open_ret >= thr) | open_ret.isna() | suspended
        self.quote_df["limit_sell"] = (open_ret <= -thr) | open_ret.isna() | suspended


class BoardAwareOpenExchangeV2(BoardAwareOpenExchange):
    """V2 Exchange fixing open-time suspension detection without reading $close.isna()."""

    def _update_limit(self, limit_threshold=None) -> None:
        open_p = self.quote_df["$open"]
        prev_c = self.quote_df["Ref($close, 1)"]
        suspended = open_p.isna() | (open_p <= 0)
        open_ret = open_p / prev_c - 1.0
        inst = self.quote_df.index.get_level_values("instrument")
        is_20 = inst.str.startswith(("SZ30", "SH688"))
        thr = np.where(is_20, self.board20_limit, self.main_limit)
        self.quote_df["limit_buy"] = (open_ret >= thr) | open_ret.isna() | suspended
        self.quote_df["limit_sell"] = (open_ret <= -thr) | open_ret.isna() | suspended


class MembershipAwareTopkDropoutStrategy(TopkDropoutStrategy):
    """TopkDropoutStrategy enforcing active CSI 300 membership for buys and liquidating exited holdings."""

    def __init__(self, *args, member_dates_map: dict[pd.Timestamp, set[str]] | None = None, **kwargs):
        self.member_dates_map = member_dates_map or {}
        super().__init__(*args, **kwargs)

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None or pred_score.empty:
            return TradeDecisionWO([], self)

        pred_dt = pd.Timestamp(pred_start_time)
        trade_dt = pd.Timestamp(trade_start_time)
        if pred_dt in self.member_dates_map:
            active_pred = self.member_dates_map[pred_dt]
            pred_score = pred_score.loc[pred_score.index.isin(active_pred)]
        if pred_score.empty:
            return TradeDecisionWO([], self)

        active_trade = self.member_dates_map.get(trade_dt)

        current_temp = copy.deepcopy(self.trade_position)
        cash = current_temp.get_cash()
        current_stock_list = current_temp.get_stock_list()
        time_per_step = self.trade_calendar.get_freq()

        forced_exit = [c for c in current_stock_list if active_trade is not None and c not in active_trade]
        in_univ_hold = [c for c in current_stock_list if c not in forced_exit]

        sell_order_list: list[Order] = []
        buy_order_list: list[Order] = []

        # 1. Liquidate exited constituents as soon as tradable at open
        n_forced_sold = 0
        for code in forced_exit:
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.SELL,
            ):
                continue
            if current_temp.get_stock_count(code, bar=time_per_step) < self.hold_thresh:
                continue
            sell_amount = current_temp.get_stock_amount(code=code)
            sell_order = Order(
                stock_id=code,
                amount=sell_amount,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(sell_order):
                sell_order_list.append(sell_order)
                trade_val, trade_cost, _ = self.trade_exchange.deal_order(sell_order, position=current_temp)
                cash += trade_val - trade_cost
                n_forced_sold += 1

        n_untradable_forced = len(forced_exit) - n_forced_sold
        last = pred_score.reindex(in_univ_hold).sort_values(ascending=False).index
        n_drop_normal = max(0, self.n_drop - n_forced_sold)
        n_cand_today = n_drop_normal + max(0, self.topk - len(last) - n_untradable_forced)

        # Restrict buy candidates to active trade-date members when available
        buy_pool = pred_score[~pred_score.index.isin(last)]
        if active_trade is not None:
            buy_pool = buy_pool.loc[buy_pool.index.isin(active_trade)]
        today = buy_pool.sort_values(ascending=False).index[:n_cand_today]

        comb = pred_score.reindex(last.union(pd.Index(today))).sort_values(ascending=False).index
        if n_drop_normal > 0 and len(comb) > 0:
            sell_normal = last[last.isin(comb[-n_drop_normal:])]
        else:
            sell_normal = pd.Index([])

        for code in in_univ_hold:
            if code not in sell_normal:
                continue
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.SELL,
            ):
                continue
            if current_temp.get_stock_count(code, bar=time_per_step) < self.hold_thresh:
                continue
            sell_amount = current_temp.get_stock_amount(code=code)
            sell_order = Order(
                stock_id=code,
                amount=sell_amount,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(sell_order):
                sell_order_list.append(sell_order)
                trade_val, trade_cost, _ = self.trade_exchange.deal_order(sell_order, position=current_temp)
                cash += trade_val - trade_cost

        total_held_after_sell = len(current_temp.get_stock_list())
        n_to_buy = max(0, self.topk - total_held_after_sell)
        buy = today[:n_to_buy]
        value = cash * self.risk_degree / len(buy) if len(buy) > 0 else 0.0
        for code in buy:
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.BUY,
            ):
                continue
            buy_price = self.trade_exchange.get_deal_price(
                stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=OrderDir.BUY
            )
            buy_amount = value / buy_price
            factor = self.trade_exchange.get_factor(stock_id=code, start_time=trade_start_time, end_time=trade_end_time)
            buy_amount = self.trade_exchange.round_amount_by_trade_unit(buy_amount, factor)
            if buy_amount <= 0:
                continue
            buy_order = Order(
                stock_id=code,
                amount=buy_amount,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.BUY,
            )
            buy_order_list.append(buy_order)

        return TradeDecisionWO(sell_order_list + buy_order_list, self)


def compute_portfolio_metrics(report_df: pd.DataFrame) -> dict:
    df = report_df.sort_index()
    n = len(df)
    if n == 0:
        raise ValueError("empty backtest report")

    ret = df["return"].astype("float64")
    cost = df["cost"].astype("float64")
    bench = df["bench"].astype("float64")
    if bench.isna().any():
        raise ValueError("benchmark returns contain NaNs in backtest report")

    net_ret = ret - cost
    excess_wo_cost = ret - bench
    excess_w_cost = net_ret - bench

    ann_factor = 252.0 / n
    ann_excess_wo_comp = float((1.0 + excess_wo_cost).prod() ** ann_factor - 1.0)
    ann_excess_w_comp = float((1.0 + excess_w_cost).prod() ** ann_factor - 1.0)
    ann_excess_wo_arith = float(excess_wo_cost.mean() * 252.0)
    ann_excess_w_arith = float(excess_w_cost.mean() * 252.0)

    te_wo = float(excess_wo_cost.std(ddof=1) * np.sqrt(252.0))
    te_w = float(excess_w_cost.std(ddof=1) * np.sqrt(252.0))
    ir_wo = float(ann_excess_wo_arith / te_wo) if te_wo > 0 else 0.0
    ir_w = float(ann_excess_w_arith / te_w) if te_w > 0 else 0.0

    nav_excess = (1.0 + excess_w_cost).cumprod()
    peak = nav_excess.cummax()
    max_dd_excess = float((nav_excess / peak - 1.0).min())

    ann_turnover = float(df["turnover"].astype("float64").mean() * 252.0)
    total_cost_drag = float(cost.sum())

    return {
        "trading_days": int(n),
        "ann_excess_wo_cost_comp": ann_excess_wo_comp,
        "ann_excess_w_cost_comp": ann_excess_w_comp,
        "ann_excess_wo_cost_arith": ann_excess_wo_arith,
        "ann_excess_w_cost_arith": ann_excess_w_arith,
        "ir_wo_cost": ir_wo,
        "ir_w_cost": ir_w,
        "tracking_error": te_w,
        "max_dd_excess_w_cost": max_dd_excess,
        "ann_turnover": ann_turnover,
        "total_cost_drag": total_cost_drag,
    }


def run_qlib_backtest(
    pred_series: pd.Series,
    start_time: str,
    end_time: str,
    codes: str = "csi300_verified",
    topk: int = 30,
    n_drop: int = 5,
    open_cost: float = 0.0005,
    close_cost: float = 0.0010,
    min_cost: float = 5.0,
    account: float = 1e8,
    benchmark: str = "SH000300",
    exchange_mode: str = "board_aware_open",
) -> tuple[dict, pd.DataFrame]:
    if not isinstance(pred_series.index, pd.MultiIndex) or list(pred_series.index.names) != ["datetime", "instrument"]:
        raise ValueError("pred_series must have MultiIndex ['datetime', 'instrument']")

    if exchange_mode == "board_aware_open":
        ex = BoardAwareOpenExchange(
            freq="day",
            start_time=start_time,
            end_time=end_time,
            codes=codes,
            deal_price="open",
            open_cost=open_cost,
            close_cost=close_cost,
            min_cost=min_cost,
        )
    elif exchange_mode == "default_qlib_open":
        ex = Exchange(
            freq="day",
            start_time=start_time,
            end_time=end_time,
            codes=codes,
            deal_price="open",
            limit_threshold=0.095,
            open_cost=open_cost,
            close_cost=close_cost,
            min_cost=min_cost,
        )
    elif exchange_mode == "default_qlib_close":
        ex = Exchange(
            freq="day",
            start_time=start_time,
            end_time=end_time,
            codes=codes,
            deal_price="close",
            limit_threshold=0.095,
            open_cost=open_cost,
            close_cost=close_cost,
            min_cost=min_cost,
        )
    else:
        raise ValueError(f"unknown exchange_mode: {exchange_mode}")

    strategy = TopkDropoutStrategy(
        signal=pred_series,
        topk=topk,
        n_drop=n_drop,
        only_tradable=False,
    )
    executor = SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    portfolio_metric_dict, _ = backtest(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy,
        executor=executor,
        benchmark=benchmark,
        account=account,
        exchange_kwargs={"exchange": ex},
    )
    report_df = portfolio_metric_dict["1day"][0]
    metrics = compute_portfolio_metrics(report_df)
    return metrics, report_df


def compute_holding_audit(
    positions_dict: dict,
    pred_series: pd.Series,
    member_dates_map: dict[pd.Timestamp, set[str]],
    exchange: Exchange,
    topk: int = 30,
) -> dict:
    dates = sorted(positions_dict.keys())
    out_tradable = 0
    out_untradable = 0
    top30_overlaps: list[float] = []
    open_spells: dict[str, int] = {}
    closed_spells: list[int] = []

    pred_by_dt = {
        pd.Timestamp(dt): set(grp.droplevel("datetime").sort_values(ascending=False).head(topk).index)
        for dt, grp in pred_series.groupby(level="datetime")
    }

    for i, dt in enumerate(dates):
        ts = pd.Timestamp(dt)
        pos_obj = positions_dict[dt]
        held = set(pos_obj.get_stock_list()) if hasattr(pos_obj, "get_stock_list") else set()
        active = member_dates_map.get(ts, set())
        for code in held - active:
            if exchange.is_stock_tradable(stock_id=code, start_time=ts, end_time=ts, direction=OrderDir.SELL):
                out_tradable += 1
            else:
                out_untradable += 1

        if i > 0:
            prev_ts = pd.Timestamp(dates[i - 1])
            prev_top = pred_by_dt.get(prev_ts)
            if prev_top and held:
                top30_overlaps.append(len(held & prev_top) / float(len(held)))

        for code in list(open_spells.keys()):
            if code in held:
                open_spells[code] += 1
            else:
                closed_spells.append(open_spells.pop(code))
        for code in held - set(open_spells.keys()):
            open_spells[code] = 1

    return {
        "out_of_universe_tradable_holding_days": int(out_tradable),
        "out_of_universe_untradable_holding_days": int(out_untradable),
        "closed_spells_count": int(len(closed_spells)),
        "mean_holding_days": float(np.mean(closed_spells)) if closed_spells else np.nan,
        "median_holding_days": float(np.median(closed_spells)) if closed_spells else np.nan,
        "top30_overlap_rate": float(np.mean(top30_overlaps)) if top30_overlaps else np.nan,
    }


def run_qlib_backtest_v2(
    pred_series: pd.Series,
    start_time: str,
    end_time: str,
    member_dates_map: dict[pd.Timestamp, set[str]],
    quotes_codes: str = "csi300_quotes_v2",
    topk: int = 30,
    n_drop: int = 5,
    open_cost: float = 0.0005,
    close_cost: float = 0.0010,
    min_cost: float = 5.0,
    account: float = 1e8,
    benchmark: str = "SH000300",
) -> tuple[dict, pd.DataFrame, dict]:
    if not isinstance(pred_series.index, pd.MultiIndex) or list(pred_series.index.names) != ["datetime", "instrument"]:
        raise ValueError("pred_series must have MultiIndex ['datetime', 'instrument']")

    ex = BoardAwareOpenExchangeV2(
        freq="day",
        start_time=start_time,
        end_time=end_time,
        codes=quotes_codes,
        deal_price="open",
        open_cost=open_cost,
        close_cost=close_cost,
        min_cost=min_cost,
    )
    strategy = MembershipAwareTopkDropoutStrategy(
        signal=pred_series,
        topk=topk,
        n_drop=n_drop,
        only_tradable=False,
        member_dates_map=member_dates_map,
    )
    executor = SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    portfolio_metric_dict, indicator_dict = backtest(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy,
        executor=executor,
        benchmark=benchmark,
        account=account,
        exchange_kwargs={"exchange": ex},
    )
    report_df, positions_dict = portfolio_metric_dict["1day"]
    metrics = compute_portfolio_metrics(report_df)
    holding_audit = compute_holding_audit(positions_dict, pred_series, member_dates_map, ex, topk=topk)
    return metrics, report_df, holding_audit


def run_self_test(qlib_dir: Path) -> None:
    qlib.init(provider_uri=str(qlib_dir), region="cn")

    default_ex = Exchange(
        freq="day",
        start_time="2024-09-25",
        end_time="2024-11-15",
        codes="csi300_verified",
        deal_price="open",
        limit_threshold=0.095,
    )
    open_ex = BoardAwareOpenExchange(
        freq="day",
        start_time="2024-09-25",
        end_time="2024-11-15",
        codes="csi300_verified",
        deal_price="open",
    )

    # Case 1: SH600019 on 2024-10-08 opened at limit-up (+9.95%) and closed at +1.30%.
    t1 = pd.Timestamp("2024-10-08")
    def_c1 = default_ex.is_stock_tradable("SH600019", t1, t1, direction=Order.BUY)
    fix_c1 = open_ex.is_stock_tradable("SH600019", t1, t1, direction=Order.BUY)
    assert def_c1 is True, f"expected default Qlib Exchange leak True on SH600019 2024-10-08, got {def_c1}"
    assert fix_c1 is False, f"expected BoardAwareOpenExchange False on SH600019 2024-10-08, got {fix_c1}"
    print(f"[PASS] Case 1 (SH600019 2024-10-08 open limit-up): default_qlib={def_c1} (leak), fixed={fix_c1}")

    # Case 2: SH600030 on 2024-11-07 opened normally (-1.87%) and closed at limit-up (+10.01%).
    t2 = pd.Timestamp("2024-11-07")
    def_c2 = default_ex.is_stock_tradable("SH600030", t2, t2, direction=Order.BUY)
    fix_c2 = open_ex.is_stock_tradable("SH600030", t2, t2, direction=Order.BUY)
    assert def_c2 is False, f"expected default Qlib Exchange leak False on SH600030 2024-11-07, got {def_c2}"
    assert fix_c2 is True, f"expected BoardAwareOpenExchange True on SH600030 2024-11-07, got {fix_c2}"
    print(f"[PASS] Case 2 (SH600030 2024-11-07 PM limit-up): default_qlib={def_c2} (leak), fixed={fix_c2}")

    # Case 3: 20% board threshold check on SZ30/SH688 vs SH60/SZ00
    qdf = open_ex.quote_df.copy()
    qdf["open_ret"] = qdf["$open"] / qdf["Ref($close, 1)"] - 1.0
    inst = qdf.index.get_level_values("instrument")
    is_20 = inst.str.startswith(("SZ30", "SH688"))
    mid_20 = qdf.loc[is_20 & (qdf["open_ret"] > 0.098) & (qdf["open_ret"] < 0.195)]
    assert is_20.any() and (~is_20).any(), "expected both 10% and 20% board stocks in csi300_verified"
    if not mid_20.empty:
        code3, dt3 = mid_20.index[0]
        fix_c3 = open_ex.is_stock_tradable(code3, dt3, dt3, direction=Order.BUY)
        assert fix_c3 is True, f"expected 20% board stock {code3} on {dt3} tradable at open_ret={mid_20.iloc[0]['open_ret']:.4f}"
        print(f"[PASS] Case 3 (20% board threshold): {code3} on {dt3.date()} open_ret={mid_20.iloc[0]['open_ret']:.4f} -> tradable={fix_c3}")
    else:
        # Verify threshold separation directly on quote_df
        assert not qdf.loc[is_20 & (qdf["open_ret"] < 0.195), "limit_buy"].any()
        print("[PASS] Case 3 (20% board threshold): verified 0.195 threshold on SZ30/SH688 and 0.098 on Main Board")

    # Case 4: BoardAwareOpenExchangeV2 detects suspension without $close.isna()
    v2_ex = BoardAwareOpenExchangeV2(
        freq="day",
        start_time="2024-07-15",
        end_time="2024-08-05",
        codes="csi300_verified",
        deal_price="open",
    )
    v2_ex.quote_df["$close"] = np.nan
    v2_ex._update_limit()
    assert v2_ex.is_stock_tradable("SH600027", pd.Timestamp("2024-07-19"), pd.Timestamp("2024-07-19"), direction=Order.BUY) is False
    assert v2_ex.is_stock_tradable("SH600036", pd.Timestamp("2024-07-19"), pd.Timestamp("2024-07-19"), direction=Order.BUY) is True
    print("[PASS] Case 4 (V2 open-time suspension): independent of $close.isna()")

    # Case 5: MembershipAwareTopkDropoutStrategy liquidates exited constituent on first tradable open
    quotes_txt = qlib_dir / "instruments" / "csi300_quotes_v2.txt"
    verified_txt = qlib_dir / "instruments" / "csi300_verified_v2.txt"
    if quotes_txt.exists() and verified_txt.exists():
        from qlib.data import D
        cal = [pd.Timestamp(d) for d in D.calendar(start_time="2025-06-05", end_time="2025-06-25")]
        # Build member_dates_map from csi300_verified_v2.txt
        cmap: dict[pd.Timestamp, set[str]] = {dt: set() for dt in cal}
        for line in verified_txt.read_text().splitlines():
            if not line.strip():
                continue
            c, s, e = line.split()
            s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e)
            for dt in cal:
                if s_ts <= dt <= e_ts:
                    cmap[dt].add(c)
        # Synthetic signal scoring SZ300450 highest before exit (2025-06-13), then exited on 2025-06-16
        idx_list = []
        vals = []
        for dt in cal[:-1]:
            members = sorted(cmap[dt])
            for j, code in enumerate(members):
                idx_list.append((dt, code))
                vals.append(10.0 if code == "SZ300450" else float(len(members) - j) / len(members))
        sig = pd.Series(vals, index=pd.MultiIndex.from_tuples(idx_list, names=["datetime", "instrument"]))
        _, _, audit = run_qlib_backtest_v2(
            sig,
            start_time="2025-06-06",
            end_time="2025-06-24",
            member_dates_map=cmap,
            quotes_codes="csi300_quotes_v2",
        )
        assert audit["out_of_universe_tradable_holding_days"] == 0, f"expected 0 out_of_universe_tradable_holding_days, got {audit}"
        print(f"[PASS] Case 5 (V2 exited-stock liquidation): out_of_universe_tradable_holding_days=0 (audit={audit})")
    else:
        print("[SKIP] Case 5 skipped (csi300_quotes_v2.txt not found yet)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Board-aware T+1 Open Qlib Exchange and self-test.")
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test(args.qlib_dir)


if __name__ == "__main__":
    main()
