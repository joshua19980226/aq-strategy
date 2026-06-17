from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
HIST_DIR = DATA_DIR / "hist"
REPORT_DIR = ROOT / "reports"


CN_COLS = {
    "日期": "date",
    "股票代码": "symbol",
    "代码": "symbol",
    "股票简称": "name",
    "名称": "name",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "振幅": "amplitude",
    "涨跌幅": "pct_chg",
    "涨跌额": "chg",
    "换手率": "turnover",
    "总市值": "market_cap",
    "流通市值": "float_cap",
}

FALLBACK_UNIVERSE = [
    ("300750", "宁德时代"), ("601318", "中国平安"), ("600519", "贵州茅台"), ("000858", "五粮液"),
    ("000333", "美的集团"), ("601899", "紫金矿业"), ("600036", "招商银行"), ("000725", "京东方A"),
    ("002594", "比亚迪"), ("601012", "隆基绿能"), ("300059", "东方财富"), ("600276", "恒瑞医药"),
    ("600030", "中信证券"), ("601166", "兴业银行"), ("600887", "伊利股份"), ("000651", "格力电器"),
    ("601888", "中国中免"), ("002475", "立讯精密"), ("600900", "长江电力"), ("601398", "工商银行"),
    ("601288", "农业银行"), ("601939", "建设银行"), ("600000", "浦发银行"), ("601328", "交通银行"),
    ("600309", "万华化学"), ("000063", "中兴通讯"), ("002415", "海康威视"), ("600050", "中国联通"),
    ("601668", "中国建筑"), ("600104", "上汽集团"), ("601390", "中国中铁"), ("601669", "中国电建"),
    ("601857", "中国石油"), ("600028", "中国石化"), ("600938", "中国海油"), ("601088", "中国神华"),
    ("600406", "国电南瑞"), ("600150", "中国船舶"), ("601985", "中国核电"), ("600941", "中国移动"),
    ("601728", "中国电信"), ("601698", "中国卫通"), ("000977", "浪潮信息"), ("002230", "科大讯飞"),
    ("300760", "迈瑞医疗"), ("300015", "爱尔眼科"), ("300124", "汇川技术"), ("300308", "中际旭创"),
    ("300274", "阳光电源"), ("300014", "亿纬锂能"), ("300122", "智飞生物"), ("002371", "北方华创"),
    ("002241", "歌尔股份"), ("002142", "宁波银行"), ("002352", "顺丰控股"), ("000001", "平安银行"),
    ("000002", "万科A"), ("000568", "泸州老窖"), ("000625", "长安汽车"), ("000776", "广发证券"),
    ("000792", "盐湖股份"), ("000938", "紫光股份"), ("001979", "招商蛇口"), ("002027", "分众传媒"),
    ("002129", "TCL中环"), ("002179", "中航光电"), ("002236", "大华股份"), ("002304", "洋河股份"),
    ("002311", "海大集团"), ("002466", "天齐锂业"), ("002460", "赣锋锂业"), ("002555", "三七互娱"),
    ("002714", "牧原股份"), ("002812", "恩捷股份"), ("600010", "包钢股份"), ("600015", "华夏银行"),
    ("600016", "民生银行"), ("600018", "上港集团"), ("600019", "宝钢股份"), ("600031", "三一重工"),
    ("600048", "保利发展"), ("600089", "特变电工"), ("600111", "北方稀土"), ("600115", "中国东航"),
    ("600176", "中国巨石"), ("600188", "兖矿能源"), ("600196", "复星医药"), ("600219", "南山铝业"),
    ("600332", "白云山"), ("600346", "恒力石化"), ("600438", "通威股份"), ("600436", "片仔癀"),
    ("600460", "士兰微"), ("600547", "山东黄金"), ("600570", "恒生电子"), ("600585", "海螺水泥"),
    ("600606", "绿地控股"), ("600660", "福耀玻璃"), ("600690", "海尔智家"), ("600703", "三安光电"),
]


@dataclass
class BacktestConfig:
    start: str
    end: str
    top_k: int = 20
    rebalance_days: int = 5
    train_window: int = 756
    min_train_rows: int = 3000
    horizon: int = 5
    cost_bps: float = 18.0
    market_filter: bool = True
    max_symbols: int = 180


def ensure_dirs() -> None:
    for path in [DATA_DIR, HIST_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def normalize_symbol(symbol: str) -> str:
    return str(symbol).zfill(6)


def load_akshare():
    import akshare as ak

    return ak


def fetch_universe(top_n: int) -> pd.DataFrame:
    ak = load_akshare()
    try:
        spot = ak.stock_zh_a_spot_em().rename(columns=CN_COLS)
        spot["symbol"] = spot["symbol"].map(normalize_symbol)
        spot["name"] = spot["name"].astype(str)
        for col in ["amount", "market_cap", "float_cap"]:
            if col in spot:
                spot[col] = pd.to_numeric(spot[col], errors="coerce")
        mask = ~spot["name"].str.contains("ST|退", regex=True, na=False)
        mask &= ~spot["symbol"].str.startswith(("8", "4"))
        out = spot.loc[mask].sort_values("amount", ascending=False).head(top_n)
        return out[["symbol", "name", "amount", "market_cap", "float_cap"]].reset_index(drop=True)
    except Exception as exc:
        print(f"Live universe fetch failed, using fallback universe: {exc}")
        return pd.DataFrame(FALLBACK_UNIVERSE[:top_n], columns=["symbol", "name"]).assign(
            amount=np.nan, market_cap=np.nan, float_cap=np.nan
        )


def fetch_one_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        ak = load_akshare()
        df = ak.stock_zh_a_hist(
            symbol=normalize_symbol(symbol),
            period="daily",
            start_date=start,
            end_date=end,
            adjust="qfq",
        ).rename(columns=CN_COLS)
    except Exception:
        df = fetch_one_history_yahoo(symbol, start, end)
    if df.empty:
        return df
    df["symbol"] = normalize_symbol(symbol)
    df["date"] = pd.to_datetime(df["date"])
    keep = ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"]
    df = df[[c for c in keep if c in df.columns]].copy()
    for col in df.columns:
        if col not in ["date", "symbol"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["date", "close"]).sort_values("date")


def yahoo_suffix(symbol: str) -> str:
    symbol = normalize_symbol(symbol)
    return f"{symbol}.SS" if symbol.startswith("6") else f"{symbol}.SZ"


def fetch_one_history_yahoo(symbol: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end) + pd.Timedelta(days=1)
    raw = yf.download(
        yahoo_suffix(symbol),
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.reset_index().rename(
        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    raw["symbol"] = normalize_symbol(symbol)
    raw["amount"] = raw["close"] * raw["volume"]
    raw["pct_chg"] = raw["close"].pct_change() * 100
    raw["turnover"] = np.nan
    return raw[["date", "symbol", "open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"]]


def fetch_index(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        ak = load_akshare()
        df = ak.stock_zh_index_daily_em(symbol=symbol).rename(columns=CN_COLS)
    except Exception:
        import yfinance as yf

        yahoo = "000300.SS" if symbol == "sh000300" else "000905.SS"
        raw = yf.download(
            yahoo,
            start=pd.to_datetime(start).strftime("%Y-%m-%d"),
            end=(pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        if raw.empty:
            return pd.DataFrame(columns=["date", "close"])
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.reset_index().rename(columns={"Date": "date", "Close": "close"})
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "close"]].dropna().sort_values("date")


def cmd_fetch(args: argparse.Namespace) -> None:
    ensure_dirs()
    universe = fetch_universe(args.top_n)
    universe.to_csv(DATA_DIR / "universe.csv", index=False)
    print(f"Universe saved: {len(universe)} symbols")

    ok = 0
    for i, row in universe.iterrows():
        symbol = row["symbol"]
        path = HIST_DIR / f"{symbol}.parquet"
        try:
            df = fetch_one_history(symbol, args.start, args.end)
            if len(df) >= 180:
                df.to_parquet(path, index=False)
                ok += 1
            print(f"{i + 1:03d}/{len(universe)} {symbol} rows={len(df)}")
            time.sleep(args.sleep)
        except Exception as exc:
            print(f"{symbol} failed: {exc}")

    for idx_symbol in ["sh000300", "sh000905"]:
        try:
            fetch_index(idx_symbol, args.start, args.end).to_parquet(DATA_DIR / f"{idx_symbol}.parquet", index=False)
        except Exception as exc:
            print(f"{idx_symbol} failed: {exc}")
    print(f"History saved for {ok} symbols")


def load_panel(max_symbols: int | None = None) -> pd.DataFrame:
    paths = sorted(HIST_DIR.glob("*.parquet"))
    if max_symbols:
        paths = paths[:max_symbols]
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        raise FileNotFoundError("No history files found. Run the fetch command first.")
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def add_features(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = panel.copy()
    g = df.groupby("symbol", group_keys=False)
    df["ret1"] = g["close"].pct_change()
    for n in [3, 5, 10, 20, 60]:
        df[f"ret{n}"] = g["close"].pct_change(n)
        df[f"ma_gap{n}"] = df["close"] / g["close"].transform(lambda s: s.rolling(n).mean()) - 1
    for n in [5, 20]:
        df[f"vol{n}"] = g["ret1"].transform(lambda s: s.rolling(n).std())
    df["range_pos20"] = (df["close"] - g["low"].transform(lambda s: s.rolling(20).min())) / (
        g["high"].transform(lambda s: s.rolling(20).max()) - g["low"].transform(lambda s: s.rolling(20).min())
    )
    df["amount_ma20"] = g["amount"].transform(lambda s: s.rolling(20).mean())
    df["amount_ratio20"] = df["amount"] / df["amount_ma20"]
    df["turnover_ma20"] = g["turnover"].transform(lambda s: s.rolling(20).mean()) if "turnover" in df else 0.0
    df["turnover_ma20"] = df["turnover_ma20"].fillna(0.0)
    df["target"] = g["close"].shift(-horizon) / df["close"] - 1

    for col in ["ret5", "ret20", "ret60", "vol20", "amount_ratio20", "turnover_ma20"]:
        df[f"cs_{col}"] = df.groupby("date")[col].transform(
            lambda s: (s - s.median()) / ((s - s.median()).abs().median() + 1e-9)
        )
    return df.replace([np.inf, -np.inf], np.nan)


def market_regime(start: str, end: str) -> pd.DataFrame:
    path = DATA_DIR / "sh000300.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["date", "risk_on"])
    idx = pd.read_parquet(path)
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx[(idx["date"] >= pd.to_datetime(start)) & (idx["date"] <= pd.to_datetime(end))].copy()
    idx["ret"] = idx["close"].pct_change()
    idx["ma20"] = idx["close"].rolling(20).mean()
    idx["ma60"] = idx["close"].rolling(60).mean()
    idx["vol20"] = idx["ret"].rolling(20).std()
    idx["risk_on"] = (idx["close"] > idx["ma60"]) & (idx["ma20"] > idx["ma60"] * 0.985) & (idx["vol20"] < 0.025)
    return idx[["date", "risk_on"]]


FEATURES = [
    "ret3",
    "ret5",
    "ret10",
    "ret20",
    "ret60",
    "ma_gap5",
    "ma_gap20",
    "ma_gap60",
    "vol5",
    "vol20",
    "range_pos20",
    "amount_ratio20",
    "turnover_ma20",
    "cs_ret5",
    "cs_ret20",
    "cs_ret60",
    "cs_vol20",
    "cs_amount_ratio20",
]


def fit_predict(train: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    train = train.dropna(subset=FEATURES + ["target"])
    pred = pred.dropna(subset=FEATURES)
    if len(train) < 100 or pred.empty:
        return pd.Series(dtype=float)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[FEATURES])
    x_pred = scaler.transform(pred[FEATURES])
    y = train["target"].clip(train["target"].quantile(0.01), train["target"].quantile(0.99))
    model = HistGradientBoostingRegressor(
        max_iter=120,
        learning_rate=0.045,
        max_leaf_nodes=15,
        l2_regularization=0.08,
        random_state=7,
    )
    model.fit(x_train, y)
    return pd.Series(model.predict(x_pred), index=pred["symbol"].values)


def backtest(config: BacktestConfig) -> dict:
    ensure_dirs()
    raw = load_panel(config.max_symbols)
    panel = add_features(raw, config.horizon)
    panel = panel[(panel["date"] >= pd.to_datetime(config.start) - pd.Timedelta(days=1200))]
    panel = panel[panel["date"] <= pd.to_datetime(config.end)]
    dates = sorted(panel.loc[panel["date"] >= pd.to_datetime(config.start), "date"].unique())
    if len(dates) < 80:
        raise ValueError("Not enough backtest dates.")

    regime = market_regime(config.start, config.end)
    risk_on = dict(zip(regime["date"], regime["risk_on"])) if not regime.empty else {}

    all_by_date = {d: x for d, x in panel.groupby("date")}
    daily_ret = panel.pivot(index="date", columns="symbol", values="close").pct_change().fillna(0)
    portfolio = pd.Series(0.0, index=pd.DatetimeIndex(dates), name="strategy")
    benchmark = daily_ret.mean(axis=1).reindex(portfolio.index).fillna(0)
    weights = pd.Series(dtype=float)
    holdings_log = []

    rebalance_dates = dates[:: config.rebalance_days]
    for i, date in enumerate(dates):
        date = pd.Timestamp(date)
        if not weights.empty and date in daily_ret.index:
            r = daily_ret.loc[date].reindex(weights.index).fillna(0)
            portfolio.loc[date] += float((weights * r).sum())

        if date in rebalance_dates:
            prev_weights = weights.copy()
            if config.market_filter and risk_on and not bool(risk_on.get(date, False)):
                weights = pd.Series(dtype=float)
            else:
                train_start = date - pd.Timedelta(days=int(config.train_window * 1.7))
                train_end = date - pd.Timedelta(days=config.horizon + 1)
                train = panel[(panel["date"] >= train_start) & (panel["date"] <= train_end)]
                today = all_by_date.get(date, pd.DataFrame())
                today = today[today["amount_ma20"] > today["amount_ma20"].quantile(0.35)] if not today.empty else today
                if len(train) >= config.min_train_rows and not today.empty:
                    scores = fit_predict(train, today)
                    picks = scores.sort_values(ascending=False).head(config.top_k)
                    if not picks.empty:
                        weights = pd.Series(1.0 / len(picks), index=picks.index)
                    else:
                        weights = pd.Series(dtype=float)
                else:
                    weights = pd.Series(dtype=float)
            turnover = weights.sub(prev_weights, fill_value=0).abs().sum()
            portfolio.loc[date] -= turnover * config.cost_bps / 10000.0
            holdings_log.append({"date": date.strftime("%Y-%m-%d"), "symbols": list(weights.index), "turnover": float(turnover)})

    equity = (1 + portfolio).cumprod()
    bench_equity = (1 + benchmark).cumprod()
    monthly = portfolio.resample("ME").apply(lambda s: (1 + s).prod() - 1)
    result = summarize(portfolio, benchmark, equity, monthly, config)
    result["holdings_log"] = holdings_log[-20:]

    stamp = f"{config.start}_{config.end}_k{config.top_k}_r{config.rebalance_days}"
    pd.DataFrame({"strategy": portfolio, "benchmark": benchmark, "equity": equity, "benchmark_equity": bench_equity}).to_csv(
        REPORT_DIR / f"equity_{stamp}.csv"
    )
    monthly.to_csv(REPORT_DIR / f"monthly_{stamp}.csv", header=["monthly_return"])
    with open(REPORT_DIR / f"summary_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    return result


def summarize(portfolio: pd.Series, benchmark: pd.Series, equity: pd.Series, monthly: pd.Series, config: BacktestConfig) -> dict:
    n = len(portfolio)
    total = float(equity.iloc[-1] - 1)
    ann = float(equity.iloc[-1] ** (252 / max(n, 1)) - 1)
    vol = float(portfolio.std() * math.sqrt(252))
    sharpe = float(ann / vol) if vol > 0 else 0.0
    dd = equity / equity.cummax() - 1
    max_dd = float(dd.min())
    win_month = float((monthly > 0).mean()) if len(monthly) else 0.0
    avg_month = float(monthly.mean()) if len(monthly) else 0.0
    months_over_10 = int((monthly > 0.10).sum())
    bench_total = float((1 + benchmark).cumprod().iloc[-1] - 1)
    return {
        "config": asdict(config),
        "total_return": total,
        "annual_return": ann,
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "avg_monthly_return": avg_month,
        "best_monthly_return": float(monthly.max()) if len(monthly) else 0.0,
        "worst_monthly_return": float(monthly.min()) if len(monthly) else 0.0,
        "months": int(len(monthly)),
        "months_over_10pct": months_over_10,
        "monthly_win_rate": win_month,
        "benchmark_total_return": bench_total,
    }


def cmd_backtest(args: argparse.Namespace) -> None:
    config = BacktestConfig(
        start=args.start,
        end=args.end,
        top_k=args.top_k,
        rebalance_days=args.rebalance_days,
        cost_bps=args.cost_bps,
        market_filter=not args.no_market_filter,
        max_symbols=args.max_symbols,
    )
    result = backtest(config)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def cmd_optimize(args: argparse.Namespace) -> None:
    rows = []
    for top_k in [8, 12, 16, 20, 30]:
        for rebalance_days in [3, 5, 7, 10]:
            config = BacktestConfig(
                start=args.start,
                end=args.end,
                top_k=top_k,
                rebalance_days=rebalance_days,
                cost_bps=args.cost_bps,
                market_filter=not args.no_market_filter,
                max_symbols=args.max_symbols,
            )
            try:
                result = backtest(config)
                rows.append({k: v for k, v in result.items() if k not in ["holdings_log", "config"]} | asdict(config))
                print(f"k={top_k} r={rebalance_days} ann={result['annual_return']:.2%} avg_m={result['avg_monthly_return']:.2%} dd={result['max_drawdown']:.2%}")
            except Exception as exc:
                print(f"k={top_k} r={rebalance_days} failed: {exc}")
    out = pd.DataFrame(rows).sort_values(["avg_monthly_return", "sharpe"], ascending=False)
    out.to_csv(REPORT_DIR / "optimization.csv", index=False)
    print(out.head(10).to_string(index=False))


def factor_score(today: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "momentum20":
        return today["ret20"] - 0.25 * today["ret5"]
    if mode == "momentum60_lowvol":
        return today["ret60"] - 0.5 * today["vol20"] - 0.2 * today["ret5"]
    if mode == "breakout":
        return today["ret20"] + 0.5 * today["ret60"] + 0.2 * np.log(today["amount_ma20"].clip(lower=1))
    raise ValueError(f"Unknown factor mode: {mode}")


def factor_backtest(config: BacktestConfig, mode: str) -> dict:
    raw = load_panel(config.max_symbols)
    panel = add_features(raw, config.horizon)
    panel = panel[(panel["date"] >= pd.to_datetime(config.start)) & (panel["date"] <= pd.to_datetime(config.end))]
    dates = sorted(panel["date"].unique())
    by_date = {d: x.set_index("symbol") for d, x in panel.groupby("date")}
    daily_ret = panel.pivot(index="date", columns="symbol", values="close").pct_change().fillna(0)

    portfolio = pd.Series(0.0, index=pd.DatetimeIndex(dates), name="strategy")
    benchmark = daily_ret.mean(axis=1).reindex(portfolio.index).fillna(0)
    weights = pd.Series(dtype=float)
    holdings_log = []

    for i, date in enumerate(dates):
        date = pd.Timestamp(date)
        if not weights.empty and date in daily_ret.index:
            portfolio.loc[date] += float((weights * daily_ret.loc[date].reindex(weights.index).fillna(0)).sum())
        if i % config.rebalance_days == 0:
            prev_weights = weights.copy()
            today = by_date.get(date, pd.DataFrame())
            if not today.empty:
                liquid = today["amount_ma20"] > today["amount_ma20"].quantile(0.25)
                scores = factor_score(today.loc[liquid], mode).replace([np.inf, -np.inf], np.nan).dropna()
                picks = scores.sort_values(ascending=False).head(config.top_k).index
                weights = pd.Series(1.0 / len(picks), index=picks) if len(picks) else pd.Series(dtype=float)
            else:
                weights = pd.Series(dtype=float)
            turnover = weights.sub(prev_weights, fill_value=0).abs().sum()
            portfolio.loc[date] -= turnover * config.cost_bps / 10000.0
            holdings_log.append({"date": date.strftime("%Y-%m-%d"), "symbols": list(weights.index), "turnover": float(turnover)})

    equity = (1 + portfolio).cumprod()
    monthly = portfolio.resample("ME").apply(lambda s: (1 + s).prod() - 1)
    result = summarize(portfolio, benchmark, equity, monthly, config)
    result["factor_mode"] = mode
    result["holdings_log"] = holdings_log[-20:]
    stamp = f"factor_{mode}_{config.start}_{config.end}_k{config.top_k}_r{config.rebalance_days}"
    pd.DataFrame({"strategy": portfolio, "benchmark": benchmark, "equity": equity}).to_csv(REPORT_DIR / f"equity_{stamp}.csv")
    monthly.to_csv(REPORT_DIR / f"monthly_{stamp}.csv", header=["monthly_return"])
    with open(REPORT_DIR / f"summary_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    return result


def cmd_factor(args: argparse.Namespace) -> None:
    config = BacktestConfig(
        start=args.start,
        end=args.end,
        top_k=args.top_k,
        rebalance_days=args.rebalance_days,
        cost_bps=args.cost_bps,
        max_symbols=args.max_symbols,
        market_filter=False,
    )
    result = factor_backtest(config, args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch")
    p.add_argument("--top-n", type=int, default=180)
    p.add_argument("--start", default="20220101")
    p.add_argument("--end", default="20260513")
    p.add_argument("--sleep", type=float, default=0.08)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("backtest")
    p.add_argument("--start", default="20230101")
    p.add_argument("--end", default="20260513")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--rebalance-days", type=int, default=5)
    p.add_argument("--cost-bps", type=float, default=18.0)
    p.add_argument("--max-symbols", type=int, default=180)
    p.add_argument("--no-market-filter", action="store_true")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("optimize")
    p.add_argument("--start", default="20230101")
    p.add_argument("--end", default="20260513")
    p.add_argument("--cost-bps", type=float, default=18.0)
    p.add_argument("--max-symbols", type=int, default=180)
    p.add_argument("--no-market-filter", action="store_true")
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("factor")
    p.add_argument("--start", default="20230101")
    p.add_argument("--end", default="20260513")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--rebalance-days", type=int, default=5)
    p.add_argument("--cost-bps", type=float, default=18.0)
    p.add_argument("--max-symbols", type=int, default=40)
    p.add_argument("--mode", choices=["momentum20", "momentum60_lowvol", "breakout"], default="momentum20")
    p.set_defaults(func=cmd_factor)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
