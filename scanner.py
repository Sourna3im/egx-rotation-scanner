import os
import json
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import gspread
from google.oauth2.service_account import Credentials

DEFAULT_TICKERS = [
    "COMI.CA", "TMGH.CA", "SWDY.CA", "EFID.CA", "FWRY.CA",
    "EFIH.CA", "JUFO.CA", "LCSW.CA", "ETEL.CA", "HRHO.CA",
    "ABUK.CA", "MFPC.CA", "ORWE.CA", "ORAS.CA", "EAST.CA",
    "PHDC.CA", "HELI.CA", "SKPC.CA", "AMOC.CA", "CLHO.CA"
]
SHEET_NAME = os.environ.get("SHEET_NAME", "EGX_Scanner_Data")
TAB_NAME = os.environ.get("TAB_NAME", "Signals_Latest")
UNIVERSE_TAB = os.environ.get("UNIVERSE_TAB", "Universe")


def load_or_seed_universe(sh):
    try:
        uni_ws = sh.worksheet(UNIVERSE_TAB)
    except gspread.WorksheetNotFound:
        uni_ws = sh.add_worksheet(title=UNIVERSE_TAB, rows=100, cols=3)

    col_vals = [v.strip().upper() for v in uni_ws.col_values(1) if v and v.strip()]
    tickers = [v for v in col_vals if v != "TICKER" and v.endswith(".CA")]

    if not tickers:
        seed_rows = [["Ticker"]] + [[t] for t in DEFAULT_TICKERS]
        uni_ws.clear()
        uni_ws.update(range_name="A1", values=seed_rows)
        return DEFAULT_TICKERS

    return tickers


def compute_rsi14(close_df):
    delta = close_df.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()

    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return pd.DataFrame(rsi, index=close_df.index, columns=close_df.columns)


def main():
    sa_json = os.environ["GCP_SERVICE_ACCOUNT_JSON"]
    sa_info = json.loads(sa_json)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(sa_info, scopes=scopes)
    gc = gspread.authorize(creds)

    sh = gc.open(SHEET_NAME)
    tickers = load_or_seed_universe(sh)

    raw = yf.download(tickers, period="2y", auto_adjust=True, progress=False)
    if raw.empty or "Close" not in raw:
        raise RuntimeError("Yahoo Finance returned no Close data; aborting sheet overwrite.")

    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    close = close.dropna(axis=1, thresh=150).ffill()

    if close.empty:
        raise RuntimeError("No tickers met the 150-bar minimum history threshold.")

    rets = close.pct_change().fillna(0.0)
    roc60 = close.pct_change(60)
    roc120 = close.pct_change(120)
    vol20 = rets.rolling(20).std().replace(0, np.nan)
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi14 = compute_rsi14(close)

    score_blend = (0.5 * roc60 + 0.5 * roc120) / vol20

    try:
        ws = sh.worksheet(TAB_NAME)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=TAB_NAME, rows=100, cols=12)

    latest_close = close.iloc[-1]
    latest_ema50 = ema50.iloc[-1]
    latest_r60 = roc60.iloc[-1] * 100.0
    latest_r120 = roc120.iloc[-1] * 100.0
    latest_rsi = rsi14.iloc[-1]
    latest_scr = score_blend.iloc[-1]

    bar_date = str(close.index[-1].date())
    cairo_now = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%H:%M:%S")
    sync_time = f"{bar_date} ({cairo_now} Cairo)"

    out_rows = [[
        "Ticker", "Close", "EMA50", "AboveEMA50",
        "Mom60Pct", "Mom120Pct", "RSI14", "BlendScore", "Rank", "UpdatedAt"
    ]]
    ranked_tickers = list(latest_scr.dropna().sort_values(ascending=False).index)

    for idx, t in enumerate(ranked_tickers, start=1):
        c_val = float(latest_close[t])
        e_val = float(latest_ema50[t])
        m60 = float(latest_r60[t]) if not np.isnan(latest_r60[t]) else 0.0
        m120 = float(latest_r120[t]) if not np.isnan(latest_r120[t]) else 0.0
        rsi_v = float(latest_rsi[t]) if not np.isnan(latest_rsi[t]) else 50.0
        scr_v = float(latest_scr[t])
        out_rows.append([
            t,
            round(c_val, 4),
            round(e_val, 4),
            bool(c_val > e_val),
            round(m60, 2),
            round(m120, 2),
            round(rsi_v, 2),
            round(scr_v, 4),
            idx,
            sync_time,
        ])

    if len(out_rows) <= 1:
        raise RuntimeError("No ranked tickers generated; keeping existing Signals_Latest rows.")

    ws.clear()
    ws.update(range_name="A1", values=out_rows)
    print(f"Synced {len(out_rows) - 1} tickers as of {sync_time}")


if __name__ == "__main__":
    main()
