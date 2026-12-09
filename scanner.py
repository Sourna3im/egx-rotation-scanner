import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import gspread
from google.oauth2.service_account import Credentials

TICKERS = [
    "COMI.CA", "TMGH.CA", "SWDY.CA", "EFID.CA", "FWRY.CA",
    "EFIH.CA", "JUFO.CA", "LCSW.CA", "ETEL.CA", "HRHO.CA",
    "ABUK.CA", "MFPC.CA", "ORWE.CA", "ORAS.CA", "EAST.CA",
    "PHDC.CA", "HELI.CA", "SKPC.CA", "AMOC.CA", "CLHO.CA"
]
SHEET_NAME = os.environ.get("SHEET_NAME", "EGX_Scanner_Data")
TAB_NAME = os.environ.get("TAB_NAME", "Signals_Latest")

def main():
    raw = yf.download(TICKERS, period="2y", auto_adjust=True, progress=False)
    close = raw["Close"].dropna(axis=1, thresh=150).ffill()
    rets = close.pct_change().fillna(0.0)

    roc60 = close.pct_change(60)
    roc120 = close.pct_change(120)
    vol20 = rets.rolling(20).std().replace(0, np.nan)
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rsi14 = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    score_blend = (0.5 * roc60 + 0.5 * roc120) / vol20

    sa_json = os.environ["GCP_SERVICE_ACCOUNT_JSON"]
    sa_info = json.loads(sa_json)
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_info(sa_info, scopes=scopes)
    gc = gspread.authorize(creds)

    sh = gc.open(SHEET_NAME)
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
    sync_time = str(close.index[-1].date())

    out_rows = [["Ticker", "Close", "EMA50", "AboveEMA50", "Mom60Pct", "Mom120Pct", "RSI14", "BlendScore", "Rank", "UpdatedAt"]]
    ranked_tickers = list(latest_scr.dropna().sort_values(ascending=False).index)

    for idx, t in enumerate(ranked_tickers, start=1):
        c_val = float(latest_close[t])
        e_val = float(latest_ema50[t])
        m60 = float(latest_r60[t]) if not np.isnan(latest_r60[t]) else 0.0
        m120 = float(latest_r120[t]) if not np.isnan(latest_r120[t]) else 0.0
        rsi_v = float(latest_rsi[t]) if not np.isnan(latest_rsi[t]) else 50.0
        scr_v = float(latest_scr[t])
        out_rows.append([
            t, round(c_val, 4), round(e_val, 4), bool(c_val > e_val),
            round(m60, 2), round(m120, 2), round(rsi_v, 2), round(scr_v, 4),
            idx, sync_time
        ])

    ws.clear()
    ws.update(range_name="A1", values=out_rows)
    print(f"Synced {len(out_rows)-1} tickers as of {sync_time}")

if __name__ == "__main__":
    main()