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
    # Core 20
    "COMI.CA", "TMGH.CA", "SWDY.CA", "EFID.CA", "FWRY.CA",
    "EFIH.CA", "JUFO.CA", "LCSW.CA", "ETEL.CA", "HRHO.CA",
    "ABUK.CA", "MFPC.CA", "ORWE.CA", "ORAS.CA", "EAST.CA",
    "PHDC.CA", "HELI.CA", "SKPC.CA", "AMOC.CA", "CLHO.CA",
    # Remaining Liquid EGX 30
    "ADIB.CA", "EGAL.CA", "ALCN.CA", "BTFH.CA", "GBCO.CA",
    "ORHD.CA", "EMFD.CA", "CCAP.CA", "MCQE.CA", "ISPH.CA",
    "RAYA.CA", "RMDA.CA",
    # Liquid EGX 70 / EGX 100 (MNHD.CA & EFIC.CA replacing ACTF.CA & VLMR.CA)
    "CIEB.CA", "HDBK.CA", "EXPA.CA", "OCDI.CA", "PRDC.CA",
    "EGCH.CA", "PHAR.CA", "MTIE.CA", "ATLC.CA", "OIH.CA",
    "ARCC.CA", "ASCM.CA", "POUL.CA", "DSCW.CA", "CSAG.CA",
    "MPRC.CA", "MNHD.CA", "EFIC.CA",
]

SHEET_NAME = os.environ.get("SHEET_NAME", "EGX_Scanner_Data")
TAB_NAME = os.environ.get("TAB_NAME", "Signals_Latest")
UNIVERSE_TAB = os.environ.get("UNIVERSE_TAB", "Universe")
MIN_ADV20_EGP = float(os.environ.get("MIN_ADV20_EGP", "5000000"))
MIN_HISTORY_BARS = int(os.environ.get("MIN_HISTORY_BARS", "150"))


def load_or_seed_universe(sh):
    try:
        uni_ws = sh.worksheet(UNIVERSE_TAB)
    except gspread.WorksheetNotFound:
        uni_ws = sh.add_worksheet(title=UNIVERSE_TAB, rows=120, cols=3)

    col_vals = [v.strip().upper() for v in uni_ws.col_values(1) if v and v.strip()]
    tickers = list(dict.fromkeys(v for v in col_vals if v != "TICKER" and v.endswith(".CA")))

    if not tickers:
        seed_rows = [["Ticker"]] + [[t] for t in DEFAULT_TICKERS]
        uni_ws.clear()
        uni_ws.update(range_name="A1", values=seed_rows)
        return DEFAULT_TICKERS

    return tickers


def extract_field(raw_df, field, fallback_name):
    if isinstance(raw_df.columns, pd.MultiIndex):
        if field in raw_df.columns.get_level_values(0):
            out = raw_df[field].copy()
        elif field in raw_df.columns.get_level_values(1):
            out = raw_df.xs(field, axis=1, level=1).copy()
        else:
            raise KeyError(f"Field '{field}' not found in Yahoo Finance download.")
    else:
        if field not in raw_df.columns:
            raise KeyError(f"Field '{field}' not found in Yahoo Finance download.")
        out = raw_df[field].copy()

    if isinstance(out, pd.Series):
        out = out.to_frame(name=fallback_name)
    return out


def compute_rsi14(close_df):
    delta = close_df.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()

    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = np.where(loss == 0, np.where(gain > 0, 100.0, 50.0), rsi)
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
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data; aborting sheet overwrite.")

    close = extract_field(raw, "Close", tickers[0]).dropna(axis=1, thresh=MIN_HISTORY_BARS).ffill()
    if close.empty:
        raise RuntimeError(f"No tickers met the {MIN_HISTORY_BARS}-bar minimum history threshold.")

    vol = extract_field(raw, "Volume", tickers[0]).reindex(columns=close.columns).fillna(0.0)
    adv20_egp = (close * vol).rolling(20).mean()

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
        ws = sh.add_worksheet(title=TAB_NAME, rows=120, cols=12)

    latest_close = close.iloc[-1]
    latest_ema50 = ema50.iloc[-1]
    latest_r60 = roc60.iloc[-1] * 100.0
    latest_r120 = roc120.iloc[-1] * 100.0
    latest_rsi = rsi14.iloc[-1]
    latest_scr = score_blend.iloc[-1]
    latest_adv20 = adv20_egp.iloc[-1]

    bar_date = str(close.index[-1].date())
    cairo_now = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%H:%M:%S")
    sync_time = f"{bar_date} ({cairo_now} Cairo)"

    out_rows = [[
        "Ticker", "Close", "EMA50", "AboveEMA50",
        "Mom60Pct", "Mom120Pct", "RSI14", "BlendScore", "Rank", "UpdatedAt"
    ]]

    ranked_tickers = list(latest_scr.dropna().sort_values(ascending=False).index)
    filtered_low_adv = []
    rank_num = 0

    for t in ranked_tickers:
        adv_val = float(latest_adv20[t]) if not np.isnan(latest_adv20[t]) else 0.0
        if adv_val < MIN_ADV20_EGP:
            filtered_low_adv.append(t)
            continue

        rank_num += 1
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
            rank_num,
            sync_time,
        ])

    if len(out_rows) <= 1:
        raise RuntimeError(
            f"No tickers passed the >= {MIN_ADV20_EGP:,.0f} EGP ADV20 filter; keeping existing Signals_Latest."
        )

    ws.clear()
    ws.update(range_name="A1", values=out_rows)

    missing_hist = sorted(set(tickers) - set(close.columns))
    print(f"Synced {len(out_rows) - 1}/{len(tickers)} liquid tickers as of {sync_time}")
    if missing_hist:
        print(f"Dropped (<{MIN_HISTORY_BARS} bars): {', '.join(missing_hist)}")
    if filtered_low_adv:
        print(f"Filtered (<{MIN_ADV20_EGP / 1e6:.1f}M EGP ADV20): {', '.join(filtered_low_adv)}")


if __name__ == "__main__":
    main()
