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
CONFIG_TAB = os.environ.get("CONFIG_TAB", "Config")
ENV_TAB_NAME = os.environ.get("TAB_NAME", "Signals_Latest")
ENV_UNIVERSE_TAB = os.environ.get("UNIVERSE_TAB", "Universe")
ENV_MIN_ADV20_EGP = float(os.environ.get("MIN_ADV20_EGP", "5000000"))
ENV_MIN_HISTORY_BARS = int(os.environ.get("MIN_HISTORY_BARS", "150"))
ENV_HISTORY_PERIOD = os.environ.get("HISTORY_PERIOD", "2y")
ENV_TIMEZONE = os.environ.get("TIMEZONE", "Africa/Cairo")


def parse_float(val, default):
    try:
        if val is None or str(val).strip() == "":
            return default
        cleaned = str(val).strip().replace(",", "").replace(" ", "")
        return float(cleaned)
    except (ValueError, TypeError):
        return default


def parse_int(val, default):
    try:
        if val is None or str(val).strip() == "":
            return default
        cleaned = str(val).strip().replace(",", "").replace(" ", "")
        return int(float(cleaned))
    except (ValueError, TypeError):
        return default


def load_sheet_config(sh):
    """Reads scanner settings from the Config tab with safe fallbacks."""
    settings = {
        "SIGNALS_TAB": ENV_TAB_NAME,
        "UNIVERSE_TAB": ENV_UNIVERSE_TAB,
        "MIN_ADV20_EGP": ENV_MIN_ADV20_EGP,
        "MIN_HISTORY_BARS": ENV_MIN_HISTORY_BARS,
        "HISTORY_PERIOD": ENV_HISTORY_PERIOD,
        "TIMEZONE": ENV_TIMEZONE,
    }

    try:
        cfg_ws = sh.worksheet(CONFIG_TAB)
    except gspread.WorksheetNotFound:
        print(f"Config tab '{CONFIG_TAB}' not found; using default/env settings.")
        return settings

    rows = cfg_ws.get_all_values()
    raw_map = {}
    for row in rows[1:]:
        if len(row) >= 2:
            k = str(row[0]).strip()
            v = str(row[1]).strip()
            if k and not k.startswith("[") and not k.startswith("=") and not k.startswith("#") and v != "":
                raw_map[k] = v

    if "SIGNALS_TAB" in raw_map:
        settings["SIGNALS_TAB"] = raw_map["SIGNALS_TAB"]
    if "UNIVERSE_TAB" in raw_map:
        settings["UNIVERSE_TAB"] = raw_map["UNIVERSE_TAB"]
    if "MIN_ADV20_EGP" in raw_map:
        settings["MIN_ADV20_EGP"] = max(0.0, parse_float(raw_map["MIN_ADV20_EGP"], ENV_MIN_ADV20_EGP))
    if "MIN_HISTORY_BARS" in raw_map:
        settings["MIN_HISTORY_BARS"] = max(60, parse_int(raw_map["MIN_HISTORY_BARS"], ENV_MIN_HISTORY_BARS))
    if "HISTORY_PERIOD" in raw_map:
        settings["HISTORY_PERIOD"] = raw_map["HISTORY_PERIOD"]
    if "TIMEZONE" in raw_map:
        settings["TIMEZONE"] = raw_map["TIMEZONE"]

    return settings


def load_or_seed_universe(sh, universe_tab):
    try:
        uni_ws = sh.worksheet(universe_tab)
    except gspread.WorksheetNotFound:
        uni_ws = sh.add_worksheet(title=universe_tab, rows=120, cols=3)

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
    cfg = load_sheet_config(sh)

    signals_tab = cfg["SIGNALS_TAB"]
    universe_tab = cfg["UNIVERSE_TAB"]
    min_adv20_egp = cfg["MIN_ADV20_EGP"]
    min_history_bars = cfg["MIN_HISTORY_BARS"]
    history_period = cfg["HISTORY_PERIOD"]
    tz_name = cfg["TIMEZONE"]

    print(
        f"Loaded Config -> Universe: '{universe_tab}', Signals: '{signals_tab}', "
        f"MIN_ADV20_EGP: {min_adv20_egp:,.0f}, MIN_HISTORY_BARS: {min_history_bars}, "
        f"HISTORY_PERIOD: '{history_period}', TIMEZONE: '{tz_name}'"
    )

    tickers = load_or_seed_universe(sh, universe_tab)

    raw = yf.download(tickers, period=history_period, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data; aborting sheet overwrite.")

    close = extract_field(raw, "Close", tickers[0]).dropna(axis=1, thresh=min_history_bars).ffill()
    if close.empty:
        raise RuntimeError(f"No tickers met the {min_history_bars}-bar minimum history threshold.")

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
        ws = sh.worksheet(signals_tab)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=signals_tab, rows=120, cols=12)

    latest_close = close.iloc[-1]
    latest_ema50 = ema50.iloc[-1]
    latest_r60 = roc60.iloc[-1] * 100.0
    latest_r120 = roc120.iloc[-1] * 100.0
    latest_rsi = rsi14.iloc[-1]
    latest_scr = score_blend.iloc[-1]
    latest_adv20 = adv20_egp.iloc[-1]

    try:
        tz = ZoneInfo(tz_name)
        tz_label = tz_name.split("/")[-1].replace("_", " ")
    except Exception:
        tz = ZoneInfo("Africa/Cairo")
        tz_label = "Cairo"

    bar_date = str(close.index[-1].date())
    local_now = datetime.now(tz).strftime("%H:%M:%S")
    sync_time = f"{bar_date} ({local_now} {tz_label})"

    out_rows = [[
        "Ticker", "Close", "EMA50", "AboveEMA50",
        "Mom60Pct", "Mom120Pct", "RSI14", "BlendScore", "Rank", "UpdatedAt"
    ]]

    ranked_tickers = list(latest_scr.dropna().sort_values(ascending=False).index)
    filtered_low_adv = []
    rank_num = 0

    for t in ranked_tickers:
        adv_val = float(latest_adv20[t]) if not np.isnan(latest_adv20[t]) else 0.0
        if adv_val < min_adv20_egp:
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
            f"No tickers passed the >= {min_adv20_egp:,.0f} EGP ADV20 filter; keeping existing {signals_tab}."
        )

    ws.clear()
    ws.update(range_name="A1", values=out_rows)

    missing_hist = sorted(set(tickers) - set(close.columns))
    print(f"Synced {len(out_rows) - 1}/{len(tickers)} liquid tickers as of {sync_time}")
    if missing_hist:
        print(f"Dropped (<{min_history_bars} bars): {', '.join(missing_hist)}")
    if filtered_low_adv:
        print(f"Filtered (<{min_adv20_egp / 1e6:.1f}M EGP ADV20): {', '.join(filtered_low_adv)}")


if __name__ == "__main__":
    main()
