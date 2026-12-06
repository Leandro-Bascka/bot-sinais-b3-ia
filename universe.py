"""
Universo de ativos da B3: leitura da lista (tickers.txt), download em lotes e filtro de liquidez.
"""
import os
import time

import pandas as pd

COLS = ["Open", "High", "Low", "Close", "Volume"]


def normalize(items):
    out, seen = [], set()
    for x in items:
        t = x.strip().upper()
        if not t:
            continue
        if "." not in t:
            t += ".SA"
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def read_tickers(path=None):
    """TICKERS (env) tem prioridade; senao le tickers.txt (um por linha, # comentario)."""
    env = os.getenv("TICKERS")
    if env:
        return normalize(env.replace(" ", ",").split(","))
    path = path or os.getenv("TICKERS_FILE", "tickers.txt")
    if not os.path.exists(path):
        return []
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                items += line.replace(",", " ").split()
    return normalize(items)


def _clean(df):
    if df is None or not set(COLS).issubset(df.columns):
        return None
    df = df[COLS].dropna()
    if df.empty:
        return None
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def split_download(raw, batch):
    """Separa o retorno do yf.download (varios tickers) em um DataFrame por ticker."""
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        for t in batch:
            if t in level0:
                d = _clean(raw[t])
                if d is not None:
                    out[t] = d
    elif len(batch) == 1:
        d = _clean(raw)
        if d is not None:
            out[batch[0]] = d
    return out


def download_many(tickers, period="5y", batch=40, pause=1.5, retries=2):
    """Baixa candles diarios em lotes (evita bloqueio do Yahoo). Retorna {ticker: DataFrame}."""
    import yfinance as yf

    out = {}
    n_batches = (len(tickers) + batch - 1) // batch
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        got = {}
        for attempt in range(retries + 1):
            try:
                raw = yf.download(
                    chunk, period=period, interval="1d", auto_adjust=True,
                    group_by="ticker", threads=True, progress=False,
                )
                got = split_download(raw, chunk)
                break
            except Exception as e:
                print(f"[aviso] lote {i // batch + 1} falhou ({e}); tentativa {attempt + 1}")
                time.sleep(3 * (attempt + 1))
        out.update(got)
        print(f"lote {i // batch + 1}/{n_batches}: {len(got)}/{len(chunk)} ativos com dados")
        time.sleep(pause)
    return out


def fin_volume(df, window=60):
    """Volume financeiro diario mediano (R$) nos ultimos `window` candles."""
    return float((df["Close"] * df["Volume"]).tail(window).median())


def is_liquid(df, min_fin=None, min_bars=260):
    min_fin = float(os.getenv("MIN_FIN_VOL", "5000000")) if min_fin is None else min_fin
    return len(df) >= min_bars and fin_volume(df) >= min_fin
