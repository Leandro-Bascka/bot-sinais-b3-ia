"""
Bot de sinais: rompimento/continuacao de alta com volume (PETR4 e outros).

Uso:
  python signal_bot.py                 # checa o ultimo candle diario fechado e avisa no Telegram
  python signal_bot.py --backtest      # simula o gatilho no historico (sem Telegram)
  python signal_bot.py --test-telegram # envia mensagem de teste
Variaveis de ambiente:
  TELEGRAM_TOKEN, TELEGRAM_CHAT_ID  (obrigatorias para enviar alertas)
  TICKERS="PETR4.SA,VALE3.SA"       (opcional, padrao PETR4.SA)
  FORCE=1                           (ignora a checagem de "candle de hoje")
Aviso: ferramenta de apoio a decisao. Nao e recomendacao de investimento.
"""
import argparse
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# ----------------------------- PARAMETROS ---------------------------------
P = {
    "ema_fast": 34,          # media do seu indicador (EMA 34)
    "ema_trend": 200,        # media longa (filtro opcional)
    "vol_window": 20,        # janela da media de volume
    "rvol_min": 1.5,         # volume relativo minimo (1.5x a media)
    "close_pos_min": 0.70,   # fecha no terco superior do candle
    "adx_min": 20,           # forca de tendencia minima
    "cross_lookback": 3,     # rompimento da EMA nos ultimos N candles
    "use_ema200_filter": False,  # True = so compra acima da EMA200
    "atr_period": 14,
    "atr_stop_mult": 1.5,    # stop = fechamento - 1.5 x ATR
    "rr_target": 2.0,        # alvo = 2R
    "max_hold": 10,          # backtest: saida a mercado apos N candles
    "cand_rvol_min": 1.2,    # IA: candidato = candle verde acima da EMA34 com RVOL >= 1.2
    # --- gatilho "INICIO DE MOVIMENTO" (volume e preco comecando a subir) ---
    "use_early": True,       # False = desliga este gatilho
    "early_vol3_min": 1.2,   # media do volume dos 3 ultimos dias >= 1.2x a media dos 20 anteriores
    "early_min_gain": 0.01,  # preco subiu pelo menos 1% nos ultimos 3 candles
    "early_ema_tol": 0.99,   # fechamento acima de 99% da EMA34 (pode estar prestes a romper)
    "early_max_ext_atr": 2.5,  # nao esticado: ate 2.5 ATR acima da EMA34
    "early_updown_min": 1.3,   # volume dos dias de alta / dias de baixa (10 dias) >= 1.3 (acumulacao)
}

KIND_LABEL = {
    "rompimento": "Rompimento da EMA34 com volume",
    "continuacao": "Continuacao de alta com volume",
    "inicio": "Inicio de movimento (volume e preco subindo)",
    "candidato": "Alta com volume acima da EMA34",
}


def signal_kind(row) -> str:
    """Classifica o sinal de um candle (prioridade: rompimento > continuacao > inicio)."""
    if row["sig_breakout"]:
        return "rompimento"
    if row["sig_continuation"]:
        return "continuacao"
    if row["sig_early"]:
        return "inicio"
    return "candidato"
BRT = ZoneInfo("America/Sao_Paulo")


# ----------------------------- INDICADORES --------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]

    d["ema_fast"] = c.ewm(span=P["ema_fast"], adjust=False).mean()
    d["ema_trend"] = c.ewm(span=P["ema_trend"], adjust=False).mean()

    # volume relativo: volume de hoje / media dos N candles ANTERIORES
    d["rvol"] = v / v.rolling(P["vol_window"]).mean().shift(1)

    # posicao do fechamento dentro do candle (1 = fechou na maxima)
    rng = (h - l).replace(0, np.nan)
    d["close_pos"] = (c - l) / rng

    # ATR e ADX (suavizacao de Wilder)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    a = 1 / P["atr_period"]
    d["atr"] = tr.ewm(alpha=a, adjust=False).mean()

    up, down = h.diff(), -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=d.index).ewm(alpha=a, adjust=False).mean() / d["atr"]
    minus_di = 100 * pd.Series(minus_dm, index=d.index).ewm(alpha=a, adjust=False).mean() / d["atr"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["plus_di"], d["minus_di"] = plus_di, minus_di
    d["adx"] = dx.ewm(alpha=a, adjust=False).mean()

    # volume subindo: media dos 3 ultimos dias vs media dos 20 dias anteriores a esses 3
    d["vol3"] = v.rolling(3).mean()
    d["vol3_ratio"] = d["vol3"] / v.rolling(P["vol_window"]).mean().shift(3)
    # acumulacao: volume dos dias de alta / volume dos dias de baixa (10 candles)
    up_vol = v.where(c > prev_c, 0.0).rolling(10).sum()
    dn_vol = v.where(c < prev_c, 0.0).rolling(10).sum()
    d["updown_vol"] = (up_vol / dn_vol.replace(0, np.nan)).clip(upper=10)
    return d


# ------------------------------- GATILHO ----------------------------------
def add_signals(d: pd.DataFrame) -> pd.DataFrame:
    c = d["Close"]
    green = c > d["Open"]
    above = c > d["ema_fast"]

    # base: candle verde forte, com volume e tendencia confirmada
    base = (
        green
        & above
        & (d["close_pos"] >= P["close_pos_min"])
        & (d["rvol"] >= P["rvol_min"])
        & (d["adx"] >= P["adx_min"])
        & (d["plus_di"] > d["minus_di"])
    )
    if P["use_ema200_filter"]:
        base &= c > d["ema_trend"]

    # A) ROMPIMENTO: estava abaixo da EMA34 nos ultimos N candles e agora fechou acima
    was_below = (c <= d["ema_fast"]).shift(1).rolling(P["cross_lookback"]).max().eq(1)
    breakout = base & was_below

    # B) CONTINUACAO: 2 fechamentos crescentes + EMA34 subindo
    rising = (c > c.shift(1)) & (c.shift(1) > c.shift(2))
    ema_up = d["ema_fast"] > d["ema_fast"].shift(3)
    continuation = base & rising & ema_up & ~breakout

    d["sig_breakout"] = breakout.fillna(False)
    d["sig_continuation"] = continuation.fillna(False)

    # C) INICIO DE MOVIMENTO: volume crescendo + preco subindo, ainda perto da EMA34.
    #    Pega o movimento mais cedo que A/B (nao exige candle de volume gigante nem ADX alto).
    vol_up = (d["vol3_ratio"] >= P["early_vol3_min"]) & (d["vol3"] > d["vol3"].shift(3))
    price_up = (
        green
        & ((c / c.shift(3) - 1) >= P["early_min_gain"])
        & (d["close_pos"] >= 0.5)
        & (c > d["ema_fast"] * P["early_ema_tol"])
    )
    not_extended = (c - d["ema_fast"]) <= P["early_max_ext_atr"] * d["atr"]
    accumulation = d["updown_vol"] >= P["early_updown_min"]
    momentum = d["plus_di"] > d["plus_di"].shift(3)       # forca compradora crescendo
    early = vol_up & price_up & not_extended & accumulation & momentum
    if P["use_ema200_filter"]:
        early &= c > d["ema_trend"]
    if not P["use_early"]:
        early &= False
    early = early & ~breakout & ~continuation

    d["sig_early"] = early.fillna(False)
    d["signal"] = d["sig_breakout"] | d["sig_continuation"] | d["sig_early"]

    # candidato (mais amplo que o sinal): a IA decide quais valem a pena
    d["candidate"] = ((green & above & (d["rvol"] >= P["cand_rvol_min"])) | d["sig_early"]).fillna(False)
    return d


def trade_levels(row) -> dict:
    entry = float(row["Close"])
    risk = P["atr_stop_mult"] * float(row["atr"])
    stop = entry - risk
    return {
        "entry": entry,
        "stop": stop,
        "target": entry + P["rr_target"] * risk,
        "target3": entry + 3 * risk,
        "risk_pct": 100 * risk / entry,
    }


# ------------------------------- DADOS ------------------------------------
def load_data(ticker: str, period="3y") -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"Sem dados para {ticker}")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


# ------------------------------ TELEGRAM ----------------------------------
def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_TOKEN")
    # aceita varios destinos separados por virgula (ex.: "123456789,-1001234567890")
    chats = [c.strip() for c in os.getenv("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]
    if not token or not chats:
        print("[aviso] TELEGRAM_TOKEN/TELEGRAM_CHAT_ID nao definidos. Mensagem:\n" + text)
        return
    for chat in chats:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": text, "parse_mode": "HTML"},
            timeout=30,
        )
        if not r.ok:  # nao usa raise_for_status: o erro incluiria a URL com o token
            print(f"[erro] Telegram (destino {chat}): HTTP {r.status_code} - {r.text[:200]}")


def format_message(ticker: str, row, kind: str, prob=None) -> str:
    lv = trade_levels(row)
    nome = ticker.replace(".SA", "")
    prob_line = f"🤖 Probabilidade (IA): {prob:.0%}\n" if prob is not None else ""
    return (
        f"🟢 <b>SINAL DE COMPRA — {nome}</b>\n"
        f"Tipo: {kind}\n"
        f"{prob_line}"
        f"Data: {row.name:%d/%m/%Y}\n\n"
        f"Fechamento: R$ {lv['entry']:.2f}\n"
        f"Volume relativo: {row['rvol']:.2f}x\n"
        f"ADX: {row['adx']:.1f} | +DI {row['plus_di']:.1f} / -DI {row['minus_di']:.1f}\n"
        f"EMA34: R$ {row['ema_fast']:.2f}\n\n"
        f"🛑 Stop: R$ {lv['stop']:.2f} (-{lv['risk_pct']:.1f}%)\n"
        f"🎯 Alvo 2R: R$ {lv['target']:.2f}\n"
        f"🎯 Alvo 3R: R$ {lv['target3']:.2f}\n\n"
        f"<i>Apoio a decisao, nao e recomendacao de investimento.</i>"
    )


# ------------------------------ BACKTEST ----------------------------------
def backtest(d: pd.DataFrame, col: str = "signal") -> pd.DataFrame:
    rows = []
    idx = list(d.index)
    for i in np.where(d[col].values)[0]:
        if i + 1 >= len(d):
            continue  # sinal do ultimo candle: ainda sem resultado
        sig = d.iloc[i]
        entry = float(d.iloc[i + 1]["Open"])  # entrada na abertura seguinte
        risk = P["atr_stop_mult"] * float(sig["atr"])
        stop, target = entry - risk, entry + P["rr_target"] * risk
        r_result, exit_reason = None, "tempo"
        last = min(i + P["max_hold"], len(d) - 1)
        for j in range(i + 1, last + 1):
            bar = d.iloc[j]
            if bar["Low"] <= stop:          # conservador: stop antes do alvo
                r_result, exit_reason = -1.0, "stop"
                break
            if bar["High"] >= target:
                r_result, exit_reason = P["rr_target"], "alvo"
                break
        if r_result is None:
            r_result = (float(d.iloc[last]["Close"]) - entry) / risk
        rows.append({
            "data": idx[i].date(),
            "tipo": signal_kind(sig),
            "entrada": round(entry, 2),
            "saida": exit_reason,
            "R": round(r_result, 2),
        })
    return pd.DataFrame(rows)


def run_backtest(tickers):
    for t in tickers:
        d = add_signals(add_indicators(load_data(t, period="5y")))
        res = backtest(d)
        print(f"\n===== {t} =====")
        if res.empty:
            print("Nenhum sinal no periodo.")
            continue
        print(res.tail(15).to_string(index=False))
        wins = (res["R"] > 0).mean() * 100
        print(
            f"\nSinais: {len(res)} | Acerto: {wins:.0f}% | "
            f"R medio: {res['R'].mean():.2f} | R total: {res['R'].sum():.1f}"
        )
        print("(sem custos/slippage; resultado passado nao garante futuro)")


# -------------------------------- MAIN ------------------------------------
def run_live(tickers):
    today = datetime.now(BRT).date()
    force = os.getenv("FORCE") == "1"

    # IA: se existir model.joblib, ela filtra os candidatos pela probabilidade
    ml, bundle = None, None
    if os.getenv("USE_ML", "1") == "1":
        try:
            import ml_model as ml
            bundle = ml.load_model()
        except Exception as e:
            print(f"[aviso] IA indisponivel ({e}); usando so as regras.")
    print("Modo:", "IA + regras" if bundle else "somente regras")

    for t in tickers:
        d = add_signals(add_indicators(load_data(t, period="2y")))
        last = d.iloc[-1]
        if last.name.date() != today and not force:
            print(f"{t}: ultimo candle e {last.name.date()} (nao e hoje; feriado/pregao fechado). Pulando.")
            continue
        kind = KIND_LABEL[signal_kind(last)]

        if bundle is not None:
            if not last["candidate"]:
                print(f"{t}: sem candidato ({last.name.date()}) | RVOL {last['rvol']:.2f}")
                continue
            prob = ml.score_last(bundle, d)
            thr = float(os.getenv("ML_THRESHOLD", bundle["threshold"]))
            if prob is not None and prob >= thr:
                send_telegram(format_message(t, last, kind, prob))
                print(f"{t}: SINAL enviado (prob {prob:.0%} >= {thr:.0%}).")
            else:
                print(f"{t}: candidato descartado pela IA (prob {prob if prob is None else round(prob, 2)} < {thr:.2f}).")
        elif last["signal"]:
            send_telegram(format_message(t, last, kind))
            print(f"{t}: SINAL enviado.")
        else:
            print(f"{t}: sem sinal ({last.name.date()}) | RVOL {last['rvol']:.2f} | ADX {last['adx']:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    args = ap.parse_args()
    tickers = [t.strip() for t in os.getenv("TICKERS", "PETR4.SA").split(",") if t.strip()]

    if args.test_telegram:
        send_telegram("✅ Bot de sinais conectado ao Telegram.")
    elif args.backtest:
        run_backtest(tickers)
    else:
        run_live(tickers)


if __name__ == "__main__":
    sys.exit(main())
