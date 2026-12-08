"""
Varredura diaria de toda a lista (tickers.txt) com filtro de liquidez.

  python scan.py              # varre, avisa no Telegram (se houver sinais) e salva docs/scan.csv
  python scan.py --report     # alem disso, gera o relatorio docs/index.html

Variaveis de ambiente uteis:
  TELEGRAM_TOKEN, TELEGRAM_CHAT_ID   alertas
  MIN_FIN_VOL=5000000                volume financeiro minimo (R$/dia, mediana 60 dias)
  TOP_N=8                            maximo de ativos na mensagem do Telegram
  ML_THRESHOLD=0.60                  limiar da IA (padrao: o salvo no modelo)
  FORCE=1                            roda mesmo sem candle do dia (feriado/fim de semana)
  SEND_EMPTY=1                       manda mensagem tambem quando nao ha sinais
  SEND_TELEGRAM=0                    nao envia nada ao Telegram
  REPORT_URL=https://...             link do relatorio incluido na mensagem
Aviso: ferramenta de apoio a decisao. Nao e recomendacao de investimento.
"""
import argparse
import os
import sys
import traceback
from datetime import datetime

import pandas as pd

import signal_bot as sb
import universe as U


def analyse(data, bundle, ml):
    """Calcula indicadores/sinais de cada ativo liquido. Retorna (rows, frames, allres)."""
    ref = max(df.index[-1] for df in data.values())
    thr = float(os.getenv("ML_THRESHOLD", bundle["threshold"])) if bundle is not None else None
    rows, frames, allres = [], {}, []

    for t, df in data.items():
        if (ref - df.index[-1]).days > 5:      # ativo parado/deslistado
            continue
        if not U.is_liquid(df):
            continue
        d = sb.add_signals(sb.add_indicators(df))
        last = d.iloc[-1]
        frames[t] = d

        res = sb.backtest(d)
        if not res.empty:
            res["ticker"] = t
            allres.append(res)

        prob, alert = None, False
        if bundle is not None:
            if last["candidate"]:
                prob = ml.score_last(bundle, d)
                alert = prob is not None and prob >= thr
        else:
            alert = bool(last["signal"])

        lv = sb.trade_levels(last)
        rows.append({
            "ticker": t, "data": last.name, "close": float(last["Close"]),
            "rvol": float(last["rvol"]) if pd.notna(last["rvol"]) else 0.0,
            "adx": float(last["adx"]) if pd.notna(last["adx"]) else 0.0,
            "plus_di": float(last["plus_di"]), "minus_di": float(last["minus_di"]),
            "candidate": bool(last["candidate"]), "rule_signal": bool(last["signal"]),
            "breakout": bool(last["sig_breakout"]), "kind": sb.signal_kind(last),
            "vol3_ratio": float(last["vol3_ratio"]) if pd.notna(last["vol3_ratio"]) else 0.0,
            "prob": prob, "alert": alert,
            "fin_mi": U.fin_volume(df) / 1e6, "stop": lv["stop"], "target": lv["target"],
            "risk_pct": lv["risk_pct"],
        })

    rows.sort(key=lambda r: (not r["alert"], -(r["prob"] if r["prob"] is not None else -1), -r["rvol"]))
    allres = pd.concat(allres, ignore_index=True) if allres else pd.DataFrame()
    return rows, frames, allres


def telegram_text(rows, n_liquid, top_n, date):
    alerts = [r for r in rows if r["alert"]]
    lines = [
        f"📊 <b>Varredura B3 — {date:%d/%m/%Y}</b>",
        f"Ativos líquidos analisados: {n_liquid} | Sinais: {len(alerts)}",
        "",
    ]
    for i, r in enumerate(alerts[:top_n], 1):
        ia = f"IA {r['prob']:.0%} | " if r["prob"] is not None else ""
        tag = {"rompimento": "rompimento", "continuacao": "continuação", "inicio": "início de movimento"}.get(r["kind"], "")
        lines.append(
            f"{i}) <b>{r['ticker'].replace('.SA', '')}</b> R$ {r['close']:.2f} | {ia}"
            f"RVOL {r['rvol']:.1f}x | vol3d {r['vol3_ratio']:.1f}x | ADX {r['adx']:.0f}"
            f"{' | ' + tag if tag else ''}\n"
            f"    🛑 {r['stop']:.2f} (-{r['risk_pct']:.1f}%)  🎯 {r['target']:.2f}"
        )
    if not alerts:
        lines.append("Nenhum ativo passou no filtro hoje.")
    if len(alerts) > top_n:
        lines.append(f"\n... e mais {len(alerts) - top_n} no relatório.")
    url = os.getenv("REPORT_URL")
    if url:
        lines.append(f'\n🔗 <a href="{url}">Relatório completo</a>')
    lines.append("\n<i>Apoio à decisão, não é recomendação de investimento.</i>")
    return "\n".join(lines)


def run_scan(make_report=False):
    tickers = U.read_tickers()
    if not tickers:
        print("Nenhum ticker. Crie o tickers.txt ou defina TICKERS.")
        return None
    print(f"{len(tickers)} tickers na lista. Baixando dados...")
    data = U.download_many(tickers, period="5y")
    if not data:
        print("Nenhum dado baixado (Yahoo indisponivel?).")
        return None

    ref = max(df.index[-1] for df in data.values())
    today = datetime.now(sb.BRT).date()
    # Fora de pregao (feriado/fim de semana/execucao antes do fechamento): nao envia alerta
    # (evita repetir o sinal de ontem), mas o relatorio continua sendo gerado e publicado.
    send_alerts = ref.date() == today or os.getenv("FORCE") == "1"
    if not send_alerts:
        print(f"Ultimo candle do mercado e {ref.date()} (nao e hoje). Sem alerta no Telegram; relatorio sera gerado.")

    ml, bundle = None, None
    if os.getenv("USE_ML", "1") == "1":
        try:
            import ml_model as ml
            bundle = ml.load_model()
        except Exception as e:
            print(f"[aviso] IA indisponivel ({e}); usando so as regras.")
    print("Modo:", "IA + regras" if bundle else "somente regras")

    rows, frames, allres = analyse(data, bundle, ml)
    n_alert = sum(r["alert"] for r in rows)
    print(f"Baixados: {len(data)} | liquidos: {len(rows)} | sinais: {n_alert}")
    for r in rows[:min(n_alert, 15)]:
        p = "-" if r["prob"] is None else f"{r['prob']:.0%}"
        print(f"  {r['ticker']:<10} close {r['close']:.2f} | prob {p} | rvol {r['rvol']:.2f} | adx {r['adx']:.1f}")

    os.makedirs("docs", exist_ok=True)
    pd.DataFrame(rows).to_csv("docs/scan.csv", index=False)

    if send_alerts and os.getenv("SEND_TELEGRAM", "1") == "1" and (n_alert or os.getenv("SEND_EMPTY") == "1"):
        sb.send_telegram(telegram_text(rows, len(rows), int(os.getenv("TOP_N", "8")), ref))

    if make_report:
        try:
            import report
            report.build_report(rows, frames, bundle, allres, ml, ref)
        except Exception:
            print("[erro] falha ao gerar o relatorio:")
            traceback.print_exc()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="gera docs/index.html")
    args = ap.parse_args()
    run_scan(make_report=args.report)


if __name__ == "__main__":
    sys.exit(main())
