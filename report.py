"""
Relatorio HTML (docs/index.html) da varredura:
  - resumo do dia e ranking dos ativos liquidos
  - grafico de candles (EMA34/EMA200, sinais, volume) dos ativos com sinal
  - backtest das regras em toda a lista (tabela + curva de R acumulado)
  - validacao da IA (walk-forward), se existir model.joblib
Chamado por: python scan.py --report
Aviso: ferramenta de apoio a decisao. Nao e recomendacao de investimento.
"""
import base64
import html
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import signal_bot as sb

OUT_DIR = os.getenv("REPORT_DIR", "docs")
BARS = int(os.getenv("REPORT_BARS", "180"))
MAX_CHARTS = int(os.getenv("MAX_CHARTS", "10"))
RANK_ROWS = int(os.getenv("RANK_ROWS", "40"))
BG, FG, GRID = "#0f1420", "#d7dce6", "#232c3f"
UP, DOWN, EMA_F, EMA_T, SIG = "#26a69a", "#ef5350", "#f5a623", "#4c8dff", "#00e676"


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.6, alpha=0.7)


def candle_chart(d: pd.DataFrame, ticker: str) -> str:
    x = d.iloc[-BARS:]
    xs = np.arange(len(x))
    up = (x["Close"] >= x["Open"]).values
    col = np.where(up, UP, DOWN)

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.05}
    )
    fig.patch.set_facecolor(BG)
    for a in (ax, axv):
        _style(a)

    ax.vlines(xs, x["Low"], x["High"], color=col, lw=1)
    body = (x["Close"] - x["Open"]).abs().clip(lower=1e-9)
    ax.bar(xs, body, bottom=np.minimum(x["Open"], x["Close"]), color=col, width=0.7)
    ax.plot(xs, x["ema_fast"], color=EMA_F, lw=1.3, label="EMA 34")
    ax.plot(xs, x["ema_trend"], color=EMA_T, lw=1.3, label="EMA 200")

    s = np.where(x["signal"].values)[0]
    if len(s):
        ax.scatter(s, x["Low"].values[s] * 0.985, marker="^", s=80, color=SIG,
                   edgecolor="white", linewidth=0.6, zorder=5, label="Sinal (regras)")
    ax.set_title(f"{ticker.replace('.SA', '')} - candles diarios (ultimos {len(x)})", color=FG, fontsize=11, loc="left")
    leg = ax.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID)
    for t in leg.get_texts():
        t.set_color(FG)

    axv.bar(xs, x["Volume"], color=col, width=0.7)
    axv.plot(xs, d["Volume"].rolling(sb.P["vol_window"]).mean().iloc[-BARS:].values, color="white", lw=1, alpha=0.8)
    axv.set_ylabel("Volume", color=FG, fontsize=8)
    axv.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.0f} mi"))

    ticks = np.linspace(0, len(x) - 1, 8).astype(int)
    axv.set_xticks(ticks)
    axv.set_xticklabels([x.index[i].strftime("%d/%m/%y") for i in ticks])
    return _b64(fig)


def r_curve(res: pd.DataFrame, title: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 2.8))
    fig.patch.set_facecolor(BG)
    _style(ax)
    cum = res["R"].cumsum().values
    ax.plot(np.arange(1, len(cum) + 1), cum, color=SIG if cum[-1] >= 0 else DOWN, lw=1.6)
    ax.axhline(0, color=FG, lw=0.8, alpha=0.5)
    ax.set_title(title, color=FG, fontsize=10, loc="left")
    ax.set_xlabel("n do trade (ordem cronologica)", color=FG, fontsize=8)
    return _b64(fig)


def pct(v):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"


def stats_table(res: pd.DataFrame) -> str:
    def line(nome, r):
        if r.empty:
            return f"<tr><td>{nome}</td><td>0</td><td>-</td><td>-</td><td>-</td></tr>"
        return (f"<tr><td>{nome}</td><td>{len(r)}</td><td>{(r['R'] > 0).mean():.0%}</td>"
                f"<td>{r['R'].mean():.2f}</td><td>{r['R'].sum():.1f}</td></tr>")
    return (
        "<table><tr><th></th><th>Sinais</th><th>Acerto</th><th>R medio</th><th>R total</th></tr>"
        + line("Todos", res)
        + line("Rompimento", res[res["tipo"] == "rompimento"])
        + line("Continuacao", res[res["tipo"] == "continuacao"])
        + line("Inicio de movimento", res[res["tipo"] == "inicio"])
        + "</table>"
    )


def ticker_section(t: str, d: pd.DataFrame, row: dict, allres: pd.DataFrame) -> str:
    prob = "sem modelo" if row["prob"] is None else f"{row['prob']:.0%}"
    cards = [
        ("Data", f"{row['data']:%d/%m/%Y}"), ("Fechamento", f"R$ {row['close']:.2f}"),
        ("Tipo", sb.KIND_LABEL.get(row["kind"], row["kind"])),
        ("IA (prob.)", prob), ("RVOL", f"{row['rvol']:.2f}x"), ("Volume 3d", f"{row['vol3_ratio']:.2f}x"),
        ("ADX", f"{row['adx']:.1f}"),
        ("+DI / -DI", f"{row['plus_di']:.0f} / {row['minus_di']:.0f}"),
        ("Stop", f"{row['stop']:.2f} (-{row['risk_pct']:.1f}%)"), ("Alvo 2R", f"{row['target']:.2f}"),
        ("Liquidez", f"R$ {row['fin_mi']:.0f} mi/dia"),
    ]
    cards_html = "".join(f"<div class='card'><span>{html.escape(k)}</span><b>{html.escape(v)}</b></div>" for k, v in cards)
    res_t = allres[allres["ticker"] == t] if not allres.empty else allres
    hist = ("<p class='muted'>Sem sinais historicos neste ativo.</p>" if res_t.empty
            else stats_table(res_t))
    return (
        f"<section><h2>{html.escape(t.replace('.SA', ''))}</h2><div class='cards'>{cards_html}</div>"
        f"<img src='data:image/png;base64,{candle_chart(d, t)}' alt='candles {html.escape(t)}'>"
        f"<h3>Historico das regras neste ativo (5 anos, sem custos)</h3>{hist}</section>"
    )


def ranking_section(rows: list) -> str:
    def estado(r):
        if r["alert"]:
            return "<b class='ok'>SINAL</b>"
        if r["candidate"]:
            return "candidato (IA descartou)" if r["prob"] is not None else "candidato"
        return "-"
    body = "".join(
        f"<tr><td>{i}</td><td>{html.escape(r['ticker'].replace('.SA', ''))}</td><td>{estado(r)}</td>"
        f"<td>{r['close']:.2f}</td><td>{r['rvol']:.2f}x</td><td>{r['adx']:.0f}</td>"
        f"<td>{'-' if r['prob'] is None else format(r['prob'], '.0%')}</td><td>{r['fin_mi']:.0f}</td></tr>"
        for i, r in enumerate(rows[:RANK_ROWS], 1)
    )
    return (
        f"<section><h2>Ranking (top {min(RANK_ROWS, len(rows))} de {len(rows)} ativos liquidos)</h2>"
        "<p class='muted'>Ordem: sinais primeiro (maior probabilidade da IA), depois candidatos, depois maior RVOL.</p>"
        "<table><tr><th>#</th><th>Ativo</th><th>Estado</th><th>Fech.</th><th>RVOL</th><th>ADX</th>"
        f"<th>IA</th><th>R$ mi/dia</th></tr>{body}</table></section>"
    )


def global_section(allres: pd.DataFrame) -> str:
    if allres is None or allres.empty:
        return ""
    r = allres.sort_values("data").reset_index(drop=True)
    return (
        "<section><h2>Backtest das regras em toda a lista (5 anos)</h2>"
        "<p class='muted'>Cada sinal e um trade: entrada na abertura seguinte, stop 1,5 ATR, alvo 2R, saida em ate 10 candles. "
        "Sem custos. A lista atual nao inclui empresas que sairam da bolsa (vies de sobrevivencia).</p>"
        f"{stats_table(r)}"
        f"<img src='data:image/png;base64,{r_curve(r, 'R acumulado - todos os ativos (soma dos trades em ordem de data)')}' alt='curva de R'>"
        "</section>"
    )


def ia_section(bundle) -> str:
    if bundle is None:
        return ("<section><h2>IA</h2><p class='muted'>Modelo ainda nao treinado "
                "(rode o workflow &quot;Retreinar IA&quot;). O bot esta usando so as regras.</p></section>")
    s = bundle["summary"]
    auc = s.get("auc_medio")
    auc_txt = f" AUC medio: {auc:.3f}." if auc is not None else ""
    veredito = (
        f"<p class='ok'>IA validada fora da amostra: o bot a usa como filtro.{auc_txt}</p>"
        if bundle.get("useful", False) else
        f"<p class='bad'>IA NAO validada: nao melhorou o resultado fora da amostra. "
        f"O bot a ignora e usa so as regras.{auc_txt}</p>"
    )
    rows = "".join(
        f"<tr><td>{f['fold']}</td><td>{f['periodo']}</td><td>{f['n_teste']}</td>"
        f"<td>{f['acerto_base']:.0%}</td><td>{f['R_base']:.2f}</td><td>{f['AUC']:.2f}</td></tr>"
        for f in bundle.get("folds", [])
    )
    return (
        "<section><h2>IA - validacao walk-forward</h2>"
        f"<p class='muted'>Treinado em {bundle.get('trained_at', '-')} com {bundle.get('n_samples', '-')} amostras.</p>"
        "<table><tr><th></th><th>Acerto</th><th>R medio</th><th>Trades</th></tr>"
        f"<tr><td>Sem IA</td><td>{pct(s['acerto_base'])}</td><td>{s['R_base']:.2f}</td><td>{s['n_total']}</td></tr>"
        f"<tr><td>Com IA (prob &ge; {s['threshold']:.0%})</td><td>{pct(s['acerto_filtrado'])}</td>"
        f"<td>{s['R_filtrado']:.2f}</td><td>{s['n_selecionados']}</td></tr></table>{veredito}"
        "<h3>Por periodo de teste</h3>"
        f"<table><tr><th>Fold</th><th>Periodo</th><th>Amostras</th><th>Acerto base</th><th>R base</th><th>AUC</th></tr>{rows}</table>"
        "<p class='muted'>AUC perto de 0,50 = o modelo nao distingue bons de maus sinais.</p></section>"
    )


CSS = """
body{background:#0b0f19;color:#d7dce6;font-family:system-ui,Segoe UI,Roboto,sans-serif;margin:0 auto;padding:16px;max-width:1100px}
h1{font-size:22px;margin:8px 0}h2{font-size:18px;border-bottom:1px solid #232c3f;padding-bottom:6px;margin-top:32px}
h3{font-size:14px;color:#9aa6bf;margin:18px 0 6px}img{max-width:100%;border-radius:8px;margin:8px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:12px 0}
.card{background:#141b2b;border:1px solid #232c3f;border-radius:8px;padding:8px 10px}
.card span{display:block;font-size:11px;color:#8a96ad}.card b{font-size:15px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}th,td{border:1px solid #232c3f;padding:6px 8px;text-align:center}
th{background:#141b2b;color:#9aa6bf}.muted{color:#8a96ad;font-size:12px}.ok{color:#00e676}.bad{color:#ff7043}
footer{margin:36px 0 12px;font-size:12px;color:#8a96ad}
"""


def build_report(rows, frames, bundle, allres, ml, ref):
    alerts = [r for r in rows if r["alert"]]
    n_cand = sum(r["candidate"] for r in rows)
    modo = "IA + regras" if bundle is not None else "somente regras"
    # a secao da IA mostra o modelo mesmo quando o bot o ignora (nao validado)
    ia_info = bundle
    if ml is not None:
        try:
            ia_info = ml.load_model(require_useful=False)
        except Exception:
            pass

    resumo = (
        f"<div class='cards'>"
        f"<div class='card'><span>Ultimo candle</span><b>{ref:%d/%m/%Y}</b></div>"
        f"<div class='card'><span>Ativos liquidos</span><b>{len(rows)}</b></div>"
        f"<div class='card'><span>Sinais hoje</span><b>{len(alerts)}</b></div>"
        f"<div class='card'><span>Candidatos</span><b>{n_cand}</b></div>"
        f"<div class='card'><span>Modo</span><b>{modo}</b></div></div>"
    )

    charts = []
    for r in alerts[:MAX_CHARTS]:
        charts.append(ticker_section(r["ticker"], frames[r["ticker"]], r, allres))
    if not alerts:
        charts.append("<section><h2>Sinais de hoje</h2><p class='muted'>Nenhum ativo passou no filtro hoje.</p></section>")
    elif len(alerts) > MAX_CHARTS:
        charts.append(f"<p class='muted'>Graficos dos {MAX_CHARTS} melhores; os demais estao no ranking.</p>")

    now = pd.Timestamp.now(tz=sb.BRT).strftime("%d/%m/%Y %H:%M")
    page = (
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'><title>Relatorio de sinais B3</title>"
        f"<style>{CSS}</style></head><body><h1>Relatorio de sinais B3</h1>"
        f"<p class='muted'>Gerado em {now} (Brasilia)</p>{resumo}"
        f"{''.join(charts)}{ranking_section(rows)}{global_section(allres)}{ia_section(ia_info)}"
        "<footer>Ferramenta de apoio a decisao. Nao e recomendacao de investimento. "
        "Backtest sem corretagem, emolumentos e slippage; resultado passado nao garante futuro.</footer>"
        "</body></html>"
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"Relatorio gerado: {path} ({len(page) / 1024:.0f} KB)")
    return path
