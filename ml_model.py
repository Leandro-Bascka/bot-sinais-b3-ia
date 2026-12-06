"""
Camada de IA: aprende com o historico de varios ativos quais candidatos a compra
costumam dar certo e estima a probabilidade de sucesso de cada novo sinal.

Uso:
  python ml_model.py            # baixa dados, valida (walk-forward), treina e salva model.joblib
Variaveis de ambiente:
  TICKERS_TRAIN="PETR4.SA,VALE3.SA,..."  (padrao: tickers.txt, so ativos liquidos)
  MODEL_PATH=model.joblib
Aviso: ferramenta de apoio a decisao. Nao e recomendacao de investimento.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import signal_bot as sb
import universe as U

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
WARMUP = 200          # descarta os primeiros candles (EMA200 ainda instavel)
PURGE_DAYS = 20       # separa treino/teste para o rotulo nao "vazar" para o futuro
TOP_QUANTILE = 0.75   # so avisa nos ~25% de maior probabilidade (fora da amostra)

FALLBACK_UNIVERSE = [
    "PETR4.SA", "PETR3.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "BBAS3.SA",
    "B3SA3.SA", "ABEV3.SA", "WEGE3.SA", "SUZB3.SA", "RENT3.SA", "GGBR4.SA",
    "CSNA3.SA", "USIM5.SA", "PRIO3.SA", "RAIL3.SA", "ELET3.SA", "EQTL3.SA",
    "LREN3.SA", "MGLU3.SA", "CSAN3.SA", "UGPA3.SA", "BRFS3.SA", "JBSS3.SA",
    "CMIG4.SA", "SBSP3.SA", "KLBN11.SA", "HAPV3.SA", "RADL3.SA", "VIVT3.SA",
]

FEATURES = [
    "rvol", "adx", "di_diff", "close_pos", "dist_ema34", "dist_ema200",
    "atr_pct", "ema_slope5", "ret5", "ret20", "body_pct", "gap",
    "is_breakout", "ema_stack", "is_early", "vol3_ratio", "updown_vol", "di_slope3",
]


# ------------------------------- FEATURES ---------------------------------
def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """Variaveis numericas (sem preco absoluto) para o modelo."""
    c = d["Close"]
    f = pd.DataFrame(index=d.index)
    f["rvol"] = d["rvol"]
    f["adx"] = d["adx"]
    f["di_diff"] = d["plus_di"] - d["minus_di"]
    f["close_pos"] = d["close_pos"]
    f["dist_ema34"] = c / d["ema_fast"] - 1
    f["dist_ema200"] = c / d["ema_trend"] - 1
    f["atr_pct"] = d["atr"] / c
    f["ema_slope5"] = d["ema_fast"] / d["ema_fast"].shift(5) - 1
    f["ret5"] = c.pct_change(5)
    f["ret20"] = c.pct_change(20)
    f["body_pct"] = (c - d["Open"]) / d["Open"]
    f["gap"] = d["Open"] / c.shift(1) - 1
    f["is_breakout"] = d["sig_breakout"].astype(int)
    f["ema_stack"] = (d["ema_fast"] > d["ema_trend"]).astype(int)
    f["is_early"] = d["sig_early"].astype(int)
    f["vol3_ratio"] = d["vol3_ratio"]
    f["updown_vol"] = d["updown_vol"]
    f["di_slope3"] = d["plus_di"] - d["plus_di"].shift(3)
    return f[FEATURES]


# ------------------------------- DATASET ----------------------------------
def build_dataset(tickers=None, period="8y") -> pd.DataFrame:
    tickers = tickers or U.read_tickers() or FALLBACK_UNIVERSE
    print(f"{len(tickers)} tickers. Baixando {period} de historico em lotes...")
    data = U.download_many(tickers, period)
    parts, n_ok = [], 0
    for t, df in data.items():
        if not U.is_liquid(df, min_bars=WARMUP + 100):   # ignora ilíquidos e historico curto
            continue
        n_ok += 1
        d = sb.add_signals(sb.add_indicators(df)).iloc[WARMUP:]
        res = sb.backtest(d, "candidate")
        if res.empty:
            continue
        res["data"] = pd.to_datetime(res["data"])
        X = build_features(d).loc[res["data"]].reset_index(drop=True)
        part = pd.concat([res[["data", "R"]].reset_index(drop=True), X], axis=1)
        part["ticker"] = t
        parts.append(part)
    print(f"Ativos com dados: {len(data)} | liquidos usados no treino: {n_ok}")
    if not parts:
        raise RuntimeError("Nenhum dado de treino foi gerado.")
    ds = pd.concat(parts).replace([np.inf, -np.inf], np.nan).dropna()
    ds = ds.sort_values("data").reset_index(drop=True)
    ds["y"] = (ds["R"] > 0).astype(int)  # 1 = trade terminou no lucro
    return ds


def make_model():
    # arvores rasas + regularizacao: modelo simples para evitar overfitting
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=40, l2_regularization=1.0, random_state=0,
    )


# ---------------------------- WALK-FORWARD --------------------------------
def walk_forward(ds: pd.DataFrame, n_splits=5, thr_quantile=TOP_QUANTILE):
    """Treina no passado e testa no futuro, avancando a janela (sem embaralhar)."""
    n = len(ds)
    fold = n // (n_splits + 1)
    folds, oos_p, oos_R, oos_y = [], [], [], []
    for k in range(1, n_splits + 1):
        te = ds.iloc[k * fold:(k + 1) * fold if k < n_splits else n]
        cutoff = te["data"].min() - pd.Timedelta(days=PURGE_DAYS)
        tr = ds.iloc[:k * fold]
        tr = tr[tr["data"] < cutoff]
        if tr["y"].nunique() < 2 or te.empty:
            continue
        m = make_model().fit(tr[FEATURES], tr["y"])
        p = m.predict_proba(te[FEATURES])[:, 1]
        oos_p.append(p), oos_R.append(te["R"].values), oos_y.append(te["y"].values)
        folds.append({
            "fold": k, "periodo": f"{te['data'].min():%m/%Y}-{te['data'].max():%m/%Y}",
            "n_teste": len(te), "acerto_base": te["y"].mean(),
            "R_base": te["R"].mean(),
            "AUC": roc_auc_score(te["y"], p) if te["y"].nunique() > 1 else np.nan,
        })
    if not folds:
        raise RuntimeError("Poucos dados para walk-forward.")
    p, R, y = np.concatenate(oos_p), np.concatenate(oos_R), np.concatenate(oos_y)
    thr = float(np.quantile(p, thr_quantile))
    sel = p >= thr
    summary = {
        "threshold": thr,
        "n_total": len(p), "n_selecionados": int(sel.sum()),
        "acerto_base": float(y.mean()), "R_base": float(R.mean()),
        "acerto_filtrado": float(y[sel].mean()) if sel.any() else np.nan,
        "R_filtrado": float(R[sel].mean()) if sel.any() else np.nan,
    }
    return pd.DataFrame(folds), summary


# ------------------------------ TREINO/USO --------------------------------
def train_and_save(tickers):
    ds = build_dataset(tickers)
    print(f"\nAmostras: {len(ds)} | periodo {ds['data'].min():%d/%m/%Y} a {ds['data'].max():%d/%m/%Y}")

    folds, s = walk_forward(ds)
    print("\n== Validacao walk-forward (treina no passado, testa no futuro) ==")
    print(folds.round(3).to_string(index=False))
    print(
        f"\nSem IA : acerto {s['acerto_base']:.0%} | R medio {s['R_base']:.2f} ({s['n_total']} trades)"
        f"\nCom IA : acerto {s['acerto_filtrado']:.0%} | R medio {s['R_filtrado']:.2f} "
        f"({s['n_selecionados']} trades, prob >= {s['threshold']:.2f})"
    )
    # a IA so e usada pelo bot se passar na validacao fora da amostra
    auc_mean = float(folds["AUC"].mean())
    useful = bool(
        auc_mean >= 0.54
        and s["R_filtrado"] > s["R_base"]
        and s["acerto_filtrado"] > s["acerto_base"]
    )
    s["auc_medio"] = auc_mean
    print(f"\nAUC medio: {auc_mean:.3f} (0.50 = sem poder preditivo; o bot exige >= 0.54)")
    if useful:
        print("IA VALIDADA: o bot vai usa-la como filtro.")
    else:
        print("IA NAO VALIDADA: nao melhorou o resultado fora da amostra. O bot vai ignora-la e usar so as regras.")

    model = make_model().fit(ds[FEATURES], ds["y"])
    joblib.dump({
        "model": model, "features": FEATURES, "threshold": s["threshold"], "summary": s, "useful": useful,
        "folds": folds.to_dict("records"), "n_samples": len(ds),
        "trained_at": pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"),
    }, MODEL_PATH)
    print(f"\nModelo salvo em {MODEL_PATH}")
    return s


def load_model(require_useful=True):
    """Carrega o modelo. Por padrao devolve None se a IA nao passou na validacao
    (o bot usa so as regras). FORCE_ML=1 ignora essa trava."""
    if not os.path.exists(MODEL_PATH):
        return None
    b = joblib.load(MODEL_PATH)
    if require_useful and not b.get("useful", False) and os.getenv("FORCE_ML") != "1":
        print("IA treinada, mas nao validada fora da amostra: ignorada (usando so as regras).")
        return None
    return b


def score_last(bundle, d: pd.DataFrame):
    """Probabilidade de sucesso do ultimo candle (None se faltar dado)."""
    row = build_features(d).iloc[[-1]].replace([np.inf, -np.inf], np.nan)
    if row.isna().any(axis=None):
        return None
    return float(bundle["model"].predict_proba(row[bundle["features"]])[:, 1][0])


if __name__ == "__main__":
    tk = os.getenv("TICKERS_TRAIN")
    tickers = U.normalize(tk.split(",")) if tk else None   # None = usa tickers.txt
    train_and_save(tickers)
    sys.exit(0)
