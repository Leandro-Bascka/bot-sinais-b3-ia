# Scanner de sinais da B3 + IA + Telegram + relatorio

Varre **todas as acoes da lista `tickers.txt`** (com filtro de liquidez) todo dia util apos o fechamento,
procura candle verde forte com **volume relativo alto** acima da **EMA34**, filtra com **IA** (opcional),
avisa no **Telegram** e publica um **relatorio com graficos**.

> Ferramenta de apoio a decisao. Nao e recomendacao de investimento. Use sempre stop.

## Arquivos

| Arquivo | Funcao |
|---|---|
| `tickers.txt` | Lista de ativos (edite a vontade) |
| `universe.py` | Download em lotes (Yahoo) e filtro de liquidez |
| `signal_bot.py` | Indicadores, gatilho, backtest e envio ao Telegram (tambem roda um ativo so) |
| `scan.py` | Varredura diaria: ranking, alerta consolidado, relatorio |
| `ml_model.py` | IA: treino, validacao walk-forward e predicao |
| `report.py` | Relatorio HTML com graficos |
| `.github/workflows/signal.yml` | Roda `scan.py` de segunda a sexta, 18:30 (Brasilia) |
| `.github/workflows/train.yml` | Retreina a IA aos sabados e salva `model.joblib` |

## O gatilho (regras)

No ultimo candle diario, todas verdadeiras:
candle verde; fechamento acima da EMA34; fechamento no terco superior do candle (>= 0.70);
volume relativo >= 1.5 (volume / media dos 20 anteriores); ADX >= 20; +DI > -DI.
Mais **uma** de: **rompimento** (estava abaixo da EMA34 nos 3 candles anteriores) ou
**continuacao** (2 fechamentos crescentes e EMA34 subindo).
Saida sugerida: stop = fechamento - 1.5 x ATR; alvos 2R e 3R. Parametros no dicionario `P` de `signal_bot.py`.

## Gatilho de INICIO DE MOVIMENTO (volume e preco comecando a subir)

Pega o movimento mais cedo, sem exigir um candle de volume gigante nem ADX alto. Todas verdadeiras:

| Condicao | Padrao (`P` em `signal_bot.py`) |
|---|---|
| Volume subindo: media dos 3 ultimos dias >= 1.2x a media dos 20 anteriores, e maior que 3 dias atras | `early_vol3_min` |
| Preco subindo: candle verde, +1% em 3 candles, fechamento na metade de cima | `early_min_gain` |
| Perto da EMA34: acima de 99% dela (pode estar prestes a romper) | `early_ema_tol` |
| Nao esticado: ate 2.5 ATR acima da EMA34 | `early_max_ext_atr` |
| Acumulacao: volume dos dias de alta / dias de baixa (10 dias) >= 1.3 | `early_updown_min` |
| Forca compradora crescendo: +DI maior que 3 dias atras | - |

Se o candle ja for rompimento ou continuacao, o sinal fica com esse nome. Desligue com `"use_early": False`.
O alerta mostra o tipo e o **volume dos 3 dias** (`vol3d`); o relatorio mostra o desempenho de cada tipo separado.
**Compare os tipos no backtest com dados reais** antes de decidir quais usar: sinais mais cedo ganham tempo,
mas tambem tem mais falsos positivos. Para menos sinais, suba `early_vol3_min` (1.3 a 1.5) e `early_updown_min`.

## Filtro de liquidez

So entram ativos com **volume financeiro mediano >= R$ 5 mi/dia** (ultimos 60 candles) e historico
suficiente para a EMA200. Ajuste com `MIN_FIN_VOL` (no `signal.yml`). Ativos parados ha mais de 5 dias
ou sem dados no Yahoo sao ignorados automaticamente.

## IA (opcional)

Filtro de probabilidade sobre os **candidatos** (candle verde, acima da EMA34, RVOL >= 1.2).
Treina com todos os ativos liquidos da lista, valida em **walk-forward** (treina no passado, testa no futuro)
e compara "sem IA" x "com IA". So avisa quando a probabilidade passa do limiar (percentil 75 fora da amostra;
mude com `ML_THRESHOLD`). Sem `model.joblib`, o bot usa so as regras.

Se "Com IA" nao ficar claramente melhor que "Sem IA" em varios periodos, **nao confie na IA**.
AUC perto de 0.50 = o modelo nao distingue bons de maus sinais.

## Passo a passo

### 1) Telegram
1. @BotFather > `/newbot`: guarde o **token**.
2. **Privado**: mande "oi" ao bot e abra `https://api.telegram.org/bot<TOKEN>/getUpdates` para ver `"chat":{"id": ...}`.
3. **Canal/grupo** (ex.: Opcoes_LB): adicione o bot (no canal, como **admin** so com "Publicar mensagens"),
   poste algo e use o mesmo `getUpdates`: o id e um numero negativo (`-100...`). Canal publico aceita `@usuario`.
4. Varios destinos: separe por virgula, ex.: `123456789,-1001234567890`.

### 2) GitHub
1. Suba todos os arquivos mantendo a estrutura (a pasta `.github/workflows` com os dois `.yml`).
2. **Settings > Secrets and variables > Actions**: crie `TELEGRAM_TOKEN` e `TELEGRAM_CHAT_ID`.
   Nunca coloque o token em arquivo, print ou chat. Se vazar: `/revoke` no @BotFather.
3. **Actions > Retreinar IA > Run workflow** (gera o `model.joblib`; leva alguns minutos).
4. **Actions > Varredura diaria B3 > Run workflow** (execucao manual roda mesmo fora do pregao).

### 3) Ver o relatorio (graficos e analises)
- **Sempre funciona**: Actions > clique na execucao > secao **Artifacts** > baixe `relatorio` (zip) e abra `index.html`.
- **Link permanente (GitHub Pages)**: Settings > Pages > **Source: GitHub Actions**. Depois da proxima execucao,
  o link aparece no job **pages** e na mensagem do Telegram. Atencao: Pages em repositorio **privado**
  exige plano pago do GitHub; em repositorio publico e gratis, mas o relatorio fica visivel a qualquer pessoa.

## Uso local / Colab

```bash
pip install -r requirements.txt
python signal_bot.py --backtest   # regras em um ativo (TICKERS=PETR4.SA)
python ml_model.py                # treina a IA com a lista e mostra a validacao
python scan.py --report           # varre, avisa e gera docs/index.html
FORCE=1 python scan.py --report   # ignora a checagem de "candle de hoje"
```

Variaveis: `MIN_FIN_VOL`, `TOP_N`, `ML_THRESHOLD`, `FORCE`, `SEND_EMPTY=1` (avisa tambem sem sinais),
`SEND_TELEGRAM=0`, `USE_ML=0`, `MAX_CHARTS`, `RANK_ROWS`.

## Cuidados

- Dados do Yahoo Finance: gratuitos, com atraso e falhas ocasionais, principalmente em ativos menos negociados.
  Confira no seu grafico antes de operar.
- Backtest sem corretagem, emolumentos e slippage; a lista atual nao inclui empresas que sairam da bolsa
  (vies de sobrevivencia), entao o resultado tende a ser otimista.
- `tickers.txt` nao e a lista oficial completa da B3: foi montada manualmente. Ticker que mudou ou deixou de
  existir e descartado sozinho; acrescente novos quando quiser.
- O agendamento do GitHub pode atrasar alguns minutos. Em feriado nao ha candle do dia e nada e enviado.
