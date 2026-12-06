# Bot de sinais de compra (B3) com alerta no Telegram

Gatilho: candle verde forte, com **volume relativo alto**, fechando **acima da EMA34**
(rompimento recente ou continuacao de alta), confirmado por **ADX** e **+DI > -DI**.
Roda de graca no **GitHub Actions** todo dia util apos o fechamento da B3 e avisa no **Telegram**.

## Regras do gatilho

Todas precisam ser verdadeiras no ultimo candle diario:

| Condicao | Padrao |
|---|---|
| Candle de alta (fechou > abriu) | sim |
| Fechamento acima da EMA34 | sim |
| Fechamento no terco superior do candle | (close-low)/(high-low) >= 0.70 |
| Volume relativo (vol / media 20 anteriores) | >= 1.5 |
| ADX | >= 20 |
| Direcao | +DI > -DI |

Mais **uma** de:
- **Rompimento**: nos 3 candles anteriores o preco estava abaixo da EMA34.
- **Continuacao**: 2 fechamentos crescentes e EMA34 subindo.

Saida sugerida: **stop** = fechamento - 1.5 x ATR; **alvos** 2R e 3R.
Todos os parametros ficam no dicionario `P` no topo de `signal_bot.py`.

## Passo a passo

### 1) Criar o bot no Telegram
1. No Telegram, abra o **@BotFather** e envie `/newbot`. Guarde o **token**.
2. Abra uma conversa com o seu bot e envie qualquer mensagem (ex.: "oi").
3. Descubra seu **chat id** abrindo no navegador:
   `https://api.telegram.org/bot<SEU_TOKEN>/getUpdates`
   e copie o numero em `"chat":{"id": ...}`.

### 2) Subir no GitHub
1. Crie um repositorio (pode ser privado).
2. Envie estes arquivos mantendo esta estrutura:
   ```
   signal_bot.py
   ml_model.py
   requirements.txt
   README.md
   .github/workflows/signal.yml
   .github/workflows/train.yml
   ```
3. Em **Settings > Secrets and variables > Actions > New repository secret**, crie:
   - `TELEGRAM_TOKEN`
   - `TELEGRAM_CHAT_ID`

### 3) Testar
- Aba **Actions** > "Sinal diario B3" > **Run workflow**.
- Para testar so a conexao, rode localmente: `python signal_bot.py --test-telegram`.

### 4) Validar antes de confiar (importante)
```bash
pip install -r requirements.txt
python signal_bot.py --backtest
```
Mostra os sinais historicos, taxa de acerto, R medio e R total. Ajuste os
parametros e compare. Cuidado com overfitting: nao otimize ate o resultado ficar perfeito.

## Varios ativos
No workflow, altere `TICKERS: "PETR4.SA,VALE3.SA,ITUB4.SA"`.

## Observacoes
- Dados via Yahoo Finance (yfinance): gratuitos, podem ter atraso e falhas. Confira no seu grafico antes de operar.
- O agendamento do GitHub pode atrasar alguns minutos. Em feriado de B3 o bot detecta que nao ha candle do dia e nao envia nada.
- O backtest nao inclui corretagem, emolumentos nem slippage.
- Isto e uma ferramenta de apoio. Nao e recomendacao de investimento; use sempre stop.

## Camada de IA (opcional)

A IA funciona como **filtro**: o bot continua achando candidatos (candle verde, acima da EMA34,
RVOL >= 1.2) e o modelo estima a **probabilidade de o trade dar lucro** (alvo 2R antes do stop, ate 10 candles).
So avisa no Telegram se a probabilidade passar do limiar.

Como funciona (`ml_model.py`):
- **Dados**: ~30 acoes liquidas da B3 (lista `UNIVERSE`), 8 anos de candles diarios. Mais ativos = mais amostras.
- **Variaveis**: RVOL, ADX, +DI-DI, posicao do fechamento, distancia da EMA34/EMA200, ATR%, inclinacao da EMA, retornos de 5 e 20 dias, corpo, gap, se foi rompimento.
- **Modelo**: gradient boosting raso (scikit-learn), com regularizacao para reduzir overfitting.
- **Validacao**: walk-forward (treina no passado, testa no futuro, com purge de 20 dias). Compara "sem IA" x "com IA" fora da amostra.
- **Limiar**: percentil 75 das probabilidades fora da amostra (so os ~25% melhores). Pode trocar com `ML_THRESHOLD=0.60`.

```bash
python ml_model.py          # valida, treina e gera model.joblib
python signal_bot.py        # usa o modelo automaticamente se model.joblib existir
USE_ML=0 python signal_bot.py   # forca so as regras
```

**Treino automatico**: o workflow `train.yml` retreina todo sabado e commita o `model.joblib`
no repositorio (o `signal.yml` usa esse arquivo). Para o primeiro modelo, rode **Actions > Retreinar IA > Run workflow**
ou rode `python ml_model.py` localmente e suba o `model.joblib`.

**Como ler o resultado do treino**: se o bloco "Com IA" nao ficar claramente melhor que "Sem IA"
(acerto e R medio) em varios folds, a IA nao esta agregando e o bot deve ser usado so com as regras.
AUC perto de 0.50 significa que o modelo nao distingue bons de maus sinais.
Se o historico real mostrar vantagem, acompanhe em operacao simulada antes de usar dinheiro.

## Proximos passos
- Filtro opcional de EMA200: `use_ema200_filter: True`.
- Ajustar a lista `UNIVERSE`, o alvo (2R) e o prazo (10 candles) e comparar no walk-forward.
- Testar candles de 60 minutos (mais amostras), com dados de uma fonte que ofereca intradiario.
