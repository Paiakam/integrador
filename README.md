# Previsão de Produtividade e Dimensionamento de Horas em Centros de Distribuição

Projeto Integrador da Especialização em Ciência de Dados (UTFPR) voltado à previsão da produtividade diária (`pacotes expedidos / hora trabalhada`) e à simulação do balanço de horas operacionais diante do cronograma de redução da jornada semanal (`44h → 42h → 40h`) para os centros de distribuição anonimizados **BRRJ00** e **BRSP00**.

## Visão Geral e Metodologia

- **Recorte e Saneamento:** 608 dias operacionais estáveis no recorte pareado de `01/01/2026` a `31/10/2026` (304 dias por unidade), excluindo ramp-up e distorções atípicas de fim de ano, com filtro mínimo de `500 h` trabalhadas e `1.000` pacotes expedidos no dia.
- **Engenharia de Atributos Pré-Turno:** variáveis de calendário, indicador de datas duplas promocionais (`dia == mês`, de `01/01` a `10/10`), identificador da unidade e defasagens (`lag 1, 7, 14`) + estatísticas móveis (`7` e `14` dias) de produtividade, horas previstas, razão trabalhado/previsto e absenteísmo.
- **Validação Cronológica:** treino de `15/01/2026` a `31/07/2026` (`n = 396`) e teste fora da amostra de `01/08/2026` a `31/10/2026` (`n = 184`).
- **Modelo Adotado:** **Regressão Ridge (`alpha = 10,0`)** com padronização, escolhida pela estabilidade e menor erro geral no teste.

## Desempenho no Conjunto de Teste (Ago–Out/2026)

| Modelo | MAE (pct/h) | RMSE (pct/h) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| Baseline Sazonal (Lag 7d) | 1,50 | 1,95 | 11,18% |
| **Regressão Ridge (Adotado)** | **1,00** | **1,33** | **7,43%** |
| Random Forest | 1,08 | 1,45 | 7,97% |
| Gradient Boosting | 1,08 | 1,41 | 8,06% |

## Simulações de Jornada e Projeção 2027 (Regressão Ridge)

O cronograma avaliado aplica `42h` semanais (`-4,55%`) a partir de `16/12/2026` e `40h` semanais (`-9,09%`) a partir de `16/12/2027` frente à base de `44h`.

### Janela de Teste (Ago–Out/2026)
- **BRRJ00:** saldo de `+12.475 h` em `44h`, passando a déficit de `-41.892 h` em `42h` (`+3,7%` de ganho requerido) e `-96.260 h` em `40h` (`+8,9%`).
- **BRSP00:** saldo positivo em todos os regimes (`+411.405 h` em `44h`, `+315.317 h` em `42h` e `+219.228 h` em `40h`).

### Projeção 2027 — Cenário Base (0% de variação de volume)
- **BRRJ00:** déficit anual de `-59.008 h` (`-29.315 h` de `01/01` a `15/12` em `42h` e `-29.693 h` de `16/12` a `31/12` em `40h`).
- **BRSP00:** superávit anual de `+1.498.828 h` (`+1.473.369 h` de `01/01` a `15/12` em `42h` e `+25.459 h` de `16/12` a `31/12` em `40h`).

### Sensibilidade de Volume em 2027 (-10% a +10%)
- **BRRJ00:** déficit anual varia de `-443.340 h` (`+10%`, exigindo `+11,7%` de ganho de produtividade) a superávit de `+325.325 h` (`-10%`).
- **BRSP00:** mantém superávit anual mesmo em `+10%` (`+756.597 h`, com leve aperto de `-9.663 h` em `16–31/12`), enquanto quedas de `-5%` a `-10%` elevam a sobra anual para `+1,87M h` e `+2,24M h`, exigindo atenção à ociosidade.

## Estrutura do Repositório

```text
├── data/
│   └── base_produtividade_logistica_limpa_v2.csv
├── src/
│   ├── 01_train_evaluate.py
│   └── 02_simulate_2027.py
├── requirements.txt
└── README.md
```

## Como Executar

```bash
pip install -r requirements.txt
python src/01_train_evaluate.py
python src/02_simulate_2027.py
```

## Autor

Felipe Ribeiro Magalhães — Especialização em Ciência de Dados (UTFPR) • `fmagalhaes@alunos.utfpr.edu.br`
