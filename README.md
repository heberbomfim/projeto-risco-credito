# Previsão de Risco de Crédito – Pipeline de Machine Learning

Projeto avaliativo do curso **Machine Learning e Visão Computacional (SCTEC)**.

## Problema de negócio
Um banco precisa prever se um cliente se tornará **inadimplente** (`loan_status = 1`)
ou pagará o empréstimo em dia (`loan_status = 0`). Aprovar um mau pagador gera
perda do valor emprestado; recusar um bom pagador gera perda de juros.

## Como executar
1. `python -m venv .venv` e ative o ambiente
2. `pip install -r requirements.txt`
3. Abra `projeto_credito.ipynb` e execute todas as células

## Dicionário de dados
| Coluna | Descrição |
| --- | --- |
| person_age | Idade do cliente (anos) |
| person_income | Renda anual |
| person_home_ownership | Tipo de moradia (RENT, OWN, MORTGAGE, OTHER) |
| person_emp_length | Tempo de emprego (anos) |
| loan_intent | Finalidade do empréstimo |
| loan_grade | Nota de risco do empréstimo (A a G) |
| loan_amnt | Valor do empréstimo |
| loan_int_rate | Taxa de juros (%) |
| loan_status | **Alvo:** 1 = inadimplente, 0 = pagou |
| loan_percent_income | Empréstimo / renda (removida na modelagem por redundância) |
| cb_person_default_on_file | Já foi inadimplente antes (Y/N) |
| cb_person_cred_hist_length | Anos de histórico de crédito |
| **comprometimento_renda** | **Nova:** `(loan_amnt / person_income) * 100` |

## Principais insights da EDA
- 32.581 registros; **78% adimplentes × 22% inadimplentes** (base desbalanceada).
- 165 linhas duplicadas removidas; nulos em tempo de emprego (mediana) e taxa de juros (média).
- Outliers impossíveis (idade 144, emprego 123 anos) removidos; renda limitada no percentil 99.
- Variáveis mais ligadas à inadimplência: % da renda comprometida (0,38) e taxa de juros (0,34).

## Metodologia
Encoding (ordinal + One-Hot) → split 80/20 estratificado → SMOTE só no treino →
StandardScaler só para o KNN → KNN (K = 3, 5, 7, 9, 15) e Árvore (max_depth = 3, 5, 7, 10, ilimitada),
comparando treino × teste para diagnosticar overfitting.

## Resumo executivo para a diretoria
- Melhor KNN: K = 9 | recall inadimplentes 0,73 | F1 0,65 | Falsos Negativos 377
- Melhor Árvore: max_depth = 10 | recall inadimplentes 0,76 | F1 0,72 | Falsos Negativos 343
- O erro mais caro é o **Falso Negativo** (aprovar quem não vai pagar), pois o banco
  perde o valor emprestado.
- **Veredito:** recomendamos colocar em produção a **Árvore de Decisão (max_depth = 10)**,
  que deixa passar menos caloteiros (343 × 377), barra menos bons pagadores (482 × 727)
  e tem regras explicáveis para a diretoria.

## Vídeo de apresentação
[link do vídeo]