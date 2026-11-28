# Notas do avaliador LLM: sft_limpo_final

Avaliador: `openai:deepseek-v4-pro-0813 {"reasoning_effort": "none"}` | notas de 1 a 5 | `referencia` = texto escrito pelo modelo gerador para o mesmo pedido

| execução | n | gramatica | coerencia | criatividade | segue_pedido | final_pedido | adequacao_publico | fatos | média |
|---|---|---|---|---|---|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 210 | 2.12 | 1.21 | 2.12 | 1.88 | 1.31 | 2.01 | 1.07 | 1.77 |
| sft_limpo_estudo3ep_3M_30k | 210 | 2.44 | 1.82 | 2.51 | 2.23 | 1.99 | 2.49 | 1.22 | 2.25 |
| sft_limpo_estudo3ep_7M_30k | 210 | 2.80 | 2.00 | 2.80 | 2.58 | 2.41 | 2.90 | 1.44 | 2.58 |
| sft_limpo_estudo3ep_9M_30k | 210 | 2.86 | 2.01 | 2.78 | 2.53 | 2.47 | 3.00 | 1.49 | 2.61 |
| sft_limpo_estudo3ep_13M_30k | 210 | 3.01 | 2.09 | 2.87 | 2.68 | 2.65 | 3.14 | 1.76 | 2.74 |
| sft_limpo_estudo3ep_22M_30k | 210 | 3.31 | 2.33 | 2.98 | 2.94 | 2.88 | 3.37 | 2.07 | 2.97 |
| sft_limpo_estudo3ep_33M_30k | 210 | 3.41 | 2.39 | 2.95 | 3.01 | 2.95 | 3.48 | 2.20 | 3.03 |
| referencia | 70 | 4.56 | 4.26 | 3.79 | 4.83 | 4.76 | 4.86 | 3.60 | 4.51 |

## Faixa etária estimada do autor (% dos textos)

| execução | 3-5 | 6-8 | 9-11 | 12-14 | 15+ |
|---|---|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 15% | 85% | 0% | 0% | 0% |
| sft_limpo_estudo3ep_3M_30k | 2% | 95% | 3% | 0% | 0% |
| sft_limpo_estudo3ep_7M_30k | 0% | 77% | 23% | 0% | 0% |
| sft_limpo_estudo3ep_9M_30k | 0% | 74% | 26% | 0% | 0% |
| sft_limpo_estudo3ep_13M_30k | 0% | 64% | 36% | 0% | 0% |
| sft_limpo_estudo3ep_22M_30k | 0% | 52% | 48% | 0% | 0% |
| sft_limpo_estudo3ep_33M_30k | 0% | 50% | 50% | 0% | 0% |
| referencia | 0% | 13% | 60% | 27% | 0% |

## Faixa pedida x faixa estimada pelo avaliador

O avaliador estima a idade do autor pela maturidade da escrita. 'Acerto' = a faixa estimada é a faixa pedida; 'abaixo' = o texto parece de uma criança mais nova que o público pedido.

| execução | acerto | abaixo | acima | acerto 3 a 5 | acerto 6 a 8 | acerto 9 a 11 | acerto 12 a 14 |
|---|---|---|---|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 19% | 68% | 13% | 10% | 62% | 0% | 0% |
| sft_limpo_estudo3ep_3M_30k | 27% | 59% | 14% | 0% | 93% | 0% | 0% |
| sft_limpo_estudo3ep_7M_30k | 29% | 54% | 18% | 0% | 88% | 12% | 0% |
| sft_limpo_estudo3ep_9M_30k | 32% | 51% | 16% | 0% | 93% | 20% | 0% |
| sft_limpo_estudo3ep_13M_30k | 35% | 47% | 18% | 0% | 88% | 35% | 0% |
| sft_limpo_estudo3ep_22M_30k | 34% | 43% | 23% | 0% | 70% | 48% | 0% |
| sft_limpo_estudo3ep_33M_30k | 37% | 41% | 22% | 0% | 72% | 57% | 0% |
| referencia | 54% | 6% | 40% | 0% | 20% | 90% | 80% |

## Média geral por público pedido

| execução | 3 a 5 | 6 a 8 | 9 a 11 | 12 a 14 |
|---|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 1.94 | 1.76 | 1.75 | 1.73 |
| sft_limpo_estudo3ep_3M_30k | 2.49 | 2.29 | 2.15 | 2.19 |
| sft_limpo_estudo3ep_7M_30k | 2.87 | 2.61 | 2.48 | 2.51 |
| sft_limpo_estudo3ep_9M_30k | 2.73 | 2.63 | 2.55 | 2.59 |
| sft_limpo_estudo3ep_13M_30k | 2.87 | 2.86 | 2.68 | 2.61 |
| sft_limpo_estudo3ep_22M_30k | 3.13 | 3.03 | 2.88 | 2.91 |
| sft_limpo_estudo3ep_33M_30k | 3.06 | 3.09 | 2.98 | 3.00 |
| referencia | 4.40 | 4.43 | 4.53 | 4.62 |
