# Notas humanas x avaliador LLM: sft_limpo_final

## avaliador1 (80 textos avaliados)

Correlação de Spearman por texto (1 = mesma ordem; acima de ~0,5 é boa concordância) e diferença média (humano - LLM).

| critério | n | Spearman | diferença média |
|---|---|---|---|
| gramatica | 80 | 0.53 | 0.49 |
| coerencia | 80 | 0.62 | 0.36 |
| criatividade | 80 | 0.54 | -0.21 |
| segue_pedido | 80 | 0.55 | -0.04 |
| final_pedido | 80 | 0.52 | -0.12 |
| adequacao_publico | 80 | 0.60 | 0.01 |
| fatos | 48 | 0.42 | 0.29 |

Faixa etária estimada igual à do LLM em 31% dos 80 textos.


### Concordância detalhada

igual = mesma nota; ±1 = notas a até 1 ponto; última coluna = Spearman só com textos dos modelos (sem as referências, que esticam a escala).

| critério | igual | ±1 | Spearman sem referências |
|---|---|---|---|
| gramatica | 32% | 82% | 0.47 |
| coerencia | 40% | 81% | 0.52 |
| criatividade | 19% | 80% | 0.36 |
| segue_pedido | 38% | 86% | 0.44 |
| final_pedido | 32% | 78% | 0.39 |
| adequacao_publico | 24% | 76% | 0.53 |
| fatos | 35% | 83% | 0.16 |

### Faixa etária estimada: humano (linhas) x LLM (colunas)

| humano \ LLM | 3-5 | 6-8 | 9-11 | 12-14 |
|---|---|---|---|---|
| 3-5 | 1 | 27 | 3 | 0 |
| 6-8 | 0 | 16 | 9 | 0 |
| 9-11 | 0 | 6 | 5 | 2 |
| 12-14 | 0 | 1 | 7 | 3 |

A até uma faixa de distância: 95%. Spearman = 0.57.


### Média por modelo (humano | LLM, mesmos textos)

| execução | n | humano | LLM |
|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 10 | 1.55 | 1.78 |
| sft_limpo_estudo3ep_3M_30k | 10 | 2.02 | 2.40 |
| sft_limpo_estudo3ep_7M_30k | 10 | 3.18 | 2.73 |
| sft_limpo_estudo3ep_9M_30k | 10 | 2.75 | 2.58 |
| sft_limpo_estudo3ep_13M_30k | 10 | 3.00 | 2.75 |
| sft_limpo_estudo3ep_22M_30k | 10 | 3.55 | 2.98 |
| sft_limpo_estudo3ep_33M_30k | 10 | 2.90 | 2.78 |
| referencia | 10 | 4.32 | 4.60 |

Ordem dos modelos: Spearman humano x LLM = 0.90

