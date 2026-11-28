# Perda de validação por faixa etária: pretreino

Entropia cruzada média por token nos textos de validação (nunca vistos no treino). Menor é melhor. Atenção: comparar faixas mistura idade e estilo; o mais informativo é ver como a diferença entre faixas muda com o tamanho do modelo.

## Textos gerados, por faixa etária pedida


| modelo | params | gerados 3 a 5 | gerados 6 a 8 | gerados 9 a 11 | gerados 12 a 14 | gerados (todos) |
|---|---|---|---|---|---|---|
| 1M | 918,592 | 2.576 | 2.806 | 3.002 | 3.133 | 2.894 |
| 3M | 2,623,616 | 2.145 | 2.290 | 2.453 | 2.588 | 2.373 |
| 7M | 6,886,080 | 1.856 | 1.933 | 2.067 | 2.198 | 2.009 |
| 9M | 8,392,960 | 1.819 | 1.883 | 2.008 | 2.136 | 1.956 |
| 13M | 12,457,280 | 1.722 | 1.771 | 1.889 | 2.013 | 1.841 |
| 22M | 22,618,752 | 1.608 | 1.630 | 1.733 | 1.852 | 1.695 |
| 33M | 32,515,584 | 1.566 | 1.579 | 1.677 | 1.792 | 1.642 |
| documentos | | 354 | 998 | 814 | 328 | 2,494 |

## Histórias geradas, por faixa


| modelo | params | gerados história 3 a 5 | gerados história 6 a 8 | gerados história 9 a 11 | gerados história 12 a 14 |
|---|---|---|---|---|---|
| 1M | 918,592 | 2.576 | 2.688 | 2.942 | 3.084 |
| 3M | 2,623,616 | 2.145 | 2.236 | 2.447 | 2.596 |
| 7M | 6,886,080 | 1.856 | 1.932 | 2.105 | 2.252 |
| 9M | 8,392,960 | 1.819 | 1.892 | 2.056 | 2.205 |
| 13M | 12,457,280 | 1.722 | 1.790 | 1.946 | 2.093 |
| 22M | 22,618,752 | 1.608 | 1.669 | 1.809 | 1.953 |
| 33M | 32,515,584 | 1.566 | 1.626 | 1.758 | 1.896 |
| documentos | | 354 | 509 | 408 | 169 |

## Textos sobre história gerados, por faixa


| modelo | params | gerados texto sobre história 6 a 8 | gerados texto sobre história 9 a 11 | gerados texto sobre história 12 a 14 |
|---|---|---|---|---|
| 1M | 918,592 | 2.906 | 3.053 | 3.175 |
| 3M | 2,623,616 | 2.336 | 2.458 | 2.581 |
| 7M | 6,886,080 | 1.933 | 2.034 | 2.152 |
| 9M | 8,392,960 | 1.876 | 1.968 | 2.077 |
| 13M | 12,457,280 | 1.755 | 1.840 | 1.945 |
| 22M | 22,618,752 | 1.596 | 1.669 | 1.766 |
| 33M | 32,515,584 | 1.538 | 1.608 | 1.704 |
| documentos | | 489 | 406 | 159 |

## Por fonte (faixa etária aproximada)


| modelo | params | tinystories (3-4) | historinhas (~5-10) | tinystories oficial (3-4) |
|---|---|---|---|---|
| 1M | 918,592 | 2.205 | 2.395 | 2.212 |
| 3M | 2,623,616 | 1.801 | 1.926 | 1.808 |
| 7M | 6,886,080 | 1.543 | 1.621 | 1.550 |
| 9M | 8,392,960 | 1.506 | 1.582 | 1.514 |
| 13M | 12,457,280 | 1.429 | 1.489 | 1.437 |
| 22M | 22,618,752 | 1.334 | 1.377 | 1.341 |
| 33M | 32,515,584 | 1.299 | 1.333 | 1.305 |
| documentos | | 5,126 | 4,807 | 21,990 |

## Ganho relativo ao menor modelo (1M), em % de redução da perda

| modelo | 3 a 5 | 6 a 8 | 9 a 11 | 12 a 14 | tinystories | historinhas |
|---|---|---|---|---|---|---|
| 1M | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 3M | 16.7% | 18.4% | 18.3% | 17.4% | 18.3% | 19.6% |
| 7M | 27.9% | 31.1% | 31.2% | 29.8% | 30.0% | 32.3% |
| 9M | 29.4% | 32.9% | 33.1% | 31.8% | 31.7% | 33.9% |
| 13M | 33.1% | 36.9% | 37.1% | 35.8% | 35.2% | 37.8% |
| 22M | 37.6% | 41.9% | 42.3% | 40.9% | 39.5% | 42.5% |
| 33M | 39.2% | 43.7% | 44.1% | 42.8% | 41.1% | 44.3% |
