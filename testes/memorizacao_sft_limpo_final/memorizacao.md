# Os modelos decoram? Bateria sft_limpo_final

Trechos dos textos gerados que aparecem idênticos no treino. Tokens: ~0,8 palavra cada. A referência (texto do gerador, nunca visto no treino) é o controle: mostra a sobreposição natural de textos no mesmo estilo.


## Pré-treino (train.bin, 676 M tokens)

| grupo | textos | % 12-gramas no treino | % 24-gramas no treino | % 48-gramas no treino | maior trecho (média) | maior trecho (máx.) | textos com trecho ≥ 48 | ≥ 96 |
|---|---|---|---|---|---|---|---|---|
| 1M | 210 | 2.3% | 0.0% | 0.0% | 15 | 30 | 0 | 0 |
| 3M | 210 | 3.5% | 0.0% | 0.0% | 17 | 33 | 0 | 0 |
| 7M | 210 | 4.8% | 0.1% | 0.0% | 18 | 43 | 0 | 0 |
| 9M | 210 | 5.2% | 0.1% | 0.0% | 19 | 49 | 1 | 0 |
| 13M | 210 | 5.6% | 0.1% | 0.0% | 19 | 54 | 1 | 0 |
| 22M | 210 | 6.8% | 0.2% | 0.0% | 20 | 55 | 2 | 0 |
| 33M | 210 | 6.4% | 0.3% | 0.0% | 20 | 55 | 4 | 0 |
| referência | 70 | 6.1% | 0.2% | 0.0% | 19 | 35 | 0 | 0 |

### Maior trecho idêntico de cada grupo

- **1M** (30 tokens): “— Bom dia, pessoal! Hoje vamos conversar sobre um senhor muito importante chamado Marechal Rondon. Ele viveu há bastante tempo, lá”
- **3M** (33 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te incomodando…

— Papai, por que”
- **7M** (43 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando... O que foi?

— Pai, hoje na escola a professora falou sobre”
- **9M** (49 tokens): “— Filho, você ainda está acordado? Que horas são! Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando… O que foi?

— Papai, eu estava pensando… Como será que os antigos”
- **13M** (54 tokens): “— Olá, pessoal! Hoje vamos conversar sobre um homem muito importante chamado Marechal Rondon. Alguém já ouviu falar dele?

— Professora, quem foi ele? Era um herói?

— Boa pergunta, João! Sim, ele era um”
- **22M** (55 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando. O que foi?

— Pai, hoje na escola falaram sobre a Independência do Brasil. Mas eu não entendi direito”
- **33M** (55 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando. O que foi?

— Pai, hoje na escola falaram sobre a Independência do Brasil. Mas eu não entendi direito”
- **referência** (35 tokens): “— Foi aí que surgiu um cara esperto chamado Johannes Gutenberg. Ele viu que precisávamos de uma forma mais rápida de copiar livros.”

## SFT (30 mil textos)

| grupo | textos | % 12-gramas no treino | % 24-gramas no treino | % 48-gramas no treino | maior trecho (média) | maior trecho (máx.) | textos com trecho ≥ 48 | ≥ 96 |
|---|---|---|---|---|---|---|---|---|
| 1M | 210 | 0.7% | 0.0% | 0.0% | 10 | 22 | 0 | 0 |
| 3M | 210 | 1.2% | 0.0% | 0.0% | 12 | 30 | 0 | 0 |
| 7M | 210 | 1.6% | 0.0% | 0.0% | 13 | 43 | 0 | 0 |
| 9M | 210 | 1.9% | 0.0% | 0.0% | 13 | 41 | 0 | 0 |
| 13M | 210 | 2.0% | 0.0% | 0.0% | 13 | 43 | 0 | 0 |
| 22M | 210 | 2.5% | 0.1% | 0.0% | 14 | 55 | 1 | 0 |
| 33M | 210 | 2.3% | 0.1% | 0.0% | 14 | 55 | 1 | 0 |
| referência | 70 | 1.7% | 0.0% | 0.0% | 12 | 33 | 0 | 0 |

### Maior trecho idêntico de cada grupo

- **1M** (22 tokens): “. Vocês já ouviram falar dele? Ele viveu há muito tempo, lá no século XVIII,”
- **3M** (30 tokens): “— Nossa, foi incrível aquele museu hoje, né, Bia? Tanta coisa antiga! Mas o que me chamou mais atenção foi aquela parte sobre o”
- **7M** (43 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando... O que foi?

— Pai, hoje na escola a professora falou sobre”
- **9M** (41 tokens): “1888, finalmente aconteceu! O Imperador Dom Pedro II assinou uma lei chamada Lei Áurea. Essa lei dizia que a escravidão tinha acabado! Que alegria!”
- **13M** (43 tokens): “— Filho, você ainda está inquieto? Já passou da hora de dormir, mas parece que tem alguma coisa te incomodando. O que foi?

— Pai, hoje na escola falaram sobre o”
- **22M** (55 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando. O que foi?

— Pai, hoje na escola falaram sobre a Independência do Brasil. Mas eu não entendi direito”
- **33M** (55 tokens): “— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando. O que foi?

— Pai, hoje na escola falaram sobre a Independência do Brasil. Mas eu não entendi direito”
- **referência** (33 tokens): “Era uma vez, há muito tempo atrás, um homem chamado Oswaldo Cruz. Ele era um cientista muito inteligente e gostava de ajudar as pessoas.”
