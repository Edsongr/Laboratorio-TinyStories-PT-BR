# Análise dos resultados: TinyStories em português do Brasil

Sete modelos de linguagem (de 0,9 M a 32,5 M de parâmetros) foram treinados do zero, com o mesmo corpus de ~3 GB de histórias infantis e textos sobre história em português e com o mesmo número de tokens. Depois, cada um passou pelo mesmo ajuste por instrução (SFT). O estudo responde três perguntas:

1. Os resultados do TinyStories se repetem em português?
2. A partir de que tamanho o modelo escreve texto coerente e segue o pedido?
3. A partir de que tamanho ele respeita a faixa etária pedida?

Os gráficos estão em [relatorio/relatorio.html](relatorio/relatorio.html), e os exemplos de pedido e resposta em [relatorio/exemplos.md](relatorio/exemplos.md).

## Resumo

- **A qualidade cresce com o tamanho, sem saltos bruscos.** A nota média do avaliador LLM vai de 1,77 (1M) a 3,03 (33M), numa escala de 1 a 5. O texto de referência, escrito pelo modelo gerador, tem 4,51. A perda de validação cai de 2,92 para 1,69.
- **O maior ganho acontece até o 7M.** Do 1M ao 7M, a nota sobe 0,81 ponto. Do 7M ao 33M, sobe só mais 0,45. O 7M e o 9M são estatisticamente iguais, e o 22M e o 33M também.
- **Gramática vem antes de coerência**, como no TinyStories. A coerência é o critério mais baixo em todos os tamanhos: no 33M ela tem 2,39, contra 3,41 da gramática. Nenhum modelo chega a escrever textos coerentes de forma consistente.
- **Os modelos adaptam a forma do texto à faixa etária desde o menor tamanho.** Com o pedido de uma faixa mais velha, as frases ficam mais longas. A maturidade do conteúdo para 12–14 anos só aparece a partir do 7M. A adequação ao público sobe de 2,0 para 3,5, e a referência tem 4,9.
- **Os modelos não decoram.** A fração dos textos gerados que aparece igual no treino é a mesma dos textos de referência, que nunca foram treinados (6,4% contra 6,1% em sequências de 12 tokens). O maior trecho igual tem cerca de 44 palavras e é uma abertura de fórmula.
- **O avaliador LLM é confiável para ordenar os modelos** (Spearman de 0,86 com a pessoa que avaliou) e razoável texto a texto (0,61).

Citações do TinyStories: Eldan e Li, 2023, arXiv:2305.07759, conferidas na versão HTML do artigo.

## Montagem do experimento

| Item | Valor |
|---|---|
| Modelos | 1M, 3M, 7M, 9M, 13M, 22M, 33M (transformer só-decodificador, RoPE, RMSNorm, vocabulário BPE de 8.192) |
| Pré-treino | 675,7 M de tokens por época, 3 épocas = 2,03 bi de tokens para todos os modelos |
| Corpus | 1/3 de textos gerados (Gemma 3 12B, 3 a 14 anos), 1/3 de Historinhas (~5 a 10 anos), 1/3 de TinyStories traduzido (3 a 4 anos) |
| SFT | 30 mil pares pedido → texto, 3 épocas, sem o artefato "— —" (limpo com `07_limpar_sft.py`) |
| Bateria de testes | 70 pedidos nunca vistos (10 por grupo tipo × público), 3 amostras cada = 210 textos por modelo; temperatura 0,7, top-k 50 |
| Avaliador LLM | DeepSeek V4 Pro (sem raciocínio), rubrica de 1 a 5 com âncoras; 1.540 textos, incluindo as 70 referências |
| Avaliação humana | 1 pessoa, às cegas, 80 textos (10 por modelo + 10 referências) |

A **referência** é o texto que o modelo gerador escreveu para o mesmo pedido. Ela funciona como teto: mostra o que seria um texto bom para aquele pedido, medido do mesmo jeito.

Os intervalos de confiança abaixo são de 95%, por bootstrap sobre os 70 pedidos. As 3 amostras de um mesmo pedido não são independentes, por isso o sorteio é feito por pedido, e não por texto.

## 1. Os resultados do TinyStories se repetem em português?

**Em parte. As tendências se repetem, mas o nível absoluto de qualidade fica bem abaixo.**

**O que se repete:**

- **A perda cai de forma regular com o tamanho**, sem sobreajuste nas 3 épocas: 2,92 → 2,41 → 2,05 → 2,00 → 1,89 → 1,74 → 1,69. A perda de validação continua caindo até o último passo em todos os modelos.
- **A gramática vem antes da coerência.** O TinyStories conclui que "a gramática pode ser dominada por modelos relativamente pequenos, e a consistência e a criatividade só surgem em tamanhos maiores" (seção 3.1). Aqui acontece o mesmo:

| Modelo | Gramática | Coerência | Criatividade | Segue o pedido | Final pedido | Adequação ao público | Fatos (história) |
|---|---|---|---|---|---|---|---|
| 1M | 2,12 | 1,21 | 2,12 | 1,88 | 1,31 | 2,01 | 1,07 |
| 3M | 2,44 | 1,82 | 2,51 | 2,23 | 1,99 | 2,49 | 1,22 |
| 7M | 2,80 | 2,00 | 2,80 | 2,58 | 2,41 | 2,90 | 1,44 |
| 9M | 2,86 | 2,01 | 2,78 | 2,53 | 2,47 | 3,00 | 1,49 |
| 13M | 3,01 | 2,09 | 2,87 | 2,68 | 2,65 | 3,14 | 1,76 |
| 22M | 3,31 | 2,33 | 2,98 | 2,94 | 2,88 | 3,37 | 2,07 |
| 33M | 3,41 | 2,39 | 2,95 | 3,01 | 2,95 | 3,48 | 2,20 |
| referência | 4,56 | 4,26 | 3,79 | 4,83 | 4,76 | 4,86 | 3,60 |

- **A criatividade para de crescer cedo.** Ela fica entre 2,8 e 3,0 desde o 7M.
- **A correção histórica é o mais difícil.** Nos textos sobre história, os fatos vão de 1,07 a 2,20. Mesmo o 33M inventa datas, pessoas e lugares com frequência. Exemplos: o "aviãozinho chamado Vostok 1" dos irmãos Wright, no 7M, e o "Rio de Janeiro" na construção das pirâmides, no 1M.

**O que não se repete:**

- **O nível absoluto.** No TinyStories, modelos com menos de 10 M de parâmetros já escrevem "histórias fluentes e consistentes, com vários parágrafos" (resumo do artigo), e o maior modelo treinado, com ~80 M, chega a notas quase perfeitas de gramática e consistência (seção 3.1). Aqui, o 9M tem coerência de 2,01, e o 33M tem 2,39: entre "trechos soltos" (2) e "dá para seguir o fio, mas há contradições" (3).

**Explicações prováveis,** não testadas isoladamente neste estudo:

- **A tarefa é mais difícil.** O TinyStories usa só histórias para crianças de 3 a 4 anos, com vocabulário restrito. Aqui o corpus vai de 3 a 14 anos, metade dos textos gerados trata de fatos históricos, e os pedidos do SFT têm até 10 restrições ao mesmo tempo (palavras, personagens, cenário, tom, problema, formato, final...).
- **O português tem mais flexão.** Isso aumenta o número de formas de palavra, e o vocabulário de 8 mil tokens fragmenta mais o texto.
- **O avaliador é mais rígido que a pessoa** em gramática e coerência, por cerca de meio ponto (seção 4). Mesmo assim, as notas humanas para os modelos ficam entre 1,6 e 3,6.

## 2. A partir de que tamanho o modelo escreve com coerência e segue o pedido?

**Não há um limiar dentro da faixa testada. O que existe é um salto até o 7M, seguido de ganhos menores.**

Nota média dos 6 critérios (avaliador LLM, intervalo de 95%):

| Modelo | Nota | Diferença para o anterior |
|---|---|---|
| 1M | 1,77 [1,73; 1,82] | |
| 3M | 2,25 [2,18; 2,32] | +0,47 [+0,41; +0,54] |
| 7M | 2,58 [2,52; 2,65] | +0,34 [+0,29; +0,39] |
| 9M | 2,61 [2,55; 2,67] | +0,02 [−0,04; +0,09] (empate) |
| 13M | 2,74 [2,67; 2,81] | +0,13 [+0,07; +0,19] |
| 22M | 2,97 [2,89; 3,04] | +0,23 [+0,17; +0,29] |
| 33M | 3,03 [2,96; 3,10] | +0,06 [−0,00; +0,13] (empate) |

- **Até o 7M**, o modelo passa a usar o formato do pedido: personagens, palavras e estrutura. As palavras obrigatórias aparecem em 23% dos textos do 1M, em 28% no 3M e em 40% no 7M. Depois disso a aderência quase não sobe (43% no 33M, contra 96% da referência).
- **O empate entre 7M e 9M** pode ter relação com a arquitetura. O 7M tem 12 camadas e o 9M tem 8. O TinyStories observou que "a profundidade do modelo é mais importante para manter a consistência com o conteúdo do que para gerar linguagem sintaticamente correta" (seção 3.1). O mesmo artigo, porém, liga o surgimento da consistência ao aumento da dimensão, de 64 para 128, e trata essas relações como apenas indicativas. Com uma única semente por modelo, não dá para separar esse efeito do acaso.
- **O 22M e o 33M também empatam** na nota geral, embora a perda ainda caia (1,74 → 1,69).
- **Usando a âncora da rubrica,** coerência 3 = "dá para seguir o fio". Nenhum modelo chega a 3 de média. Os textos dos modelos maiores costumam começar bem e se perder no meio: o tema muda, os personagens trocam de papel, ou há eventos sem causa.

## 3. A partir de que tamanho o modelo respeita a faixa etária pedida?

**A forma se adapta desde o 1M. O conteúdo se adapta parcialmente a partir do 7M. A adequação nunca chega ao nível da referência.**

**Adequação ao público** (avaliador LLM, por faixa pedida):

| Modelo | 3 a 5 | 6 a 8 | 9 a 11 | 12 a 14 |
|---|---|---|---|---|
| 1M | 2,27 | 2,02 | 1,97 | 1,92 |
| 7M | 3,57 | 2,95 | 2,72 | 2,72 |
| 22M | 3,80 | 3,48 | 3,25 | 3,17 |
| 33M | 3,77 | 3,60 | 3,33 | 3,35 |
| referência | 4,70 | 4,80 | 4,90 | 4,95 |

- **A faixa de 3 a 5 anos é a mais fácil** para os modelos e chega perto de 3,8 a partir do 22M. Para as faixas mais velhas, os modelos ficam 1,5 ponto abaixo da referência.

**A forma do texto acompanha a faixa desde o 1M.** Nas histórias, o número de palavras por frase cresce com a faixa pedida:

| | 3 a 5 | 6 a 8 | 9 a 11 | 12 a 14 |
|---|---|---|---|---|
| 1M | 4,7 | 4,9 | 6,1 | 5,6 |
| 33M | 4,4 | 5,7 | 7,1 | 7,1 |
| referência | 5,0 | 6,1 | 7,4 | 8,5 |

**A maturidade do conteúdo diferencia menos.** O avaliador estimou a idade que o autor parece ter. É a mesma pergunta do TinyStories, que pede a idade provável do "estudante" que escreveu o texto (seção 3):
- Para pedidos de 3 a 11 anos, os modelos escrevem como um autor de 6 a 8 anos, qualquer que seja a faixa pedida.
- **A partir do 7M, os textos pedidos para 12 a 14 anos passam a parecer mais maduros** (idade média estimada sobe de ~6–8 para entre 6–8 e 9–11).
- No 33M, os textos de 9 a 11 anos também começam a se separar.
- A referência separa as quatro faixas.
- As faixas de 9 a 11 e de 12 a 14 anos se parecem muito, também nos dados de treino. O próprio gerador quase não as diferencia.

**Perda por faixa:** a perda de validação nos textos para 12 a 14 anos fica acima da perda nos textos para 3 a 5 anos. A diferença diminui com o tamanho: 0,56 no 1M, 0,34 no 7M, 0,23 no 33M. Os modelos maiores aprendem proporcionalmente mais os textos mais exigentes. A faixa de 3 a 5 anos é a que menos ganha com o tamanho: −39% de perda do 1M ao 33M, contra −43% a −44% nas outras.

**Leitura:**
- Desde o menor tamanho, o modelo aprende que "público mais velho" pede frases mais longas.
- Escrever um conteúdo mais maduro para 12 a 14 anos começa por volta do 7M.
- Nenhum modelo testado chega a ser adequado (nota 4 ou mais) para as faixas acima de 5 anos.

## 4. O avaliador LLM é confiável?

Uma pessoa avaliou às cegas 80 textos com a mesma rubrica, sem saber qual modelo escreveu cada um e sem ver as notas do LLM.

| Critério | Spearman | Spearman sem referências | Nota igual | A até 1 ponto | Humano − LLM |
|---|---|---|---|---|---|
| gramática | 0,53 | 0,47 | 32% | 82% | +0,49 |
| coerência | 0,62 | 0,52 | 40% | 81% | +0,36 |
| criatividade | 0,54 | 0,36 | 19% | 80% | −0,21 |
| segue o pedido | 0,55 | 0,44 | 38% | 86% | −0,04 |
| final pedido | 0,52 | 0,39 | 32% | 78% | −0,12 |
| adequação ao público | 0,60 | 0,53 | 24% | 76% | +0,01 |
| fatos (história) | 0,42 | 0,16 | 35% | 83% | +0,29 |

- **Ordem dos modelos:** Spearman de 0,86 entre as médias por modelo. Pessoa e avaliador concordam sobre quais modelos são melhores. As inversões na média humana (o 7M acima do 9M, o 22M acima do 33M) vêm de ter só 10 textos por modelo.
- **Texto a texto:** a concordância é moderada (0,61 na média dos 6 critérios), na faixa que costuma ser relatada para juízes LLM.
- **Viés:** o LLM é mais rígido em gramática e coerência, e um pouco mais generoso em criatividade.
- **Faixa etária do autor:** humano e LLM ficam a até uma faixa de distância em 95% dos textos, mas o LLM quase não usa "3-5". Onde a pessoa marcou 3-5, ele marcou 6-8 em 27 de 31 casos.

  Como a pergunta é sobre a idade do autor e não sobre o público, essa estimativa mede a maturidade da escrita. Ela não diz se o texto serve para a faixa pedida. Por isso a pergunta 3 usa o critério "adequação ao público", que concorda bem com a pessoa (0,60; diferença média de 0,01).

## 5. Os modelos decoram?

Todos os 1.540 textos foram comparados, por busca exata, com os 676 M de tokens do pré-treino e os 30 mil textos do SFT ([treino/12_memorizacao.py](treino/12_memorizacao.py)).

| | % de 12-gramas no treino | % de 24-gramas | Maior trecho igual | Textos com trecho ≥ 96 tokens |
|---|---|---|---|---|
| 1M | 2,3% | 0,0% | 30 tokens | 0 |
| 7M | 4,8% | 0,1% | 43 tokens | 0 |
| 33M | 6,4% | 0,3% | 55 tokens | 0 |
| referência (nunca treinada) | 6,1% | 0,2% | 35 tokens | 0 |

- **Os modelos repetem trechos do treino na mesma proporção que um texto novo do mesmo estilo.** A fração sobe com o tamanho, porque os modelos maiores usam mais as expressões comuns do corpus, mas fica no nível do controle.
- **O maior trecho igual é uma abertura de fórmula,** comum a muitos textos do treino: "— Filho, você ainda está acordado? Já passou da hora de dormir, mas parece que tem alguma coisa te preocupando. O que foi?" Não é uma história decorada.

## Limitações

- **Uma semente por modelo.** As diferenças pequenas entre tamanhos vizinhos (7M × 9M, 22M × 33M) podem mudar com outra semente de treino.
- **A arquitetura não muda só o tamanho.** O número de camadas e a taxa de aprendizado variam entre os modelos (o 7M tem 12 camadas; o 9M e o 13M têm 8). A família `largura`, com 8 camadas fixas, isolaria o efeito da largura, mas não foi treinada.
- **Uma única pessoa avaliou, com 10 textos por modelo.** Não há medida de concordância entre pessoas, que seria o teto para o avaliador LLM.
- **Um único avaliador LLM**, de família diferente da do gerador. Outro juiz pode ter outro viés de escala.
- **A referência não é perfeita.** O gerador (Gemma 3 12B quantizado) tem nota 3,60 em fatos históricos. O teto real de "fatos" é mais baixo que o dos outros critérios.
- **A métrica automática de palavras** aceita flexões simples, mas não sinônimos nem paráfrases.
- **A pergunta de idade estimada** seguiu o TinyStories (idade do aluno que escreveu o texto) e, por isso, não mede diretamente a adequação ao público. As faixas também são diferentes: o TinyStories usa 3 ou menos, 4-5, 6-7, 8-9, 10-12 e 13-16; aqui foram usadas as faixas dos pedidos (3-5, 6-8, 9-11, 12-14, 15+).
- **Os modelos viram muito mais dados por parâmetro do que o recomendado para eficiência de computação** (62 a 2.207 tokens por parâmetro, contra ~20 do Chinchilla). Isso favorece os modelos pequenos, mas não muda a ordem entre eles.

## Próximos passos possíveis

- **Segunda pessoa avaliadora** nos mesmos 80 textos, para medir a concordância entre pessoas (o `comparar` já calcula isso).
- **Mais sementes** para 7M, 9M, 22M e 33M, para confirmar os empates.
- **Família `largura`** (mesmo número de camadas), para separar profundidade e largura.
- **Bateria de continuação livre** nos modelos só com pré-treino, para medir a qualidade antes do SFT.
- **Comparação entre o SFT com e sem o artefato "— —"** (`sft_estudo3ep_*` × `sft_limpo_estudo3ep_*`).

## Como reproduzir

```bash
source .venv/bin/activate
python treino/08_testes.py runs/sft_limpo_estudo3ep_{1M,3M,7M,9M,13M,22M,33M}_30k/final.pt \
    --nome sft_limpo_final --por-grupo 10 -n 3 --seed 2026
python treino/10_perda_faixa.py runs/estudo3ep_{1M,3M,7M,9M,13M,22M,33M}/final.pt --sem-oficial --nome pretreino
python treino/09_avaliar_llm.py notas testes/sft_limpo_final --backend openai \
    --base-url https://inference.do-ai.run --model deepseek-v4-pro-0813 --extra '{"reasoning_effort": "none"}'
python treino/09_avaliar_llm.py humano testes/sft_limpo_final        # amostra cega
python treino/09_avaliar_llm.py comparar testes/sft_limpo_final
python treino/09_avaliar_llm.py resumo testes/sft_limpo_final
python treino/12_memorizacao.py --bateria testes/sft_limpo_final
python treino/11_relatorio.py
```
