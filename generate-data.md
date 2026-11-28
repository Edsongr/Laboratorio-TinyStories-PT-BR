# Geração de dados
> Tarefa: Usar um modelo pelo Ollama, para gerar dados, irá rodar no runpod em uma placa simular a configuração: RTX A5000 | 24GB VRAM | 25GB RAM
> Quero usar todo pontencia da placa, então se for necessário vamos criar 2 ou mais geradores de dados.

## Objetivo final do Laboratorio
> O objetivo é replicar o estudo TinyStories para PT-BR, com modelos nos tamanhos 1M, 3M, 7M, 9M, 13M, 22M e 33M.
> Quero saber a partir de qual modelo em PT-BR teremos uma coerencia na escrita. 

## Regras
> Não iremos usar dados da web, vamos usar um modelo maior para gerar os dados.
> O modelo maior será orientado a gerar histórias infantis/juvenis, que representaram 50% dos dados
> Fatos historicos gerais do mundo, em narativas simples, usar dialogo simples e com analogias, que representaram 50% dos dados 

## Em caso de outros geradores
> Se sobrar espaço para rodar outros gerados, também iremos rodar gerados de poemas, poesias, e letras de musicas. As letras de musicas precisam representar pelo menos 60% e devem ter uma logica na historia, e muitas precisam ter refrão com rimas, e letras com pelo menos 2 paragrados e 1 refrão. 
>> As rimas precisam varias entre os tipos: [ABC], [ABAB], [AABB], [ABCC].


## Sobre os dados
> Precisaremos dos dados de treinamento, o do laboratorio dos modelos tiny, precisam ter pelo menos 3Gb de dados.
> O do modelo de letras/musica, gerar o quanto conseguir, podendo passar de 30Gb (caso consiga em 24h).



## Trecho do Historico do Chat com Claude Online
Recomendação: de 2,5 a 3 GB de texto único, treinando 1 a 2 épocas. Isso dá margem para o modelo de 33M e uma folga para descartar o que não passar no filtro de qualidade.

3. O gargalo vai ser gerar os dados, não treinar

Treinar é barato. O de 33M com 700M de tokens custa por volta de 1,4 × 10¹⁷ operações. Numa GPU como uma RTX 4090 ou uma L4, isso leva de uma a algumas horas. Os sete modelos juntos cabem em um ou dois dias de GPU.

Gerar 2,5 GB de texto sintético é caro. São cerca de 600 a 700 milhões de tokens de saída de um modelo grande:

Localmente, com vLLM (bem mais rápido que o Ollama para geração em lote) numa A100 ou H100, rodando um modelo médio, a taxa típica fica entre 2 e 5 mil tokens por segundo. Isso dá algo como 40 a 100 horas de GPU.
Por API, com um modelo barato, o custo fica na casa de algumas centenas de dólares, dependendo do preço por milhão de tokens de saída.

São estimativas de ordem de grandeza: a taxa real depende muito do modelo e da GPU. É por isso que 6 GB não compensa: dobraria esse custo com ganho marginal para modelos desse tamanho.

Sugestão: gere em etapas (250 MB, 500 MB, 1 GB, 2,5 GB) e salve cada etapa separadamente. Isso dá de brinde um segundo experimento: o efeito da quantidade de dados, além do efeito do tamanho do modelo. Se a curva de perda do modelo de 33M parar de melhorar em 1,5 GB, você economiza o resto da geração.

4. Diversidade importa mais que volume

O que fez o TinyStories funcionar não foi o tamanho, foi a variedade controlada. Com 2,5 GB de diálogos repetitivos, o modelo aprende a repetir. Use o mesmo truque do estudo original:

Uma lista de umas 1.500 a 2.000 palavras básicas do português, nível infantil ou cotidiano.
Para cada diálogo, sortear um substantivo, um verbo e um adjetivo obrigatórios.
Sortear também características: número de personagens, cenário (escola, feira, casa da avó), tom (alegre, triste, engraçado), um conflito, uma reviravolta, um final.
Variar o estilo do texto: diálogo puro, narração com diálogo, história contada em primeira pessoa.
Remover duplicatas e quase-duplicatas no final.

Mais uma dica: misture diálogos e pequenas narrativas no pré-treino. A narrativa é o que ensina causa e efeito (“ele caiu, por isso chorou”), que é a base da coerência. Diálogo puro tende a ficar em trocas curtas.

5. O tokenizador e a contagem de parâmetros

Esse ponto pesa muito nos modelos menores. Os parâmetros da camada de embedding são tamanho do vocabulário × dimensão. Com um vocabulário de 32 mil tokens e dimensão 64, a embedding sozinha teria 2 milhões de parâmetros, duas vezes o tamanho total do seu modelo de “1M”.

O estudo original usou só os 10 mil tokens mais comuns. Para o português com vocabulário simples, eu treinaria um tokenizador próprio de 8 mil tokens, com embeddings compartilhados entre entrada e saída (tied embeddings). Também decida desde o início se a contagem de “1M, 3M...” inclui ou não a embedding, e use o mesmo critério em todos.

Uma configuração possível, com vocabulário de 8 mil e a conta aproximada 12 × camadas × dim² + 8000 × dim:

Modelo	Dimensão	Camadas	Cabeças	Parâmetros (aprox.)
1M	64	8	2	~0,9M
3M	128	8	4	~2,6M
7M	192	12	3	~6,9M
9M	256	8	4	~8,3M
13M	320	8	5	~12,4M
22M	384	11	6	~22,5M
33M	512	9	8	~32,4M

Como o estudo original também comparou profundidade e largura, vale guardar a mesma liberdade. Se o objetivo for medir só o efeito do tamanho, mantenha o mesmo número de camadas em todos e varie só a dimensão.

Também ajuste a learning rate pelo tamanho: modelos menores aceitam valores maiores (em torno de 1e-3 a 3e-3 para o de 1M) e os maiores pedem valores menores (em torno de 5e-4 a 1e-3 para o de 33M).

6. Quantas linhas no SFT

Um detalhe sobre o estudo original: até onde sei, não houve uma etapa de SFT separada. Os modelos Instruct foram treinados num dataset em que cada história vinha precedida das instruções (palavras obrigatórias, uma frase que precisava aparecer, características, um resumo). Separar pré-treino e SFT, como você planeja, é uma extensão do estudo, e uma boa, porque permite medir quanto do comportamento vem de cada etapa.

Para o SFT com diálogos simples, recomendo:

De 20 a 30 mil exemplos no total, algo entre 10 e 20 milhões de tokens.
De mil a 2 mil exemplos separados para avaliação, que nunca entram no treino.

Por que esse número: modelos grandes conseguem aprender um formato com mil exemplos de alta qualidade, mas modelos pequenos generalizam menos e precisam ver o formato muitas mais vezes. E como o SFT é bem menor que o pré-treino, não há risco de “apagar” o que foi aprendido.

Dá para medir isso em vez de chutar: treine o SFT com 5, 10, 20 e 30 mil exemplos e veja onde cada tamanho de modelo para de melhorar. Esse seria um resultado interessante: é provável que o ponto de saturação seja diferente para o modelo de 1M e para o de 33M.

Também vale variar o tipo de tarefa no SFT, e não só ter “pedido → diálogo”:

continuar um diálogo começado;
responder como um dos personagens;
resumir uma história;
escrever com palavras obrigatórias (como no estudo original).
Resumo
Item	Recomendação
Pré-treino	2,5 a 3 GB de texto único (~700M tokens), gerado em etapas
Épocas	1 a 2, as mesmas para todos os modelos
Tokenizador	Próprio, ~8 mil tokens, embeddings compartilhados
SFT	20 a 30 mil exemplos + 1 a 2 mil para avaliação
Avaliação	Um “GPT-Eval” em português, com um modelo grande dando notas de gramática, coerência e criatividade

Se quiser, o próximo passo pode ser o script gerador: a lista de palavras, o sorteio de temas e características, a geração em lote com vLLM (para aproveitar a GPU do RunPod), a remoção de duplicatas e a gravação em etapas no seu volume /workspace.