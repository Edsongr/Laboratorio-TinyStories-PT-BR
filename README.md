# lab_tiny — TinyStories em português do Brasil

Laboratório para replicar, em PT-BR, o estudo **TinyStories** (Eldan & Li, 2023): descobrir a partir de que tamanho um modelo de linguagem pequeno, treinado do zero com textos simples, passa a escrever com **gramática correta e coerência** (começo, meio e fim, causa e consequência).

> **Neste repositório:** código ([datagen/](datagen/), [treino/](treino/)), análise ([analise.md](analise.md)),
> relatório ([relatorio/](relatorio/)), resultados das avaliações ([testes/](testes/)) e logs de treino
> ([runs/](runs/), sem os pesos). Os **modelos** (pré-treino e SFT) e os **dados gerados** estão no Hugging Face,
> na coleção [lab-tiny-ptbr](https://huggingface.co/collections/edsongr/lab-tiny-ptbr-6b0ab914f9d501e3a82a641b):
> o dataset [edsongr/lab-tiny-ptbr-dados](https://huggingface.co/datasets/edsongr/lab-tiny-ptbr-dados) e os modelos
> [1M](https://huggingface.co/edsongr/lab-tiny-ptbr-1M), [3M](https://huggingface.co/edsongr/lab-tiny-ptbr-3M),
> [7M](https://huggingface.co/edsongr/lab-tiny-ptbr-7M), [9M](https://huggingface.co/edsongr/lab-tiny-ptbr-9M),
> [13M](https://huggingface.co/edsongr/lab-tiny-ptbr-13M), [22M](https://huggingface.co/edsongr/lab-tiny-ptbr-22M) e
> [33M](https://huggingface.co/edsongr/lab-tiny-ptbr-33M).
> Para rodar os scripts, baixe os dados para `dataset_lab/data/` e os pesos para `runs/`.

## Objetivo

- Treinar do zero uma família de modelos nos tamanhos **1M, 3M, 7M, 9M, 13M, 22M e 33M** parâmetros.
- Todos os modelos treinam com **o mesmo corpus de ~3 GB de texto** e o mesmo número de épocas (**3**, ou 2,03 bi de tokens). Assim, a única variável é o tamanho do modelo.
- Avaliar gramática, coerência, criatividade, aderência ao pedido e adequação à faixa etária com um modelo-juiz (um "GPT-Eval" PT-BR, como no estudo original), validado por uma avaliação humana às cegas.
- Perguntas do estudo: (1) os resultados do TinyStories se repetem em português? (2) a partir de que tamanho o modelo escreve com coerência e segue o pedido? (3) a partir de que tamanho ele respeita a faixa etária pedida?
- Experimento extra: como cada fonte de dados está guardada separadamente, dá para medir o efeito da **origem dos dados** (gerados aqui, Historinhas, TinyStories traduzido) e da **quantidade** (as etapas de 250 MB, 500 MB e 1 GB).

### Arquiteturas (família `estudo`)

Transformer decoder-only com RoPE, RMSNorm, MLP GELU 4x, embeddings compartilhados entre entrada e saída e contexto de 1.024 tokens. Usa o tokenizador próprio `bpe_8k` (vocabulário de 8.192). Os nomes (1M, 3M...) contam o total de parâmetros, **com** a embedding. Contagem real feita pelo [treino/03_create_models.py](treino/03_create_models.py):

| Modelo | Dim | Camadas | Cabeças | Total | Sem embedding | LR máx. |
|---|---|---|---|---|---|---|
| 1M  | 64  | 8  | 2 | 918.592    | 394.304    | 3e-3   |
| 3M  | 128 | 8  | 4 | 2.623.616  | 1.575.040  | 2e-3   |
| 7M  | 192 | 12 | 3 | 6.886.080  | 5.313.216  | 1,5e-3 |
| 9M  | 256 | 8  | 4 | 8.392.960  | 6.295.808  | 1,2e-3 |
| 13M | 320 | 8  | 5 | 12.457.280 | 9.835.840  | 1e-3   |
| 22M | 384 | 11 | 6 | 22.618.752 | 19.473.024 | 8e-4   |
| 33M | 512 | 9  | 8 | 32.515.584 | 28.321.280 | 6e-4   |

Também existe a família `largura` (8 camadas em todos os modelos, variando só a dimensão), para isolar o efeito do tamanho.

## Resultados

A análise completa está em [analise.md](analise.md). Os gráficos estão no [relatório online](https://edsongr.github.io/Laboratorio-TinyStories-PT-BR/relatorio/relatorio.html) (o arquivo é o [relatorio/relatorio.html](relatorio/relatorio.html); Ctrl+P exporta em PDF).

| Modelo | Perda de validação (pré-treino, gerados) | Perda (SFT) | Nota média do avaliador LLM (1 a 5) | Coerência | Adequação ao público | Palavras pedidas usadas |
|---|---|---|---|---|---|---|
| 1M | 2,919 | 2,732 | 1,77 | 1,21 | 2,01 | 23% |
| 3M | 2,407 | 2,251 | 2,25 | 1,82 | 2,49 | 28% |
| 7M | 2,050 | 1,917 | 2,58 | 2,00 | 2,90 | 40% |
| 9M | 1,997 | 1,873 | 2,61 | 2,01 | 3,00 | 40% |
| 13M | 1,886 | 1,767 | 2,74 | 2,09 | 3,14 | 39% |
| 22M | 1,742 | 1,631 | 2,97 | 2,33 | 3,37 | 42% |
| 33M | 1,691 | 1,579 | 3,03 | 2,39 | 3,48 | 43% |
| referência (texto do gerador) | | | 4,51 | 4,26 | 4,86 | 96% |

**Perda de validação do pré-treino por fonte** (entropia cruzada por token, no último passo, em textos nunca vistos):

| Modelo | Gerados (Gemma 3) | Historinhas | TinyStories-pt-BR |
|---|---|---|---|
| 1M | 2,919 | 2,419 | 2,221 |
| 3M | 2,407 | 1,953 | 1,823 |
| 7M | 2,050 | 1,654 | 1,570 |
| 9M | 1,997 | 1,614 | 1,534 |
| 13M | 1,886 | 1,524 | 1,458 |
| 22M | 1,742 | 1,412 | 1,365 |
| 33M | 1,691 | 1,370 | 1,330 |

A primeira tabela usa o split dos gerados, o mais difícil das três fontes: os textos são mais longos e variados, com 4 faixas etárias e textos sobre história. Os pedidos da bateria de avaliação também seguem o estilo dos gerados.

- **A qualidade cresce com o tamanho, sem saltos bruscos.** O maior ganho acontece até o 7M. Os pares 7M × 9M e 22M × 33M ficam estatisticamente empatados.
- **Gramática vem antes de coerência**, como no TinyStories. Nenhum modelo testado escreve textos coerentes de forma consistente.
- **Faixa etária:** a forma do texto (tamanho das frases) acompanha a faixa pedida desde o 1M. O conteúdo mais maduro para 12–14 anos aparece a partir do 7M. A adequação nunca chega à da referência.
- **Os modelos não decoram:** a sobreposição com o treino é igual à de textos novos do mesmo estilo.
- **Avaliador LLM:** DeepSeek V4 Pro. Concorda com a avaliação humana na ordem dos modelos (Spearman 0,86) e de forma moderada texto a texto (0,61).

## Dados

Meta: **~3 GB de texto único** (medido em bytes UTF-8 só do campo de texto, sem metadados), vindos de três fontes, cada uma guardada separadamente para poder ser citada e analisada no estudo.

| Fonte | Volume usado | Registros (aprox.) | Faixa etária aproximada | Situação |
|---|---|---|---|---|
| Gerados neste laboratório | **1.005,6 MB** | 508.774 | 3 a 14 anos (74% entre 6 e 11) | pronto |
| Boakpe/historinhas | **1.000,0 MB** (de 1.316,5 MB) | 953.715 (de 1.255.240) | ~5 a 10 anos (estimada) | extraído |
| DominuZ/TinyStories-pt-BR | **995,7 MB** (de 2.038,3 MB) | 1.038.387 (de 2.119.489 do `train`) | 3 a 4 anos (vocabulário) | extraído |
| **Total** | **3.001,3 MB** | **2.500.876** | | |

Números depois da remoção de quase-duplicatas, em 23/11/2026. O corpus final, pronto para o treino, está em `dataset_lab/data/corpus_3gb/`.

### Remoção de quase-duplicatas

[datagen/dedup.py](datagen/dedup.py), com MinHash + LSH sobre 5-gramas de palavras. Remove um texto quando a semelhança de Jaccard com um texto já mantido é de 0,8 ou mais. O dedup rodou em três grupos, porque um índice único com 2,5 milhões de textos não cabe na memória: (1) os dados gerados (`tiny_runpod_sls` + `tiny` juntos), (2) Historinhas, (3) TinyStories-pt-BR. Não houve comparação entre grupos diferentes. Os logs ficam em `corpus_3gb/dedup_*.log`.

| Grupo | Antes | Quase-duplicatas removidas | Depois |
|---|---|---|---|
| Gerados | 508.774 / 1.005,6 MB | 0 (0%) | 508.774 / 1.005,6 MB |
| Historinhas | 953.715 / 1.000,0 MB | 0 (0%) | 953.715 / 1.000,0 MB |
| TinyStories-pt-BR | 1.078.900 / 1.040,0 MB | 40.513 (3,8%) | 1.038.387 / 995,7 MB |

O TinyStories perdeu 40 MB no dedup. Para repor, extraímos uma etapa a mais (`stage_04_995MB-1.04GB`, `--stages 250,500,995,1040`), e o dedup rodou de novo sobre a fonte inteira. Por isso, em `corpus_3gb/`, os nomes das etapas indicam o tamanho **antes** do dedup: a `stage_03_500MB-995MB` do TinyStories tem 464,5 MB.

### 1. Dados gerados neste laboratório

Histórias e textos de fatos históricos gerados por um modelo maior, seguindo a receita do TinyStories: palavras obrigatórias sorteadas de um vocabulário básico, além de personagens, cenário, tom, conflito, final, estilo e público. Scripts em [datagen/](datagen/).

- **Pastas:**
  - `dataset_lab/data/tiny_runpod_sls/`: 979,7 MB, 493.620 registros, gerados com `RedHatAI/gemma-3-12b-it-quantized.w4a16` (vLLM no RunPod Serverless). Etapas `stage_01_0MB-250MB`, `stage_02_250MB-500MB` e `stage_03_500MB-1GB`.
  - `dataset_lab/data/tiny/`: 25,9 MB, 15.154 registros, gerados com `gemma3:27b-it-q8_0` (Ollama) e `gemini-3.5-flash-lite` (Batch API).
  - `dataset_lab/data/tiny_backup_runpod/`: cópia de uma parte de `tiny/`. Todos os 7.433 registros já estão em `tiny/`, então **não deve entrar na contagem nem no treino**.
- **Formato:** JSONL com `id`, `type` (`historia` ou `fato_historico`), `text`, `meta` (público, palavras, tom...), `prompt`, `model`. Nos arquivos, os metadados e o prompt ocupam espaço: os 1,6 GB em disco de `tiny_runpod_sls` têm 980 MB de texto.
- **Duplicatas:** nenhuma cópia exata nem quase-duplicata entre `tiny_runpod_sls` e `tiny`.
- **Mistura por tipo:** 50% histórias (503 MB) e 50% fatos históricos narrados de forma simples (503 MB).

**Faixa etária.** Cada registro foi gerado para um público definido no prompt (`meta.publico`). Distribuição por volume de texto:

| Público | MB | % |
|---|---|---|
| crianças de 3 a 5 anos (só histórias) | 111,3 | 11,1% |
| crianças de 6 a 8 anos | 394,1 | 39,2% |
| crianças de 9 a 11 anos | 350,4 | 34,8% |
| adolescentes de 12 a 14 anos | 149,7 | 14,9% |

Medidas de uma amostra de `stage_03`:

| Tipo / público | Palavras por texto (mediana) | Palavras por frase | Letras por palavra |
|---|---|---|---|
| história, 3–5 anos | 216 | 4,7 | 4,69 |
| história, 6–8 anos | 240 | 5,6 | 4,74 |
| história, 9–11 anos | 276 | 7,4 | 4,80 |
| história, 12–14 anos | 268 | 7,2 | 4,78 |
| fato histórico, 6–8 anos | 300 | 8,5 | 4,81 |
| fato histórico, 9–11 anos | 334 | 9,8 | 4,87 |
| fato histórico, 12–14 anos | 333 | 9,7 | 4,86 |

**Classificação:** de **3 a 14 anos**, com o centro entre **6 e 11 anos**. As histórias têm frases bem curtas, mais simples que as das duas fontes externas. Os fatos históricos têm vocabulário mais rico (nomes de épocas, lugares e conceitos) e ficam na faixa de 8 a 12 anos. As faixas de 9 a 11 e de 12 a 14 anos se parecem muito nas medidas: na prática, o modelo gerador quase não diferencia as duas.

### 2. Boakpe/historinhas

- **Link:** <https://huggingface.co/datasets/Boakpe/historinhas>
- **Descrição:** dataset em português inspirado no TinyStories, com histórias curtas e simples para treinar modelos pequenos.
- **Tamanho:** 1.255.240 exemplos, um único split `train`, arquivo `historinhas_train.json` com 1,63 GB (1,45 GB de dados, contando todas as colunas).
- **Colunas:** `titulo`, `tema`, `personagem`, `moral`, `cenario`, `tonalidade`, `texto`. O treino usa só `texto`.
- **Licença:** Apache-2.0.
- **Uso neste estudo:** 1.000 MB do campo `texto` (953.715 histórias sorteadas; 94 rejeitadas pelos filtros, quase todas por caracteres de outro alfabeto), salvo em `dataset_lab/data/ext_historinhas/` (revisão `5c9e42e`).

**Faixa etária (estimada, o dataset não informa).** Numa amostra de 100 textos: cerca de 260 palavras por texto, 10,4 palavras por frase e 4,77 letras por palavra. São fábulas com moral explícita (empatia, perdão, resiliência), protagonistas animais ou profissionais e diálogos entre aspas. O vocabulário é um pouco mais rico que o do TinyStories ("cabisbaixos", "nutritivas", "hieróglifos"). Classificação: **~5 a 10 anos**, nível de livro ilustrado e primeiros leitores. Não é material para pré-adolescentes.

### 3. DominuZ/TinyStories-pt-BR ("Pequenas Estórias")

- **Link:** <https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR>
- **Descrição:** tradução completa do `roneneldan/TinyStories` para PT-BR, feita com TranslateGemma 4B (Q8_0, llama.cpp). Os nomes de pessoas foram trocados por nomes brasileiros (Lily → Lívia, Tim → Tiago).
- **Tamanho:** 2.141.479 contos (`train`: 2.119.489; `validation`: 21.990), ~1,3 GB em Parquet. Contando as duas colunas são ~4 GB; só a coluna em português tem ~2 GB.
- **Colunas:** `text` (PT-BR) e `text_en` (original em inglês). O treino usa só `text`.
- **Licença:** CDLA-Sharing-1.0, a mesma do TinyStories. Dados derivados precisam manter essa licença.
- **Atribuição:** o autor pede que quem usar o dataset cite o trabalho original do TinyStories (Eldan e Li, 2023) e a tradução para o português (Schneider, 2026). Os dois estão nas [Referências](#referências).
- **Limitações (do próprio cartão):** é tradução automática, conferida por amostragem. Há erros raros de gênero e de palavra. Os textos originais foram gerados por GPT-3.5/GPT-4 e herdam os vieses desses modelos.
- **Uso neste estudo:** 995,7 MB do campo `text`, com 1.038.387 contos sorteados do `train`. Foram extraídos 1.040 MB e descartados: 27.443 cópias exatas (o TinyStories original tem histórias repetidas), 40.513 quase-duplicatas e 46 textos rejeitados pelos filtros, salvo em `dataset_lab/data/ext_tinystories_ptbr/` (revisão `355be24`). O split `validation` inteiro (21.990 contos) fica em `ext_tinystories_ptbr/validation/`, fora das etapas: serve de avaliação externa e não entra no treino.

**Faixa etária:** **3 a 4 anos**. O TinyStories original foi gerado só com palavras que uma criança de 3 a 4 anos entende. Numa amostra de 100 contos: ~137 palavras por texto, 9,4 palavras por frase e 4,49 letras por palavra (o vocabulário mais simples das três fontes).

### Panorama de faixa etária do corpus final

| Faixa | Fonte principal |
|---|---|
| 3–5 anos | TinyStories-pt-BR (todo) + 11% dos gerados |
| 5–10 anos | Historinhas (todo) + histórias geradas de 6–11 anos |
| 8–14 anos | fatos históricos gerados + histórias geradas de 12–14 anos |

Isso dá uma progressão de complexidade que o TinyStories original não tinha: ele cobre só a faixa de 3 a 4 anos. Nos resultados, vale medir a perda de cada modelo **separadamente por fonte e por faixa etária**. A hipótese é que os modelos menores aprendam primeiro os textos mais simples.

### Como extrair as fontes externas

O script [datagen/extract_ext.py](datagen/extract_ext.py) baixa cada dataset, fixado numa revisão do Hugging Face, para `dataset_lab/data/_raw/`. Depois ele sorteia os textos de forma determinística (`--seed 1234`), aplica os mesmos filtros leves dos geradores e grava no mesmo formato dos dados gerados: etapas `stage_01_0MB-250MB`, `stage_02_250MB-500MB` e `stage_03_500MB-1GB`, cada uma com uma amostra aleatória do dataset inteiro.

```bash
uv run --no-project --with pyarrow --with httpx python datagen/extract_ext.py --source historinhas   # ~1.000 MB
uv run --no-project --with pyarrow --with httpx python datagen/extract_ext.py --source tinystories --stages 250,500,995,1040
```

Cada pasta recebe um `stats.json` com a fonte, a revisão, a seed, os rejeitados e o volume final. Os registros têm `type: "historia"`, `source`, `revision`, `license` e `meta.indice_original`, que aponta para a linha no dataset de origem.

## Treino

Scripts em [treino/](treino/), numerados na ordem de execução. Rodam no ambiente virtual do projeto (`.venv`, Python 3.12). O Python do sistema não tem as bibliotecas e não aceita `pip install` global.

```bash
# uma vez só: criar o ambiente
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r treino/requirements.txt

# a cada terminal novo
source .venv/bin/activate
alias py=python
```

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 1 | [01_split_sft.py](treino/01_split_sft.py) | Separa 30.000 exemplos de SFT para treino + 2.000 para avaliação, tirados dos dados gerados, e os exclui do pré-treino | `dataset_lab/data/treino/sft/` |
| 2 | [02_train_tokenizer.py](treino/02_train_tokenizer.py) | Treina BPE em nível de byte numa amostra de 300 MB, equilibrada entre os grupos | `dataset_lab/data/treino/tokenizers/bpe_8k/` |
| 3 | [03_create_models.py](treino/03_create_models.py) | Gera um JSON por arquitetura e conta os parâmetros reais | `treino/configs/<familia>/` |
| 4 | [04_encode.py](treino/04_encode.py) | Codifica o corpus em `uint16`, com ordem aleatória de documentos e validação separada por grupo | `dataset_lab/data/treino/tokens/bpe_8k/` |
| 5 | [05_pretrain.py](treino/05_pretrain.py) | Pré-treino (LR cosseno, bf16, avaliação por grupo, amostras, retomada) | `runs/<familia>_<modelo>/` |
| 6 | [06_sft.py](treino/06_sft.py) | SFT pedido → texto, com perda só na resposta | `runs/sft_<modelo>_<N>k/` |
| 7 | [07_limpar_sft.py](treino/07_limpar_sft.py) | Remove o artefato de travessão duplo ("— —") dos textos do SFT | `dataset_lab/data/treino/sft_limpo/` |
| 8 | [08_testes.py](treino/08_testes.py) | Bateria de pedidos fixos com métricas automáticas (palavras, personagens, repetição) | `testes/<nome>/` |
| 9 | [09_avaliar_llm.py](treino/09_avaliar_llm.py) | Avaliador LLM (`notas`, `resumo`), amostra cega para pessoas (`humano`) e comparação humano × LLM (`comparar`) | `testes/<nome>/notas_llm.*`, `avaliacao_humana/` |
| 10 | [10_perda_faixa.py](treino/10_perda_faixa.py) | Perda de validação por faixa etária e por fonte | `testes/perda_faixa_<nome>/` |
| 11 | [11_relatorio.py](treino/11_relatorio.py) | Relatório HTML com gráficos e exemplos | `relatorio/` |
| 12 | [12_memorizacao.py](treino/12_memorizacao.py) | Sobreposição dos textos gerados com o treino (os modelos decoram?) | `testes/memorizacao_<nome>/` |
| — | [generate.py](treino/generate.py) | Gera texto a partir de qualquer checkpoint | — |
| — | [model.py](treino/model.py), [common.py](treino/common.py) | Arquitetura; caminhos, divisões e formato do SFT | — |

```bash
py treino/01_split_sft.py --train 30000
py treino/02_train_tokenizer.py                 # --vocab-sizes 4096,8192,16384 para comparar
py treino/03_create_models.py                   # --familia largura
py treino/04_encode.py
py treino/05_pretrain.py --config treino/configs/estudo/1M.json --compile --epochs 3 --out runs/estudo3ep_1M
py treino/05_pretrain.py --config treino/configs/estudo/33M.json --compile --micro-batch 8 --epochs 3 --out runs/estudo3ep_33M
py treino/07_limpar_sft.py
py treino/06_sft.py --init runs/estudo3ep_33M/final.pt --sft-dir dataset_lab/data/treino/sft_limpo \
    --out runs/sft_limpo_estudo3ep_33M_30k
py treino/generate.py runs/sft_limpo_estudo3ep_33M_30k/final.pt "Era uma vez"
```

### Números do corpus codificado (`bpe_8k`)

| Grupo | Treino (docs) | Treino (tokens) | Validação (tokens) |
|---|---|---|---|
| Gerados (sem os 32 mil do SFT) | 474.280 | 218,4M | 1,13M |
| Historinhas | 948.908 | 228,1M | 1,15M |
| TinyStories-pt-BR | 1.033.261 | 229,2M | 1,13M |
| **Total** | **2.456.449** | **675,7M** | 3,4M + 4,7M da validação oficial do TinyStories |

- **Tokenizador:** ~1,4 tokens por palavra e ~4,3 bytes por token. Nos textos gerados, a mediana é de 412 tokens por texto e 32% passam de 512 tokens, mas só 0,1% passam de 1.024. Por isso o contexto é de 1.024.
- **Pré-treino:** lote de 65.536 tokens por passo, ou seja, ~10.310 passos por época. Todos os modelos veem os mesmos blocos na mesma ordem (`--seed`). O `--micro-batch` precisa dividir as 64 sequências por passo.
- **Desempenho medido na RTX 4050 Laptop (6 GB):**
  - **1M:** ~270 mil tokens/s, cerca de 45 minutos por época.
  - **33M:** ~72 mil tokens/s com `--compile` e `--micro-batch 8`, cerca de 2,7 horas por época. Com micro-lote 16, falta memória.
- **Quantidade de dados:** como o `train.bin` está embaralhado, `--max-tokens 169e6` (por exemplo) treina com um quarto do corpus, numa amostra representativa dele.

### SFT

- **Dados:** 30.000 exemplos de treino e 2.000 de avaliação, sorteados dos dados gerados, que já têm prompt e `meta`. Isso é 6,3% dos dados gerados e ~2,1% do corpus, ou ~63 MB de texto. Estes exemplos **não entram no pré-treino**, para que o SFT meça o aprendizado do formato, e não a memória de textos já vistos.
- **Formato:** `<|pedido|>` + um pedido compacto montado do `meta` (tipo, público, palavras, personagens, cenário, tom, problema, final...) + `<|resposta|>` + o texto + `<|endoftext|>`.
  - O prompt original, com ~115 palavras de instruções para o modelo grande, fica como opção (`--prompt-style original`). Ele descarta ~5% dos exemplos por passarem de 1.024 tokens; o compacto descarta ~1%.
- **Limpeza:** cerca de 9% dos textos tinham um artefato da geração, um travessão duplicado ("— —" ou "——") no início das falas, e os modelos aprendiam a copiá-lo. O [07_limpar_sft.py](treino/07_limpar_sft.py) corrige isso (2.831 de 30.000 textos de treino e 177 de 2.000 de avaliação alterados) e grava em `sft_limpo/`. Os modelos do estudo (`runs/sft_limpo_estudo3ep_*_30k`) usam a versão limpa. Os SFT anteriores, com o artefato (`runs/sft_estudo3ep_{1M,3M,7M,9M}_30k`), ficaram guardados para comparação.
- **Experimento de quantidade:** o `train.jsonl` já está em ordem aleatória, então `--max-examples 5000`, `10000`, `20000` e `30000` formam subconjuntos aninhados. Dá para medir onde cada tamanho de modelo para de melhorar.

## Estrutura do projeto

```
lab_tiny/
├── readme.md             # este arquivo
├── analise.md            # análise dos resultados
├── instrucao-teste.md    # guia para rodar os testes e as avaliações
├── generate-data.md      # planejamento da geração e do estudo
├── commands.md           # comandos de geração (RunPod, Ollama, vLLM, Gemini)
├── datagen/              # geradores, vocabulário, dedup, avaliação
├── treino/               # tokenizador, arquiteturas, codificação, pré-treino, SFT
├── runs/                 # checkpoints e logs dos treinos
├── testes/               # baterias, notas do avaliador LLM, avaliação humana, perda por faixa, memorização
├── relatorio/            # relatório HTML com gráficos (relatorio.html) e exemplos (exemplos.md)
└── dataset_lab/data/
    ├── tiny_runpod_sls/  # gerados (Gemma 3 12B, vLLM)
    ├── tiny/             # gerados (Gemma 3 27B / Gemini)
    ├── tiny_backup_runpod/  # cópia de parte de tiny/ (ignorar)
    ├── ext_historinhas/     # ~1 GB do Boakpe/historinhas
    ├── ext_tinystories_ptbr/  # 1.040 MB extraídos do TinyStories-pt-BR (+ validation/)
    ├── corpus_3gb/          # corpus final de treino, após o dedup (3.001,3 MB)
    ├── _raw/                # arquivos baixados do Hugging Face
    └── treino/              # sft/, tokenizers/, tokens/
```

## Referências

- Eldan, R.; Li, Y. **TinyStories: How Small Can Language Models Be and Still Speak Coherent English?** arXiv:2305.07759, 2023. <https://arxiv.org/abs/2305.07759>
- Dataset original: `roneneldan/TinyStories`. <https://huggingface.co/datasets/roneneldan/TinyStories>
- Boakpe. **historinhas**. Hugging Face, Apache-2.0. <https://huggingface.co/datasets/Boakpe/historinhas>
- Schneider, E. **Pequenas Estórias: TinyStories em português do Brasil** (`DominuZ/TinyStories-pt-BR`). Hugging Face, CDLA-Sharing-1.0, 2026. <https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR>
- Modelo de referência treinado com o TinyStories-pt-BR: `DominuZ/PequenasEstorias-88M`. <https://huggingface.co/DominuZ/PequenasEstorias-88M>
- Modelos geradores: Google Gemma 3 (12B e 27B) e Gemini Flash-Lite.
- Avaliador LLM: DeepSeek V4 Pro (`deepseek-v4-pro-0813`, via DigitalOcean, sem raciocínio), notas de 1 a 5 com a rubrica de [treino/09_avaliar_llm.py](treino/09_avaliar_llm.py).

## Licença

- **Código:** MIT (arquivo [LICENSE](LICENSE)).
- **Modelos e dataset publicados no [Hugging Face](https://huggingface.co/collections/edsongr/lab-tiny-ptbr-6b0ab914f9d501e3a82a641b):** Apache-2.0. Os dados de treino gerados neste estudo vieram do Gemma 3, cujos termos de uso não reivindicam direitos sobre as saídas.
- **Fontes externas:** o Boakpe/historinhas (Apache-2.0) e o DominuZ/TinyStories-pt-BR (CDLA-Sharing-1.0) continuam com as licenças originais. Este repositório não redistribui os textos deles.
