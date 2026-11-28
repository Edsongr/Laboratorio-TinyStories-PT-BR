# Instruções de teste dos modelos

Como gerar e comparar os testes dos 7 modelos (1M a 33M), depois do pré-treino de 3 épocas e do SFT com os dados limpos.

## 1. O que é testado

| Teste | O que mede | De onde vem |
|---|---|---|
| Perda de validação do pré-treino | quanto o modelo prevê bem cada fonte (gerados, historinhas, tinystories) | `runs/estudo3ep_<m>/log.jsonl` (já calculada no treino) |
| Perda de avaliação do SFT | quanto o modelo prevê bem a resposta a um pedido | `runs/sft_limpo_estudo3ep_<m>_30k/log.jsonl` (já calculada no treino) |
| Bateria de pedidos (`08_testes.py --modo pedido`) | se o modelo segue o pedido: palavras, personagens, tamanho, fim do texto | gerada pelo script |
| Continuação livre (`08_testes.py --modo livre`) | qualidade do texto do modelo só pré-treinado | gerada pelo script |
| Avaliador LLM + notas humanas (`09_avaliar_llm.py`) | gramática, coerência, criatividade, pedido, final, público e fatos, de 1 a 5 | seção 6 |

## 2. A bateria de pedidos

O script [treino/08_testes.py](treino/08_testes.py) faz a mesma bateria em todos os modelos:

- **Pedidos:** 70 na bateria final do estudo (`--por-grupo 10`), ou 35 no padrão (`--por-grupo 5`), tirados do `sft_limpo/eval.jsonl`. O modelo nunca viu esses pedidos no treino. São 10 (ou 5) para cada combinação de tipo (história, texto sobre história) e público (3–5, 6–8, 9–11, 12–14 anos), exceto texto sobre história para 3–5 anos, que não existe nos dados.
- **Amostras:** 3 textos por pedido, com temperatura 0,7 e top-k 50.
- **Reprodutível:** a semente é fixa, então os modelos recebem exatamente os mesmos pedidos e sorteios.
- **Tamanho máximo:** 700 tokens gerados por texto.

### Métricas automáticas

| Coluna | Significado | Quanto maior... |
|---|---|---|
| `palavras` | % das palavras pedidas que aparecem no texto. Aceita flexões: "sair" conta "saiu", "sujo" conta "suja" | melhor |
| `personagens` | % dos nomes próprios pedidos que aparecem | melhor |
| `terminou` | % dos textos que terminaram sozinhos, com `<\|endoftext\|>`, sem ser cortados no limite | melhor |
| `traço duplo` | textos com "— —" ou "——" (o defeito dos dados antigos) | pior (o ideal é 0) |
| `rep3` | % de trigramas de palavras repetidos. Mede se o modelo entra em repetição | pior |
| `palavras/texto` | tamanho médio do texto | compare com o pedido ("curta" ≈ 180–300 palavras) |

O script **não** mede automaticamente o tom, o final pedido (triste, agridoce, tranquilo), a moral, a coerência nem os erros de fato histórico. Isso fica para o avaliador LLM e as notas humanas (seção 6).

## 3. Arquivos necessários

Os testes rodam na máquina local (RTX 4050, 6 GB). Os modelos baixados do RunPod ficaram em três pastas, e `runs/` reúne todos por meio de links simbólicos, com os mesmos nomes do pod:

| Em `runs/` | Aponta para |
|---|---|
| `estudo3ep_{1M,3M,7M,9M}` | `pretreino_3ep_pequenos/runs/` |
| `estudo3ep_{13M,22M,33M}` | `grandes_e_9M/runs/` |
| `sft_limpo_estudo3ep_{1M,3M,7M}_30k` | `sft_limpo_pequenos/runs/` |
| `sft_limpo_estudo3ep_{9M,13M,22M,33M}_30k` | `grandes_e_9M/runs/` (o 9M de `sft_limpo_pequenos` está incompleto) |
| `sft_estudo3ep_{1M,3M,7M,9M}_30k` (SFT com dados sujos) | pastas reais, extraídas de `sft_3ep_pequenos_modelo_sujo.tar.gz` |

Não apague nem renomeie as três pastas de origem: os links deixam de funcionar.

Os pedidos vêm de `dataset_lab/data/treino/sft_limpo/eval.jsonl`, gerado pelo `07_limpar_sft.py`.

## 4. Rodar os testes

Rode a partir da pasta `lab_tiny`, com o ambiente virtual ativado. Na 4050, a bateria leva cerca de 1,5 min no 1M e 2 min no 7M (35 pedidos); os modelos maiores demoram mais.

### 4.1 SFT com dados limpos: os 7 modelos, a bateria principal

A bateria usada no estudo é a `sft_limpo_final` (70 pedidos × 3 amostras = 210 textos por modelo, semente 2026):

```bash
cd lab_tiny && source .venv/bin/activate
python treino/08_testes.py runs/sft_limpo_estudo3ep_{1M,3M,7M,9M,13M,22M,33M}_30k/final.pt \
    --nome sft_limpo_final --por-grupo 10 -n 3 --seed 2026 2>&1 | tee testes_sft_limpo.log
```

A bateria piloto `sft_limpo_todos` (35 pedidos, semente 1234) também ficou em `testes/`, mas não entra nos resultados.

### 4.2 Pré-treino: continuação livre dos 7 modelos

São 8 inícios fixos ("Era uma vez", "Num dia de chuva, a gatinha", ...), com 3 amostras cada:

```bash
python treino/08_testes.py runs/estudo3ep_{1M,3M,7M,9M,13M,22M,33M}/final.pt \
    --modo livre --nome pretreino_livre 2>&1 | tee testes_pretreino.log
```

### 4.3 Opcional: antes e depois da limpeza (só os modelos pequenos)

Compara o SFT com os dados sujos e com os limpos, usando os mesmos pedidos:

```bash
python treino/08_testes.py runs/sft_estudo3ep_{1M,3M,7M,9M}_30k/final.pt \
    runs/sft_limpo_estudo3ep_{1M,3M,7M,9M}_30k/final.pt --nome sujo_vs_limpo
```

### 4.4 Testar um pedido seu

```bash
python treino/generate.py runs/sft_limpo_estudo3ep_33M_30k/final.pt --pedido -n 3 "Tipo: história
Público: crianças de 3 a 5 anos
Palavras: bola, pular, azul
Personagens: Tiago, um gato chamado Pipoca
Cenário: o quintal
Tom: alegre
Final: feliz
Tamanho: curta"
```

### 4.5 Perda por faixa etária (pré-treino)

Calcula a perda de validação de cada modelo pré-treinado para cada faixa etária: 3–5, 6–8, 9–11 e 12–14 anos nos textos gerados, além do Historinhas (~5–10) e do TinyStories (3–4). Usa os textos de validação, que ficaram fora do treino. Só faz contas sobre textos prontos, sem gerar nada, então é rápido mesmo na 4050.

```bash
python treino/10_perda_faixa.py runs/estudo3ep_{1M,3M,7M,9M,13M,22M,33M}/final.pt --sem-oficial --nome pretreino
```

Gera o `testes/perda_faixa_pretreino/perda_faixa.md`, com:

- a perda por faixa e por tipo de texto;
- o ganho de cada modelo em relação ao 1M, por faixa. Mostra se as faixas mais velhas só melhoram nos modelos maiores.

### Opções úteis do `08_testes.py`

| Opção | Padrão | Uso |
|---|---|---|
| `--por-grupo` | 5 | pedidos por tipo × público. 10 dá 70 pedidos e mais precisão |
| `-n` | 3 | amostras por pedido |
| `--temperature` | 0,7 | 0 = sempre o token mais provável (determinístico) |
| `--max-new` | 700 | limite de tokens gerados |
| `--exemplos` | 2 | quantos pedidos aparecem com texto no `resumo.md` |

## 5. Resultados

Cada bateria gera:

- `testes/<nome>/resumo.md`: a tabela das métricas, a aderência às palavras por faixa etária e os textos de cada modelo lado a lado.
- `testes/<nome>/<execução>.jsonl`: todas as gerações, com o pedido e as métricas de cada texto.

## 6. Avaliação de qualidade: avaliador LLM e notas humanas

O script [treino/09_avaliar_llm.py](treino/09_avaliar_llm.py) segue o método do TinyStories (GPT-Eval). Ele trabalha com as gerações da bateria (`testes/<nome>/*.jsonl`) e usa a mesma rubrica para o LLM e para as pessoas. São 7 notas de 1 a 5:

| Critério | O que avalia |
|---|---|
| `gramatica` | português correto e natural |
| `coerencia` | faz sentido do começo ao fim, sem contradições |
| `criatividade` | ideias e acontecimentos interessantes, não só clichês |
| `segue_pedido` | usa as palavras, os personagens, o cenário, o problema e o formato pedidos |
| `final_pedido` | o final segue o que foi pedido |
| `adequacao_publico` | vocabulário, tema e tamanho adequados à faixa etária |
| `fatos` | só em texto sobre história: correção histórica |

Além das notas, o LLM e as pessoas estimam a faixa etária do autor (`idade_estimada`), como no estudo original.

Para cada pedido, o texto de referência (o que o modelo gerador escreveu) também é avaliado, sob o nome `referencia`. Ele serve de teto: mostra a nota de um texto "bom" com essa rubrica.

### 6.1 Notas do avaliador LLM

O avaliador deve ser um modelo grande e, de preferência, de outra família que não a do gerador dos dados (Gemma 3), para não favorecer textos no próprio estilo. A bateria `sft_limpo_final` tem 1.540 textos (1.470 dos modelos e 70 de referência).

**Avaliador usado no estudo:** DeepSeek V4 Pro na DigitalOcean (API compatível com OpenAI), com o raciocínio desligado. A chave fica no `.env` (`OPENAI_API_KEY`). Leva cerca de 1 s por texto e custou ~US$ 4 para os 1.540.

```bash
set -a && source .env && set +a
python treino/09_avaliar_llm.py notas testes/sft_limpo_final --backend openai \
    --base-url https://inference.do-ai.run --model deepseek-v4-pro-0813 --extra '{"reasoning_effort": "none"}'
python treino/09_avaliar_llm.py resumo testes/sft_limpo_final
```

- **`--base-url`:** só o endereço do servidor. O script acrescenta `/v1/chat/completions` sozinho, então o `OPENAI_BASE_URL` do `.env`, que já tem o caminho completo, não serve aqui.
- **`--extra`:** campos extras enviados à API. Sem `reasoning_effort: none`, os DeepSeek V4 gastam milhares de tokens raciocinando e não chegam ao JSON com `--max-tokens 600`.
- **Outros backends:** `--backend gemini` (variável `GEMINI_API_KEY`) ou Ollama (`--model qwen3.5:27b --think off --base-url http://<ip>:11434`).

- **Teste rápido:** use `--limite 10` para conferir o avaliador antes de rodar tudo.
- **Pode parar e retomar:** as notas ficam em `testes/sft_limpo_final/notas_llm.jsonl`. Rodar o mesmo comando de novo pula o que já foi avaliado e tenta de novo as falhas.
- **Resumo:** o comando `resumo` gera o `notas_llm.md`, com:
  - as médias por modelo e critério;
  - a faixa etária estimada do autor;
  - a tabela **faixa pedida × faixa estimada**: em quantos textos a escrita parece da idade pedida, e quantos parecem de uma criança mais nova ou mais velha;
  - as médias por público.
- **Rubrica:** tem âncoras para cada nota e pede escala absoluta, sem desconto por ser um modelo pequeno. A folha de leitura humana mostra exatamente a mesma rubrica.
- **Trocar de avaliador:** apague ou renomeie o `notas_llm.jsonl` antes, senão as notas dos dois se misturam.
- **Tempo:** o `qwen3:8b` na 4050 levou cerca de 8 s por texto. Ele é pequeno demais para ser o avaliador final, então foi usado só para testar o script.
- **Idade estimada:** como no TinyStories, a pergunta é a idade de quem *escreveu* o texto. Ela mede a maturidade da escrita, não se o texto serve para o público pedido. Para a faixa etária, use `adequacao_publico` (ver [analise.md](analise.md), seção 4).

### 6.2 Avaliação humana

As pessoas **não** conferem as notas do LLM. Elas avaliam sozinhas, sem saber qual modelo escreveu cada texto e sem ver as notas do LLM. Só no fim as duas notas são comparadas. Se a pessoa visse a nota do LLM antes, tenderia a concordar com ela, e a comparação perderia o valor.

1. **Sortear a amostra:**
   ```bash
   python treino/09_avaliar_llm.py humano testes/sft_limpo_final --por-modelo 10
   ```
   São 10 textos por modelo e 10 de referência, ou seja, 80 textos. O sorteio é estratificado por tipo e faixa etária, e os textos ficam embaralhados.
2. **Ler e dar notas:** leia `testes/sft_limpo_final/avaliacao_humana/folha_leitura.md`, que traz o pedido e o texto de cada código, e preencha `notas_humanas.csv` pelo código (H001, H002...). Ele abre no LibreOffice ou no Google Planilhas. Na coluna `fatos`, os textos que não são sobre história já vêm com `-`.
   - **Não abra o `chave.json`:** é ele que diz qual modelo escreveu cada código.
   - **Tempo estimado:** cerca de 2 minutos por texto, ou 2h30 para os 80. Dá para dividir em vários dias.
3. **Uma segunda pessoa (recomendado):** copie o CSV vazio para `notas_humanas_<nome>.csv` e peça que ela avalie os mesmos 80 textos. Com duas pessoas, dá para medir quanto os humanos concordam entre si. Esse é o teto realista para o LLM.
4. **Comparar:**
   ```bash
   python treino/09_avaliar_llm.py comparar testes/sft_limpo_final
   ```
   Gera o `avaliacao_humana/comparacao.md`, com:
   - a correlação de Spearman por critério (acima de ~0,5 já é boa concordância);
   - a diferença média entre humano e LLM, que mostra se o LLM é mais rígido ou mais generoso;
   - se a ordem dos modelos coincide entre humano e LLM;
   - a concordância entre as pessoas, se houver duas.

Como usar no estudo:

- **Se o LLM concorda com as pessoas,** as notas dele nos 1.540 textos valem como medida de qualidade do estudo inteiro.
- **Se não concorda em algum critério,** relate isso e use para esse critério só as notas humanas, ou só as métricas automáticas.

**No estudo:** 80 textos avaliados por uma pessoa. A ordem dos modelos coincide com a do LLM (Spearman 0,86), e a concordância texto a texto é moderada (0,61).

### 6.3 Memorização e relatório

```bash
python treino/12_memorizacao.py --bateria testes/sft_limpo_final   # ~4 min: busca os textos no train.bin e no SFT
python treino/11_relatorio.py                                        # relatorio/relatorio.html e exemplos.md
```

- **`12_memorizacao.py`:** mede quanto de cada texto gerado aparece igual no treino, comparado com os textos de referência, que nunca foram treinados.
- **`11_relatorio.py`:** junta perdas, métricas, notas, concordância, memorização e exemplos num HTML. Os exemplos pulam os textos da amostra humana, para não revelar o modelo de um texto que ainda será avaliado. Ctrl+P no navegador exporta o PDF.

## 7. O que observar

- **Curva de escala:** coloque `perda final`, `palavras` e `personagens` em gráfico contra o número de parâmetros. O estudo TinyStories mostra a coerência e a aderência ao pedido surgindo com o tamanho do modelo. Veja em qual tamanho isso acontece aqui.
- **Faixa etária:** a tabela "Aderência às palavras por público" mostra se os modelos pequenos só funcionam para textos infantis mais simples.
- **Traço duplo:** deve dar 0 em todos os modelos `sft_limpo_*`.
- **Final triste:** os modelos pequenos tendem a fazer todos os finais felizes. Veja se os grandes seguem o "Final: triste ou agridoce".

## 8. Resultados

Os resultados finais estão em [analise.md](analise.md) e em [relatorio/relatorio.html](relatorio/relatorio.html). Resumo da bateria `sft_limpo_final` (210 textos por modelo):

| Modelo | Perda (SFT) | Palavras | Personagens | Terminou | rep3 | Nota média LLM (1 a 5) |
|---|---|---|---|---|---|---|
| 1M | 2,732 | 23% | 80% | 89% | 2,6% | 1,77 |
| 3M | 2,251 | 28% | 85% | 95% | 1,9% | 2,25 |
| 7M | 1,917 | 40% | 87% | 93% | 1,7% | 2,58 |
| 9M | 1,873 | 40% | 87% | 94% | 1,8% | 2,61 |
| 13M | 1,767 | 39% | 85% | 93% | 1,8% | 2,74 |
| 22M | 1,631 | 42% | 85% | 93% | 1,3% | 2,97 |
| 33M | 1,579 | 43% | 89% | 94% | 1,3% | 3,03 |
| referência | | 96% | 96% | | 0,7% | 4,51 |

O traço duplo apareceu em 1 dos 1.470 textos (13M).
