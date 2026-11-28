# Comandos: geração de dados no RunPod (RTX A6000 48GB + Gemma 3 27B Q8)

Arquitetura: **1 servidor Ollama** com **1 modelo** carregado na GPU, atendendo **2 geradores** ao mesmo tempo:

| Gerador | Script | Saída | Alvo |
|---|---|---|---|
| TinyStories PT-BR (50% histórias + 50% fatos históricos) | `gen_tiny.py` | `/workspace/data/tiny` | 3 GB de texto, em etapas 250MB → 500MB → 1GB → 2GB → 2,5GB → 3GB |
| Letras (65%), poemas (20%), poesias (15%) | `gen_music.py` | `/workspace/data/music` | até 30 GB **ou** 24h, o que vier primeiro |

Usar um modelo só é proposital: 2 modelos dividiriam a VRAM e cada um teria menos espaço de KV cache.
Com um modelo e `OLLAMA_NUM_PARALLEL=12`, a GPU atende as requisições dos dois scripts em lote.

---

## 0. Criar o Pod

- GPU (prioridade é **qualidade**, então 48GB para rodar o 27B em Q8), template **RunPod PyTorch**:
  1. **RTX A6000 48GB ($0.59/h)**: melhor custo-benefício.
  2. **A40 48GB ($0.59/h)**: plano B, quase idêntica.
  3. L40S 48GB ($1.09/h): ~1,5–2x mais rápida, mas quase o dobro do preço.
  - Evite as de 32GB (RTX PRO 4500, 5090): só cabe o 27B em Q4, com perda de qualidade.
- Modelo: `gemma3:27b-it-q8_0` (~29GB). Se a tag não existir no `ollama pull`, use `gemma3:27b-it-qat` (Q4 com treino ciente da quantização, a melhor opção depois do Q8) e reduza a memória por requisição na conta abaixo.
- **Volume em `/workspace` de no mínimo 80 GB.** O JSONL guarda texto + prompt + metadados (~2,5x o texto), e o modelo ocupa ~29 GB.
- Custo da parte de música: 24h ≈ $14 · 48h ≈ $28 · 72h ≈ $42 (A6000).
- Exponha a porta TCP 22 (SSH) para poder enviar os arquivos.

## 1. Enviar os scripts para o Pod

Do seu computador (o IP e a porta aparecem em *Connect → SSH over exposed TCP*):

```bash
rsync -avz -e "ssh -p PORTA" ~/LAB/datagen root@IP_DO_POD:/workspace/LAB/
```

Alternativa sem SSH: `runpodctl send ~/LAB/datagen` no seu PC e `runpodctl receive CODIGO` no Pod (dentro de `/workspace/LAB`).

## 2. Instalar tudo (no terminal do Pod)

```bash
apt-get update && apt-get install -y tmux zstd pciutils htop
curl -fsSL https://ollama.com/install.sh | sh
pip install -r /workspace/LAB/datagen/requirements.txt
mkdir -p /workspace/logs /workspace/data /workspace/ollama
```

> **Acentos no terminal:** o Pod vem sem `LANG`, e o tmux mostra `_` no lugar de letras acentuadas (os arquivos gerados ficam corretos, é só a exibição). Antes de abrir o tmux, rode:
> ```bash
> echo 'export LANG=C.UTF-8 LC_ALL=C.UTF-8' >> ~/.bashrc && export LANG=C.UTF-8 LC_ALL=C.UTF-8
> ```
> e use `tmux -u` (ex.: `tmux -u new -s gen`, `tmux -u attach -t gen`).
>
> **Console web do RunPod:** o navegador captura o `Ctrl+b`. Use SSH pelo seu terminal, ou rode `tmux set -g prefix C-a; tmux bind C-a send-prefix` e use `Ctrl+a` no lugar de `Ctrl+b`.
>
> O instalador avisa que não há systemd. É normal: o `ollama serve` vai ser iniciado manualmente no tmux.

---

## 3. tmux: como usar (o básico)

O tmux mantém os processos rodando mesmo se você fechar o terminal ou cair a conexão.
Todos os atalhos começam com **`Ctrl+b`** (aperte e solte) seguido de uma tecla:

| Ação | Atalho / comando |
|---|---|
| Criar sessão chamada `gen` | `tmux new -s gen` |
| Nova janela | `Ctrl+b` `c` |
| Renomear janela | `Ctrl+b` `,` |
| Ir para a janela 0, 1, 2, 3 | `Ctrl+b` `0` … `3` |
| Próxima / anterior | `Ctrl+b` `n` / `Ctrl+b` `p` |
| Lista de janelas | `Ctrl+b` `w` |
| **Sair sem parar nada (detach)** | `Ctrl+b` `d` |
| **Voltar para a sessão** | `tmux attach -t gen` |
| Rolar o log para cima | `Ctrl+b` `[` (setas/PgUp; `q` sai) |
| Parar o programa da janela | `Ctrl+c` |

Vamos usar 4 janelas: **0 ollama**, **1 tiny**, **2 music**, **3 monitor**.

### 3.1 Janela 0: servidor Ollama

```bash
tmux new -s gen
# (agora você está dentro do tmux, janela 0)
tmux rename-window ollama

export OLLAMA_MODELS=/workspace/ollama        # modelo fica salvo no volume (não baixa de novo)
export OLLAMA_NUM_PARALLEL=12                 # requisições simultâneas na GPU (soma dos 2 geradores)
export OLLAMA_MAX_QUEUE=1024
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0              # KV cache menor → cabe mais paralelismo
export OLLAMA_CONTEXT_LENGTH=2048
export OLLAMA_KEEP_ALIVE=-1                   # nunca descarrega o modelo
ollama serve 2>&1 | tee -a /workspace/logs/ollama.log
```

### 3.2 Baixar o modelo e testar (nova janela: `Ctrl+b` `c`)

```bash
export OLLAMA_MODELS=/workspace/ollama
ollama pull gemma3:27b-it-q8_0
cd /workspace/LAB/datagen

# Veja os prompts que serão enviados (não usa a GPU)
python gen_tiny.py --dry-run
python gen_music.py --dry-run

# Teste real: 20 textos de cada, numa pasta separada
python gen_tiny.py  --out /workspace/data/teste_tiny  --max-records 20
python gen_music.py --out /workspace/data/teste_music --max-records 20

# Leia o resultado
python amostra.py /workspace/data/teste_tiny -n 3
python amostra.py /workspace/data/teste_music -n 3 --tipo letra
python amostra.py /workspace/data/teste_tiny --rejeitados -n 3   # o que o filtro descartou e por quê
```

Se os textos estiverem bons, apague os testes (`rm -rf /workspace/data/teste_*`) e siga.

### 3.3 Janela 1: gerador TinyStories

Ainda nessa janela (renomeie: `Ctrl+b` `,` → `tiny`):

```bash
cd /workspace/LAB/datagen
python gen_tiny.py --model gemma3:27b-it-q8_0 --concurrency 7 2>&1 | tee -a /workspace/logs/tiny.log
```

### 3.4 Janela 2: gerador de músicas/poemas

`Ctrl+b` `c`, renomeie para `music`:

```bash
cd /workspace/LAB/datagen
python gen_music.py --model gemma3:27b-it-q8_0 --concurrency 5 --max-hours 24 2>&1 | tee -a /workspace/logs/music.log
```

> `--concurrency` do tiny + do music (7 + 5 = 12) deve ficar ≈ `OLLAMA_NUM_PARALLEL`.
> Quer priorizar um dos dois? Use 9 + 3 ou 3 + 9. Se o `nvidia-smi` mostrar a VRAM perto de 48GB ou o Ollama der erro de memória, reduza `OLLAMA_NUM_PARALLEL` para 8 (e as concorrências para 5 + 3). Os dois scripts precisam usar o mesmo `--model` e o mesmo `--num-ctx`; se forem diferentes, o Ollama fica recarregando o modelo.

### 3.5 Janela 3: monitor

`Ctrl+b` `c`, renomeie para `monitor`:

```bash
watch -n 5 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv; echo; \
  du -sh /workspace/data/*; echo; tail -n 1 /workspace/logs/tiny.log | cut -c1-250; echo; tail -n 1 /workspace/logs/music.log | cut -c1-250'
```

Agora `Ctrl+b` `d` para sair. Tudo continua rodando. Para voltar: `tmux attach -t gen`.

### 3.6 Atalho: subir tudo com um único bloco

Se não quiser fazer janela por janela (depois do modelo já baixado e testado).
**Rode FORA do tmux**: o script cria a sessão `gen` com as 4 janelas e entra nela no final.
Se já existir uma sessão `gen` (por exemplo, da configuração manual), encerre-a antes com
`tmux kill-session -t gen`. Isso para o Ollama e os geradores; o que já foi gerado continua salvo.

```bash
cat > /workspace/start_gen.sh <<'EOF'
#!/bin/bash
S=gen
export LANG=C.UTF-8 LC_ALL=C.UTF-8
mkdir -p /workspace/logs
if tmux has-session -t $S 2>/dev/null; then
  echo "A sessão '$S' já existe. Entre com: tmux -u attach -t $S"
  echo "Ou encerre com 'tmux kill-session -t $S' e rode este script de novo."
  exit 1
fi
tmux -u new-session -d -s $S -n ollama
tmux send-keys -t $S:ollama 'export OLLAMA_MODELS=/workspace/ollama OLLAMA_NUM_PARALLEL=12 OLLAMA_MAX_QUEUE=1024 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_KEEP_ALIVE=-1; ollama serve 2>&1 | tee -a /workspace/logs/ollama.log' C-m
echo -n "Esperando o Ollama subir"
until curl -s http://127.0.0.1:11434/api/version >/dev/null; do echo -n "."; sleep 2; done; echo " ok"
tmux new-window -t $S -n tiny
tmux send-keys -t $S:tiny 'cd /workspace/LAB/datagen && python gen_tiny.py --model gemma3:27b-it-q8_0 --concurrency 7 2>&1 | tee -a /workspace/logs/tiny.log' C-m
tmux new-window -t $S -n music
tmux send-keys -t $S:music 'cd /workspace/LAB/datagen && python gen_music.py --model gemma3:27b-it-q8_0 --concurrency 5 --max-hours 24 2>&1 | tee -a /workspace/logs/music.log' C-m
tmux new-window -t $S -n monitor
tmux send-keys -t $S:monitor 'watch -n 5 "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv; du -sh /workspace/data/*"' C-m
tmux -u attach -t $S
EOF
chmod +x /workspace/start_gen.sh
/workspace/start_gen.sh
```

---

## 4. Lendo o log dos geradores

A cada 30s aparece uma linha assim:

```
[14:02:31] 812.4/3,000 MB (27.08%) | 301,220 docs | 640 tok/s | 9.3 MB/h | aceitos 94% | erros 0 | ETA 9d 11:20:05 | stage_03_500MB-1GB | fato_historico=50% historia=50% | rejeitados: curto=120, sem_palavra_obrigatoria=88
```

- **tok/s** e **MB/h**: velocidade real. **ETA**: quanto falta para o alvo.
- **aceitos**: precisa ficar acima de ~80%. Se cair, veja `rejeitados` e rode `python amostra.py <pasta> --rejeitados`.
- `stats.json` dentro de cada pasta de saída tem os mesmos números.

## 5. Expectativa de volume e custo

**3 GB de texto ≈ 750–800 milhões de tokens.** Com um modelo de 27B no Ollama, a vazão total fica na casa de **centenas de tokens/s**. Ou seja, a etapa de 250 MB do tiny sai em ~1–2 dias, e os 3 GB completos levariam semanas de Pod. A música vai gerar **centenas de MB** por dia, não dezenas de GB.

Como a prioridade é qualidade, o plano é:

1. **Rode 30–60 min e olhe o `MB/h` do log.** Horas até um alvo ≈ `alvo_em_MB / MB/h`. Multiplique por $0.59 para ter o custo.
2. **Treine com as primeiras etapas antes de pagar pelas próximas.** Se o modelo de 33M parar de melhorar com 500 MB ou 1 GB, você não precisa dos 3 GB.
3. Se o custo do tiny ficar alto demais, uma divisão que costuma funcionar é: **pré-treino com um modelo menor/rápido** (o TinyStories mostra que modelos minúsculos aprendem coerência com texto simples) e **27B para o SFT, a avaliação e as músicas**, onde a qualidade faz mais diferença.
4. **Se quiser mais velocidade sem trocar de modelo, use o vLLM no lugar do Ollama.** O exemplo abaixo é com o 4B; para o 27B numa GPU de 48GB, use uma versão quantizada FP8/AWQ do Hugging Face. Os scripts já suportam vLLM (`--backend vllm`; é um servidor local e gratuito dentro do Pod, não usa a API nem cobra nada da OpenAI), e normalmente ele dá várias vezes mais tokens/s em lote:

```bash
# na janela "ollama": Ctrl+c para parar o Ollama (libera a VRAM), depois:
pip install vllm
export HF_TOKEN=seu_token_hf      # gemma é "gated": aceite a licença no site do Hugging Face antes
export HF_HOME=/workspace/hf
vllm serve google/gemma-3-4b-it --max-model-len 2048 --gpu-memory-utilization 0.90 --max-num-seqs 128 --port 8000

# geradores (janelas tiny e music), com concorrência bem maior:
python gen_tiny.py  --backend vllm --base-url http://127.0.0.1:8000 --model google/gemma-3-4b-it --concurrency 80 2>&1 | tee -a /workspace/logs/tiny.log
python gen_music.py --backend vllm --base-url http://127.0.0.1:8000 --model google/gemma-3-4b-it --concurrency 48 --max-hours 24 2>&1 | tee -a /workspace/logs/music.log
```

A saída é a mesma pasta e o mesmo formato. Dá para trocar de Ollama para vLLM no meio, porque os scripts retomam de onde pararam.

## 6. Parar, retomar, reiniciar o Pod

- **Parar:** na janela do gerador, `Ctrl+c`. Tudo que já foi aceito está salvo (gravação linha a linha).
- **Retomar:** rode **o mesmo comando** de novo. O script lê o que já existe, recarrega o dedup e continua da etapa certa.
- **Pod reiniciado:** só o `/workspace` sobrevive. Reinstale com o passo 2 (o modelo já está em `/workspace/ollama`) e rode `/workspace/start_gen.sh`.
- **Aumentar o alvo depois:** `--stages 250,500,1000,2000,2500,3000,4000`. As etapas antigas são mantidas.
- **Rodar a música 24h, analisar e estender para 48h/72h:** depois das primeiras 24h o script para sozinho. Avalie com `python amostra.py /workspace/data/music -n 10 --tipo letra` e `--tipo poema`. Se a qualidade estiver boa, rode **o mesmo comando** de novo: ele continua de onde parou e o `--max-hours 24` conta mais 24h a partir dali. Repita para chegar a 72h.
- **Ajustar o tempo do music:** `--max-hours 0` = sem limite. O music tem etapas até 30 GB (`500MB,1GB,2GB,5GB,10GB,20GB,30GB`).

## 7. Pós-processamento: remover quase-duplicatas e exportar `.txt`

Depois que a geração terminar (CPU apenas; pode desligar o Ollama/vLLM):

```bash
cd /workspace/LAB/datagen
python dedup.py --src /workspace/data/tiny  --dst /workspace/data/tiny_dedup  --export-txt
python dedup.py --src /workspace/data/music --dst /workspace/data/music_dedup --export-txt
```

Resultado em `tiny_dedup/`:
- `stage_XX_.../part-*.jsonl`: registros completos (texto + prompt + metadados, útil para o SFT/Instruct).
- `stage_XX_....txt`: só os textos separados por `<|endoftext|>`, prontos para o tokenizador e o pré-treino.

As etapas são **incrementais**. Para treinar com "1 GB", junte `stage_01` + `stage_02` + `stage_03`:

```bash
cat /workspace/data/tiny_dedup/stage_0{1,2,3}_*.txt > /workspace/data/tiny_1GB.txt
```

## 8. Baixar os dados para o seu computador

```bash
# no Pod: compactar
cd /workspace/data && tar -I 'zstd -T0 -10' -cf tiny_dedup.tar.zst tiny_dedup
# no seu PC:
rsync -avP -e "ssh -p PORTA" root@IP_DO_POD:/workspace/data/tiny_dedup.tar.zst .
tar -I zstd -xf tiny_dedup.tar.zst
```

## 9. Gerar o tiny em várias máquinas (RunPod + PC + notebook)

Cada máquina grava na **sua própria pasta** (`--out` diferente). No final, as pastas são juntadas com dedup, e as etapas são refeitas misturando todos os modelos.

### 9.1 Em cada máquina local (Linux)

```bash
cd ~/LAB/datagen          # ou onde estiver a pasta datagen
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

O Ollama local precisa aceitar requisições em paralelo. Pare o serviço e suba-o com as variáveis:

```bash
sudo systemctl stop ollama
OLLAMA_NUM_PARALLEL=2 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_KEEP_ALIVE=-1 ollama serve
```

Em outro terminal ou janela do tmux:

| Máquina | GPU | Modelo | Comando |
|---|---|---|---|
| PC (este) | GTX 1650 4GB | `gemma3:4b` (3,4GB, cabe no limite) | `python gen_tiny.py --model gemma3:4b --concurrency 2 --out ~/datagen_out/tiny_pc` |
| Notebook | ≥ 10GB VRAM | `gemma3:12b` | `python gen_tiny.py --model gemma3:12b --concurrency 4 --out ~/datagen_out/tiny_note` |
| Notebook | < 10GB VRAM | `gemma3:4b` | `python gen_tiny.py --model gemma3:4b --concurrency 2 --out ~/datagen_out/tiny_note` |

- `gemma3:latest` é o mesmo modelo que o `gemma3:4b`.
- **Não use o `qwen2.5vl`**: é um modelo de visão (6GB) que não cabe em 4GB (roda pela CPU, muito lento) e não é feito para escrita criativa.
- Teste primeiro com `--max-records 20` e leia com `python amostra.py ~/datagen_out/tiny_pc -n 3`. Modelos 4B erram mais em português; o filtro de qualidade e o avaliador (9.3) existem para isso.
- Velocidade esperada: GTX 1650 + 4B ≈ 0,2–0,5 MB/h. Ajuda, mas o grosso continua vindo do Pod.

### 9.2 Juntar tudo (com dedup entre máquinas)

Traga as pastas para uma mesma máquina (rsync/scp) e rode:

```bash
python dedup.py --src tiny_runpod tiny_pc tiny_note --dst tiny_dedup --workers 6
```

O relatório final mostra quantas quase-duplicatas vieram de cada fonte.

### 9.3 Avaliar com o modelo-juiz e descartar inconsistentes

O `avaliar.py` dá notas de 1 a 10 para gramática, coerência, consistência, adequação ao público e cumprimento da instrução (nas músicas, também rima e métrica). Nos fatos históricos, ele penaliza erros factuais. Use o **modelo mais forte** como juiz (o 27B no Pod):

```bash
python avaliar.py --src /workspace/data/tiny_dedup --dst /workspace/data/tiny_aval \
    --model gemma3:27b-it-q8_0 --concurrency 12
```

- Avaliar é bem mais barato que gerar (a resposta tem ~50 tokens), mas disputa a GPU com os geradores. O ideal é rodar depois da geração, ou numa pausa dela.
- Use o mesmo `--num-ctx` dos geradores (padrão 2048), senão o Ollama recarrega o modelo a cada troca.
- Pode parar e retomar. As notas ficam em `tiny_aval/notas.jsonl`, e o log mostra os reprovados por **tipo/modelo**, o que ajuda a decidir se vale manter os textos do 4B.
- Mudar o corte sem reavaliar: `python avaliar.py --src ... --dst ... --refiltrar --min-media 7.5 --min-cada 6`

### 9.4 Refazer as etapas com a mistura final

```bash
python dedup.py --src /workspace/data/tiny_aval --dst /workspace/data/tiny_final \
    --restage 250,500,1000,2000,2500,3000 --export-txt
```

Ordem recomendada: **dedup (9.2) → avaliar (9.3) → restage (9.4)**. Assim o juiz não gasta tempo com duplicatas, e as etapas finais têm o tamanho certo já com os reprovados removidos.

## 10. Gerar o tiny pela API do Gemini (neste notebook)

Modelo: `gemini-3.5-flash-lite`. Preço: **$0,30 / $2,50 por 1M tokens** (entrada/saída) no modo online, e **metade no Batch API** ($0,15 / $1,25). Tokens de "thinking" são cobrados como saída, por isso os scripts pedem `thinkingLevel=minimal`. Se o modelo recusar, eles seguem sem esse campo e avisam no log.

Os dois modos gravam na **mesma pasta** da geração do RunPod, continuando as etapas. Cada registro guarda o campo `model`, então dá para separar depois. O gasto real (tokens cobrados) é somado em `<pasta>/custo_api.json`, e o `--max-cost-usd` vale para o **total da pasta**, somando todas as execuções e os dois modos.

### 10.1 Preparar

```bash
cd ~/LAB/datagen
pip install -r requirements.txt
export GEMINI_API_KEY=sua_chave          # mesmo valor usado no test-gemini.py
OUT=~/LAB/dataset_lab/data/tiny
cp -r $OUT ${OUT}_backup_runpod          # cópia de segurança (22 MB)
```

### 10.2 Teste rápido no modo online (centavos)

```bash
python gen_tiny.py --backend gemini --model gemini-3.5-flash-lite --out $OUT \
    --concurrency 8 --max-records 30 --max-cost-usd 0.10
python amostra.py $OUT -n 5          # leia as histórias novas (model = gemini-3.5-flash-lite)
cat $OUT/custo_api.json
```

O log mostra `custo $X (… /mil docs aceitos)`. Esse é o custo real por documento, que serve para planejar o resto.

### 10.3 Geração em volume pelo Batch API (metade do preço, recomendado)

```bash
# 1) simule primeiro: mostra a estimativa e não envia nada
python gen_tiny_batch.py enviar --out $OUT --n 10000 --max-cost-usd 28 --simular

# 2) envie um primeiro lote pequeno para medir o custo real
python gen_tiny_batch.py enviar --out $OUT --n 2000 --max-cost-usd 28

# 3) espere e baixe automaticamente (deixe numa janela do tmux)
python gen_tiny_batch.py aguardar --out $OUT

# 4) com o custo real em mãos, envie lotes maiores até o orçamento
python gen_tiny_batch.py enviar --out $OUT --n 10000 --max-cost-usd 28
python gen_tiny_batch.py aguardar --out $OUT
```

- O `enviar` **recusa** o lote se `já gasto + lotes em andamento + estimativa` passar do `--max-cost-usd`. A estimativa é conservadora, e o custo real costuma ficar abaixo dela.
- Um lote leva de minutos a no máximo 24h. `status` mostra a situação e `baixar` processa só os lotes concluídos, sem duplicar.
- Os resultados passam pelos mesmos filtros do modo online. O que for reprovado aparece em `rejeitados_amostra.jsonl`.
- Use `--max-cost-usd` um pouco abaixo do saldo, como 28 para um saldo de 30, porque algumas requisições ainda em andamento podem passar alguns centavos do limite.

### 10.4 Modo online em volume (se não quiser esperar o batch)

```bash
python gen_tiny.py --backend gemini --model gemini-3.5-flash-lite --out $OUT \
    --concurrency 16 --max-cost-usd 28 2>&1 | tee -a gemini_tiny.log
```

Para sozinho no limite de gasto. Se aparecerem muitos erros 429 (limite de requisições da sua conta), reduza `--concurrency`.

## Referência: formato de cada registro (JSONL)

```json
{"id": "…", "type": "historia | fato_historico | letra | poema | poesia",
 "text": "o texto gerado",
 "meta": {"palavras": ["bola","correr","feliz"], "cenario": "…", "tom": "…", "estilo": "…", "...": "..."},
 "prompt": "a instrução usada (vira o dataset Instruct/SFT, como no TinyStories-Instruct)",
 "model": "gemma3:27b-it-q8_0", "ts": 1731350000}
```
