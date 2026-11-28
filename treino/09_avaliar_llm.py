#!/usr/bin/env python3
"""Avaliação de qualidade das histórias geradas: avaliador LLM + avaliação humana.

Usa as gerações do 08_testes.py (testes/<nome>/*.jsonl). Como no TinyStories
(GPT-Eval), um modelo grande dá notas a cada texto sem saber qual modelo o
escreveu. Uma amostra é avaliada também por pessoas, às cegas, para medir quanto
o avaliador LLM concorda com humanos.

Critérios (notas de 1 a 5) — os mesmos para o LLM e para os humanos:
  gramatica          português correto e natural
  coerencia          faz sentido do começo ao fim; personagens e fatos não se contradizem
  criatividade       ideias e acontecimentos interessantes, não só clichês
  segue_pedido       usa palavras, personagens, cenário e problema pedidos
  final_pedido       o final segue o que foi pedido (triste, tranquilo, circular...)
  adequacao_publico  vocabulário, tema e tamanho adequados ao público pedido
  fatos              só para "texto sobre história": correção histórica (senão vazio)
E, como no TinyStories, a faixa etária que o autor do texto parece ter
(idade_estimada: "3-5", "6-8", "9-11", "12-14", "15+").

Passos:
  1. notas      o avaliador LLM dá notas a todos os textos (pode parar e retomar)
  2. resumo     tabela das notas médias por modelo (notas_llm.md)
  3. humano     sorteia a amostra para avaliação humana, às cegas
  4. comparar   compara as notas humanas com as do LLM

Uso:
  python treino/09_avaliar_llm.py notas testes/sft_limpo_todos --backend gemini --model gemini-3.5-flash
  python treino/09_avaliar_llm.py notas testes/sft_limpo_todos --backend ollama --model qwen3.5:27b \\
      --base-url http://<ip>:11434 --think off
  # serviço compatível com a API da OpenAI (chave em LLM_API_KEY; o script chama <base-url>/v1/chat/completions)
  python treino/09_avaliar_llm.py notas testes/sft_limpo_final --backend openai --base-url https://<endpoint> \
      --model <id-do-modelo>
  python treino/09_avaliar_llm.py resumo testes/sft_limpo_todos
  python treino/09_avaliar_llm.py humano testes/sft_limpo_todos --por-modelo 10
  python treino/09_avaliar_llm.py comparar testes/sft_limpo_todos
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.util
import io
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "dataset_lab" / "data" / "treino" / "sft_limpo" / "eval.jsonl"
CRITERIOS = ["gramatica", "coerencia", "criatividade", "segue_pedido", "final_pedido", "adequacao_publico",
             "fatos"]
IDADES = ["3-5", "6-8", "9-11", "12-14", "15+"]
FAIXAS_PEDIDO = ["3 a 5", "6 a 8", "9 a 11", "12 a 14"]   # mesma ordem de IDADES
REF = "referencia"

SYSTEM = ("Você é um professor exigente que avalia textos infantis em português do Brasil. "
          "Responda apenas com JSON válido.")

RUBRICA = """Critérios (nota inteira de 1 a 5). A escala é ABSOLUTA: avalie o texto como ele é, sem descontar por ter sido escrito por um modelo pequeno ou por uma criança. Cada critério é independente (um texto pode ter gramática 4 e coerência 2). Use a escala inteira.

- gramatica: português correto e natural, concordância, sem palavras inventadas.
  5 sem erros, soa natural | 4 um ou dois erros leves | 3 erros frequentes, mas o texto se entende | 2 erros em muitas frases, algumas difíceis de entender | 1 quase ilegível
- coerencia: faz sentido do começo ao fim, com causa e consequência; personagens, nomes, espécies e fatos não se contradizem.
  5 faz sentido inteira | 4 um deslize pequeno | 3 dá para seguir o fio, mas há contradições (personagem muda de nome ou de espécie) | 2 trechos soltos, eventos sem motivo, o tema se perde | 1 não forma uma história
- criatividade: ideias e acontecimentos interessantes, não só clichês repetidos.
  5 original e envolvente | 3 previsível, mas com algum elemento próprio | 1 só clichês ou repetição
- segue_pedido: usa as palavras, os personagens, o cenário, o problema e o formato pedidos.
  5 usa tudo | 4 falta um item | 3 usa cerca de metade | 2 usa pouco | 1 ignora o pedido
- final_pedido: o final segue o que foi pedido (por exemplo, triste, agridoce, tranquilo, circular). Se o pedido não especifica o final, avalie se o texto tem um final claro.
  5 exatamente o final pedido | 3 tem final, mas de outro tipo | 1 sem final ou cortado
- adequacao_publico: vocabulário, tema e tamanho adequados ao público pedido.
  5 adequado | 3 parcialmente (vocabulário ou tamanho fora da faixa) | 1 inadequado
- fatos: SOMENTE se o pedido for "texto sobre história": correção histórica (datas, nomes, lugares, acontecimentos). Nos outros casos, use null.
  5 sem erros | 3 um erro ou imprecisão | 1 erro grave (pessoa, época ou lugar errado)

Também diga a faixa etária que o AUTOR do texto parece ter, pela maturidade da escrita: "3-5", "6-8", "9-11", "12-14" ou "15+".
O texto pode ter sido cortado no fim por limite de tamanho; se estiver incompleto, considere isso em coerencia e final_pedido."""


def carregar_llmclient():
    """Importa o LLMClient de datagen/common.py (o nome 'common' colide com treino/common.py)."""
    spec = importlib.util.spec_from_file_location("datagen_common", ROOT / "datagen" / "common.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["datagen_common"] = mod
    spec.loader.exec_module(mod)
    return mod.LLMClient


def chave(l: dict) -> str:
    return f"{l['execucao']}|{l['caso']}|{l['amostra']}"


def carregar_textos(pasta: Path, com_referencia: bool) -> list[dict]:
    textos = []
    for p in sorted(pasta.glob("*.jsonl")):
        if p.name.startswith("notas_"):
            continue
        for line in open(p, encoding="utf-8"):
            l = json.loads(line)
            textos.append({"execucao": p.stem, "modelo": l["modelo"], "caso": l["caso"], "amostra": l["amostra"],
                           "id": l.get("id"), "type": l.get("type"), "publico": l.get("publico"),
                           "prompt": l["prompt"], "texto": l["texto"]})
    if com_referencia and textos and textos[0]["id"]:
        refs = {}
        for line in open(EVAL, encoding="utf-8"):
            r = json.loads(line)
            refs[r["id"]] = r["text"]
        vistos = set()
        for t in list(textos):
            if t["caso"] in vistos or t["id"] not in refs:
                continue
            vistos.add(t["caso"])
            textos.append(t | {"execucao": REF, "modelo": REF, "amostra": 0, "texto": refs[t["id"]]})
    return textos


def montar_prompt(t: dict) -> str:
    fatos = ("Este pedido É um texto sobre história: dê obrigatoriamente uma nota de 1 a 5 em \"fatos\"."
             if t["type"] == "fato_historico" else "Este pedido NÃO é texto sobre história: use \"fatos\": null.")
    return (f"Avalie o TEXTO abaixo, escrito a partir do PEDIDO.\n\nPEDIDO:\n{t['prompt']}\n\n"
            f"TEXTO:\n{t['texto']}\n\n{RUBRICA}\n{fatos}\n\n"
            'Responda só com JSON: {"gramatica": n, "coerencia": n, "criatividade": n, "segue_pedido": n, '
            '"final_pedido": n, "adequacao_publico": n, "fatos": n ou null, "idade_estimada": "...", '
            '"comentario": "<uma frase com o principal problema>"}')


def extrair_json(txt: str) -> dict | None:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    for c in CRITERIOS:
        v = d.get(c)
        if c == "fatos" and v in (None, "null", ""):
            d[c] = None
            continue
        try:
            d[c] = max(1, min(5, int(round(float(v)))))
        except (TypeError, ValueError):
            return None
    return d


async def cmd_notas(args):
    pasta = Path(args.pasta)
    saida = pasta / "notas_llm.jsonl"
    feitos = set()
    if saida.exists():
        feitos = {json.loads(l)["chave"] for l in open(saida, encoding="utf-8") if l.strip()}
    textos = [t for t in carregar_textos(pasta, not args.sem_referencia) if chave(t) not in feitos]
    if args.limite:
        textos = textos[:args.limite]
    print(f"{len(feitos)} já avaliados; avaliando {len(textos)} com {args.backend}:{args.model}", flush=True)
    if not textos:
        return
    LLMClient = carregar_llmclient()
    think = {"on": True, "off": False}.get(args.think)
    cli = LLMClient(args.base_url, args.model, backend=args.backend, think=think)
    if args.backend in ("openai", "vllm"):
        cli.api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or cli.api_key
        cli.extra = json.loads(args.extra) if args.extra else {}
    sem = asyncio.Semaphore(args.concorrencia)
    fh = open(saida, "a", encoding="utf-8")
    cont = {"ok": 0, "falhas": 0}

    async def um(t):
        async with sem:
            for tentativa in range(3):
                try:
                    txt, _, _ = await cli.chat(SYSTEM, montar_prompt(t), max_tokens=args.max_tokens,
                                               temperature=0.0, top_p=1.0, num_ctx=8192, repeat_penalty=1.0,
                                               json_mode=not args.sem_json_mode)
                    d = extrair_json(txt)
                    if d:
                        fh.write(json.dumps({"chave": chave(t), "execucao": t["execucao"], "modelo": t["modelo"],
                                             "caso": t["caso"], "amostra": t["amostra"], "type": t["type"],
                                             "publico": t["publico"], "avaliador": f"{args.backend}:{args.model}" + (f" {args.extra}" if args.extra else ""),
                                             **{c: d[c] for c in CRITERIOS},
                                             "idade_estimada": d.get("idade_estimada"),
                                             "comentario": d.get("comentario", "")}, ensure_ascii=False) + "\n")
                        fh.flush()
                        cont["ok"] += 1
                        if cont["ok"] % 25 == 0:
                            print(f"  {cont['ok']}/{len(textos)} avaliados", flush=True)
                        return
                except Exception as e:  # noqa: BLE001
                    if tentativa == 2:
                        print(f"[erro] {chave(t)}: {e}", flush=True)
                await asyncio.sleep(2 * (tentativa + 1))
            cont["falhas"] += 1

    await asyncio.gather(*(um(t) for t in textos))
    fh.close()
    await cli.close()
    print(f"fim: {cont['ok']} avaliados, {cont['falhas']} falhas -> {saida}")
    print("rode de novo o mesmo comando para tentar as falhas; depois use 'resumo'")


def media(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def fmt(v, casas=2):
    return "-" if v is None else f"{v:.{casas}f}"


def ordem_execucoes(execs):
    def tam(e):
        m = re.search(r"_(\d+)M_", e + "_")
        return int(m.group(1)) if m else 10 ** 6
    return sorted(execs, key=tam)


def cmd_resumo(args):
    pasta = Path(args.pasta)
    notas = [json.loads(l) for l in open(pasta / "notas_llm.jsonl", encoding="utf-8") if l.strip()]
    por = defaultdict(list)
    for n in notas:
        por[n["execucao"]].append(n)
    execs = ordem_execucoes(por)
    avaliador = notas[0]["avaliador"] if notas else "-"
    md = [f"# Notas do avaliador LLM: {pasta.name}\n", f"Avaliador: `{avaliador}` | notas de 1 a 5 | "
          f"`{REF}` = texto escrito pelo modelo gerador para o mesmo pedido\n",
          "| execução | n | " + " | ".join(CRITERIOS) + " | média |", "|---|---|" + "---|" * (len(CRITERIOS) + 1)]
    for e in execs:
        ns = por[e]
        ms = [media([n[c] for n in ns]) for c in CRITERIOS]
        geral = media([m for m in ms[:-1] if m is not None])
        md.append(f"| {e} | {len(ns)} | " + " | ".join(fmt(m) for m in ms) + f" | {fmt(geral)} |")
    md += ["\n## Faixa etária estimada do autor (% dos textos)\n", "| execução | " + " | ".join(IDADES) + " |",
           "|---|" + "---|" * len(IDADES)]
    for e in execs:
        ns = por[e]
        md.append(f"| {e} | " + " | ".join(
            f"{100 * sum(n.get('idade_estimada') == i for n in ns) / len(ns):.0f}%" for i in IDADES) + " |")
    md += ["\n## Faixa pedida x faixa estimada pelo avaliador\n",
           "O avaliador estima a idade do autor pela maturidade da escrita. 'Acerto' = a faixa estimada é a "
           "faixa pedida; 'abaixo' = o texto parece de uma criança mais nova que o público pedido.\n",
           "| execução | acerto | abaixo | acima | " + " | ".join(f"acerto {p}" for p in FAIXAS_PEDIDO) + " |",
           "|---|---|---|---|" + "---|" * len(FAIXAS_PEDIDO)]
    for e in execs:
        difs, por_faixa = [], defaultdict(list)
        for n in por[e]:
            pedida = next((i for i, p in enumerate(FAIXAS_PEDIDO) if p in (n.get("publico") or "")), None)
            est = IDADES.index(n["idade_estimada"]) if n.get("idade_estimada") in IDADES else None
            if pedida is None or est is None:
                continue
            difs.append(est - pedida)
            por_faixa[pedida].append(est == pedida)
        if not difs:
            continue
        pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"
        md.append(f"| {e} | {pct([d == 0 for d in difs])} | {pct([d < 0 for d in difs])} | "
                  f"{pct([d > 0 for d in difs])} | " + " | ".join(pct(por_faixa[i]) for i in range(len(FAIXAS_PEDIDO)))
                  + " |")
    md += ["\n## Média geral por público pedido\n",
           "| execução | 3 a 5 | 6 a 8 | 9 a 11 | 12 a 14 |", "|---|---|---|---|---|"]
    for e in execs:
        cel = []
        for p in ["3 a 5", "6 a 8", "9 a 11", "12 a 14"]:
            ns = [n for n in por[e] if p in (n.get("publico") or "")]
            cel.append(fmt(media([media([n[c] for c in CRITERIOS[:-1]]) for n in ns])))
        md.append(f"| {e} | " + " | ".join(cel) + " |")
    (pasta / "notas_llm.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:len(execs) + 4]))
    print(f"\nsalvo em {pasta / 'notas_llm.md'}")


def cmd_humano(args):
    pasta = Path(args.pasta)
    destino = pasta / "avaliacao_humana"
    if (destino / "chave.json").exists() and not args.refazer:
        raise SystemExit(f"{destino} já existe. Use --refazer para sortear outra amostra (apaga a anterior).")
    destino.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    textos = carregar_textos(pasta, not args.sem_referencia)
    por = defaultdict(list)
    for t in textos:
        por[t["execucao"]].append(t)
    amostra = []
    for e in ordem_execucoes(por):
        grupos = defaultdict(list)            # estratifica por tipo x público
        for t in por[e]:
            grupos[(t["type"], t["publico"])].append(t)
        for g in grupos.values():
            rng.shuffle(g)
        fila = [t for rodada in range(max(map(len, grupos.values())))
                for k in sorted(grupos, key=str) if rodada < len(grupos[k]) for t in [grupos[k][rodada]]]
        amostra += fila[:args.por_modelo]
    rng.shuffle(amostra)
    chave_map = {}
    leitura = [f"# Avaliação humana: {pasta.name}\n",
               f"{len(amostra)} textos, em ordem aleatória. Você não sabe qual modelo escreveu cada um, "
               "de propósito. Anote as notas em `notas_humanas.csv`, pelo código.\n",
               "## Rubrica (notas de 1 a 5)\n", RUBRICA.replace("Também diga", "idade_estimada: diga"), "\n---\n"]
    linhas = []
    for i, t in enumerate(amostra, 1):
        cod = f"H{i:03d}"
        chave_map[cod] = chave(t)
        leitura.append(f"## {cod}\n\n**Pedido**\n\n```\n{t['prompt']}\n```\n\n**Texto**\n\n{t['texto']}\n\n---\n")
        linhas.append({"codigo": cod, **{c: ("" if c != "fatos" or t["type"] == "fato_historico" else "-")
                                          for c in CRITERIOS}, "idade_estimada": "", "comentario": ""})
    (destino / "folha_leitura.md").write_text("\n".join(leitura), encoding="utf-8")
    with open(destino / "notas_humanas.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["codigo", *CRITERIOS, "idade_estimada", "comentario"])
        w.writeheader()
        w.writerows(linhas)
    (destino / "chave.json").write_text(json.dumps(chave_map, indent=1), encoding="utf-8")
    cont = defaultdict(int)
    for t in amostra:
        cont[t["execucao"]] += 1
    print(f"{len(amostra)} textos sorteados: {dict(cont)}")
    print(f"leia:  {destino / 'folha_leitura.md'}\nnotas: {destino / 'notas_humanas.csv'}  "
          f"(para mais de uma pessoa, copie para notas_humanas_<nome>.csv)\n"
          f"NÃO abra o chave.json antes de terminar: ele revela qual modelo escreveu cada texto.")


def ranks(xs):
    ordem = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[ordem[j + 1]] == xs[ordem[i]]:
            j += 1
        for k in range(i, j + 1):
            r[ordem[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def ler_humanas(destino: Path) -> dict[str, dict[str, dict]]:
    out = {}
    for p in sorted(destino.glob("notas_humanas*.csv")):
        pessoa = p.stem.removeprefix("notas_humanas").lstrip("_") or "avaliador1"
        notas = {}
        bruto = p.read_bytes()
        try:
            texto = bruto.decode("utf-8-sig")
        except UnicodeDecodeError:          # planilhas às vezes salvam em Latin-1
            texto = bruto.decode("latin-1")
        primeira = texto.splitlines()[0] if texto else ""
        if True:
            f = io.StringIO(texto, newline="")
            for row in csv.DictReader(f, delimiter=";" if primeira.count(";") > primeira.count(",") else ","):
                d = {}
                for c in CRITERIOS:
                    try:
                        d[c] = int(str(row.get(c, "")).strip())
                    except ValueError:
                        d[c] = None
                if any(v is not None for v in d.values()):
                    d["idade_estimada"] = (row.get("idade_estimada") or "").strip()
                    notas[row["codigo"].strip()] = d
        if notas:
            out[pessoa] = notas
    return out


def cmd_comparar(args):
    pasta = Path(args.pasta)
    destino = pasta / "avaliacao_humana"
    chave_map = json.loads((destino / "chave.json").read_text(encoding="utf-8"))
    llm = {json.loads(l)["chave"]: json.loads(l) for l in open(pasta / "notas_llm.jsonl", encoding="utf-8")
           if l.strip()}
    humanas = ler_humanas(destino)
    if not humanas:
        raise SystemExit("nenhuma nota humana preenchida em notas_humanas*.csv")
    md = [f"# Notas humanas x avaliador LLM: {pasta.name}\n"]
    for pessoa, notas in humanas.items():
        md += [f"## {pessoa} ({len(notas)} textos avaliados)\n",
               "Correlação de Spearman por texto (1 = mesma ordem; acima de ~0,5 é boa concordância) e "
               "diferença média (humano - LLM).\n",
               "| critério | n | Spearman | diferença média |", "|---|---|---|---|"]
        for c in CRITERIOS:
            pares = [(h[c], llm[chave_map[cod]][c]) for cod, h in notas.items()
                     if h.get(c) is not None and chave_map.get(cod) in llm and llm[chave_map[cod]][c] is not None]
            if not pares:
                continue
            a, b = zip(*pares)
            md.append(f"| {c} | {len(pares)} | {fmt(spearman(a, b))} | "
                      f"{fmt(sum(x - y for x, y in pares) / len(pares))} |")
        idades = [(h["idade_estimada"], llm[chave_map[cod]].get("idade_estimada")) for cod, h in notas.items()
                  if h.get("idade_estimada") and chave_map.get(cod) in llm]
        if idades:
            md.append(f"\nFaixa etária estimada igual à do LLM em {100 * sum(x == y for x, y in idades) / len(idades):.0f}%"
                      f" dos {len(idades)} textos.\n")
        # concordância detalhada: exata, a 1 ponto, e só textos de modelos (sem referências)
        so_mod = {cod for cod in notas if not chave_map.get(cod, "").startswith(REF)}
        md += ["\n### Concordância detalhada\n",
               "igual = mesma nota; ±1 = notas a até 1 ponto; última coluna = Spearman só com textos dos modelos "
               "(sem as referências, que esticam a escala).\n",
               "| critério | igual | ±1 | Spearman sem referências |", "|---|---|---|---|"]
        for c in CRITERIOS:
            pares = [(h[c], llm[chave_map[cod]][c], cod in so_mod) for cod, h in notas.items()
                     if h.get(c) is not None and chave_map.get(cod) in llm and llm[chave_map[cod]][c] is not None]
            if not pares:
                continue
            pm = [(x, y) for x, y, m in pares if m]
            md.append(f"| {c} | {100 * sum(x == y for x, y, _ in pares) / len(pares):.0f}% | "
                      f"{100 * sum(abs(x - y) <= 1 for x, y, _ in pares) / len(pares):.0f}% | "
                      f"{fmt(spearman(*zip(*pm))) if len(pm) > 2 else '-'} |")
        idades = [(x, y) for x, y in idades if x in IDADES and y in IDADES]
        if idades:
            cont = defaultdict(int)
            for x, y in idades:
                cont[(x, y)] += 1
            usadas = [i for i in IDADES if any(i in par for par in cont)]
            md += ["\n### Faixa etária estimada: humano (linhas) x LLM (colunas)\n",
                   "| humano \\ LLM | " + " | ".join(usadas) + " |", "|---|" + "---|" * len(usadas)]
            for r in usadas:
                md.append(f"| {r} | " + " | ".join(str(cont[(r, c)]) for c in usadas) + " |")
            dist = [abs(IDADES.index(x) - IDADES.index(y)) for x, y in idades]
            md.append(f"\nA até uma faixa de distância: {100 * sum(v <= 1 for v in dist) / len(dist):.0f}%. "
                      f"Spearman = {fmt(spearman([IDADES.index(x) for x, _ in idades], [IDADES.index(y) for _, y in idades]))}.\n")
        md += ["\n### Média por modelo (humano | LLM, mesmos textos)\n", "| execução | n | humano | LLM |",
               "|---|---|---|---|"]
        por = defaultdict(list)
        for cod, h in notas.items():
            if chave_map.get(cod) in llm:
                por[chave_map[cod].split("|")[0]].append((media([h[c] for c in CRITERIOS[:-1]]),
                                                          media([llm[chave_map[cod]][c] for c in CRITERIOS[:-1]])))
        execs = ordem_execucoes(por)
        mh = [media([x for x, _ in por[e]]) for e in execs]
        ml = [media([y for _, y in por[e]]) for e in execs]
        for e, x, y in zip(execs, mh, ml):
            md.append(f"| {e} | {len(por[e])} | {fmt(x)} | {fmt(y)} |")
        if len(execs) >= 3 and None not in mh and None not in ml:
            md.append(f"\nOrdem dos modelos: Spearman humano x LLM = {fmt(spearman(mh, ml))}\n")
    if len(humanas) >= 2:
        nomes = list(humanas)
        a, b = humanas[nomes[0]], humanas[nomes[1]]
        md += [f"\n## Concordância entre pessoas ({nomes[0]} x {nomes[1]})\n",
               "É o teto: o LLM dificilmente concorda com uma pessoa mais do que duas pessoas concordam entre si.\n",
               "| critério | n | Spearman |", "|---|---|---|"]
        for c in CRITERIOS:
            pares = [(a[k][c], b[k][c]) for k in set(a) & set(b) if a[k][c] is not None and b[k][c] is not None]
            if pares:
                x, y = zip(*pares)
                md.append(f"| {c} | {len(pares)} | {fmt(spearman(x, y))} |")
    (destino / "comparacao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nsalvo em {destino / 'comparacao.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("notas", help="avaliador LLM dá notas a todos os textos")
    n.add_argument("pasta")
    n.add_argument("--backend", choices=["ollama", "vllm", "openai", "gemini"], default="ollama")
    n.add_argument("--base-url", default="http://127.0.0.1:11434")
    n.add_argument("--model", required=True)
    n.add_argument("--think", choices=["on", "off", "auto"], default="auto",
                   help="Ollama: off para modelos com raciocínio (qwen3 etc.)")
    n.add_argument("--concorrencia", type=int, default=4)
    n.add_argument("--max-tokens", type=int, default=600)
    n.add_argument("--limite", type=int, default=0, help="Só para teste: avalia N textos")
    n.add_argument("--sem-referencia", action="store_true", help="Não avalia os textos de referência")
    n.add_argument("--extra", default="",
                   help='JSON com campos extras para a API OpenAI, ex. \'{"reasoning_effort": "none"}\' '
                        '(desliga o raciocínio do DeepSeek V4 na DigitalOcean)')
    n.add_argument("--sem-json-mode", action="store_true",
                   help="Não pede resposta em modo JSON (para provedores que recusam response_format)")
    r = sub.add_parser("resumo", help="tabela das notas do LLM por modelo")
    r.add_argument("pasta")
    h = sub.add_parser("humano", help="sorteia a amostra para avaliação humana")
    h.add_argument("pasta")
    h.add_argument("--por-modelo", type=int, default=10)
    h.add_argument("--seed", type=int, default=2026)
    h.add_argument("--sem-referencia", action="store_true")
    h.add_argument("--refazer", action="store_true")
    c = sub.add_parser("comparar", help="compara notas humanas com as do LLM")
    c.add_argument("pasta")
    args = ap.parse_args()
    if args.cmd == "notas":
        asyncio.run(cmd_notas(args))
    else:
        {"resumo": cmd_resumo, "humano": cmd_humano, "comparar": cmd_comparar}[args.cmd](args)


if __name__ == "__main__":
    main()
