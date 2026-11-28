#!/usr/bin/env python3
"""Perda de validação por faixa etária e por fonte, para cada modelo.

Usa os textos de validação do pré-treino (nunca vistos no treino) e o índice
val_<grupo>.idx.jsonl, que diz o público de cada documento. Os textos gerados
têm faixa etária por documento (3-5, 6-8, 9-11, 12-14 anos; história e texto
sobre história). Historinhas (~5-10 anos, estimado) e TinyStories (3-4 anos)
entram como grupos próprios.

A perda é a média por token (entropia cruzada), como a "val" do 05_pretrain.py.
Cada documento é avaliado sozinho, começando depois de um <|endoftext|>;
documentos com mais de block_size tokens são divididos em pedaços.

Uso:
  python treino/10_perda_faixa.py runs/estudo3ep_{1M,3M,7M,9M,13M,22M,33M}/final.pt
  python treino/10_perda_faixa.py runs/estudo3ep_*/final.pt --sem-oficial --nome pretreino

Saída: testes/perda_faixa_<nome>/perda_faixa.md e perda_faixa.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, WORK
from model import load_checkpoint

FAIXAS = ["3 a 5", "6 a 8", "9 a 11", "12 a 14"]


def grupo_do_doc(arquivo: str, d: dict) -> list[str]:
    """Grupos de que o documento faz parte (um doc conta em mais de um agregado)."""
    if arquivo == "gerados":
        faixa = next((f for f in FAIXAS if f in (d.get("publico") or "")), "?")
        tipo = "história" if d.get("type") == "historia" else "texto sobre história"
        return [f"gerados {faixa}", f"gerados {tipo} {faixa}", "gerados (todos)"]
    return {"historinhas": ["historinhas (~5-10)"], "tinystories": ["tinystories (3-4)"],
            "tinystories_oficial": ["tinystories oficial (3-4)"]}[arquivo]


def pedacos(tokens: np.ndarray, eot: int, block: int):
    """Divide um documento em pares (entrada, alvo) de até block tokens."""
    seq = np.concatenate(([eot], tokens)).astype(np.int64)
    for i in range(0, len(tokens), block):
        x = seq[i:i + block]
        y = seq[i + 1:i + 1 + block]
        yield x[:len(y)], y


@torch.no_grad()
def avaliar(model, docs, eot, device, max_tokens_lote: int):
    """docs: lista de (doc_idx, tokens). Retorna {doc_idx: (soma_perda, n_tokens)}."""
    block = model.cfg.block_size
    itens = [(di, x, y) for di, t in docs for x, y in pedacos(t, eot, block)]
    itens.sort(key=lambda it: len(it[1]))
    res = defaultdict(lambda: [0.0, 0])
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    i = 0
    while i < len(itens):
        L = len(itens[i][1])
        j = i
        while j < len(itens) and (j - i + 1) * len(itens[j][1]) <= max_tokens_lote:
            j += 1
        j = max(j, i + 1)
        lote = itens[i:j]
        L = max(len(x) for _, x, _ in lote)
        X = torch.zeros((len(lote), L), dtype=torch.long)
        Y = torch.full((len(lote), L), -100, dtype=torch.long)
        for k, (_, x, y) in enumerate(lote):
            X[k, :len(x)] = torch.from_numpy(x)
            Y[k, :len(y)] = torch.from_numpy(y)
        X, Y = X.to(device), Y.to(device)
        with ctx:
            logits, _ = model(X)
        perda = F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y.view(-1), ignore_index=-100,
                                reduction="none").view(Y.shape)
        somas = perda.sum(1).tolist()
        ns = (Y != -100).sum(1).tolist()
        for (di, _, _), s, n in zip(lote, somas, ns):
            res[di][0] += s
            res[di][1] += n
        i = j
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--data", default=str(WORK / "tokens" / "bpe_8k"))
    ap.add_argument("--nome", default="pretreino")
    ap.add_argument("--sem-oficial", action="store_true",
                    help="Pula a validação oficial do TinyStories (4,7M tokens; a mais demorada)")
    ap.add_argument("--max-tokens-lote", type=int, default=16384)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(args.data)
    eot = json.loads((data / "meta.json").read_text())["eot_id"]
    arquivos = ["gerados", "historinhas", "tinystories"] + ([] if args.sem_oficial else ["tinystories_oficial"])
    docs, grupos_doc = [], []
    for a in arquivos:
        arr = np.memmap(data / f"val_{a}.bin", dtype=np.uint16, mode="r")
        for line in open(data / f"val_{a}.idx.jsonl", encoding="utf-8"):
            d = json.loads(line)
            docs.append((len(docs), np.array(arr[d["start"]:d["start"] + d["len"]])))
            grupos_doc.append(grupo_do_doc(a, d))
    n_docs_grupo = defaultdict(int)
    for gs in grupos_doc:
        for g in gs:
            n_docs_grupo[g] += 1
    print(f"{len(docs):,} documentos de validação, {sum(len(t) for _, t in docs):,} tokens ({device})", flush=True)

    out = ROOT / "testes" / f"perda_faixa_{args.nome}"
    out.mkdir(parents=True, exist_ok=True)
    resultados = []
    for ck in args.checkpoints:
        t0 = time.time()
        model, info = load_checkpoint(ck, device)
        model.eval()
        res = avaliar(model, docs, eot, device, args.max_tokens_lote)
        soma, cont = defaultdict(float), defaultdict(int)
        for di, (s, n) in res.items():
            for g in grupos_doc[di]:
                soma[g] += s
                cont[g] += n
        r = {"execucao": Path(ck).parent.name, "modelo": info["config"]["name"], "params": model.num_params(),
             "perda": {g: soma[g] / cont[g] for g in soma}, "tokens": dict(cont)}
        resultados.append(r)
        print(f"{r['execucao']}: " + " | ".join(f"{g} {v:.3f}" for g, v in sorted(r["perda"].items())
                                                 if g.startswith("gerados ") and "hist" not in g) +
              f" | {time.time() - t0:.0f}s", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    resultados.sort(key=lambda r: r["params"])
    (out / "perda_faixa.json").write_text(json.dumps({"n_docs": n_docs_grupo, "resultados": resultados},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")

    def tabela(titulo, cols, nota=""):
        md = [f"\n## {titulo}\n", nota, "| modelo | params | " + " | ".join(cols) + " |",
              "|---|---|" + "---|" * len(cols)]
        for r in resultados:
            md.append(f"| {r['modelo']} | {r['params']:,} | " +
                      " | ".join(f"{r['perda'][c]:.3f}" if c in r["perda"] else "-" for c in cols) + " |")
        md.append("| documentos | | " + " | ".join(f"{n_docs_grupo.get(c, 0):,}" for c in cols) + " |")
        return md

    md = [f"# Perda de validação por faixa etária: {args.nome}\n",
          "Entropia cruzada média por token nos textos de validação (nunca vistos no treino). Menor é melhor. "
          "Atenção: comparar faixas mistura idade e estilo; o mais informativo é ver como a diferença entre "
          "faixas muda com o tamanho do modelo."]
    md += tabela("Textos gerados, por faixa etária pedida", [f"gerados {f}" for f in FAIXAS] + ["gerados (todos)"])
    md += tabela("Histórias geradas, por faixa", [f"gerados história {f}" for f in FAIXAS])
    md += tabela("Textos sobre história gerados, por faixa", [f"gerados texto sobre história {f}" for f in FAIXAS[1:]])
    outras = ["tinystories (3-4)", "historinhas (~5-10)"] + ([] if args.sem_oficial else ["tinystories oficial (3-4)"])
    md += tabela("Por fonte (faixa etária aproximada)", outras)
    base = resultados[0]
    md += [f"\n## Ganho relativo ao menor modelo ({base['modelo']}), em % de redução da perda\n",
           "| modelo | " + " | ".join(FAIXAS) + " | tinystories | historinhas |", "|---|" + "---|" * 6]
    for r in resultados:
        cols = [f"gerados {f}" for f in FAIXAS] + ["tinystories (3-4)", "historinhas (~5-10)"]
        md.append(f"| {r['modelo']} | " + " | ".join(
            f"{100 * (1 - r['perda'][c] / base['perda'][c]):.1f}%" for c in cols) + " |")
    (out / "perda_faixa.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nsalvo em {out / 'perda_faixa.md'}")


if __name__ == "__main__":
    main()
