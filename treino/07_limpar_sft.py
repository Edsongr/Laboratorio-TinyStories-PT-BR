#!/usr/bin/env python3
"""Limpa os travessões duplicados ("— —") dos textos do SFT.

Cerca de 9% dos textos gerados têm falas começando com dois ou mais travessões
("— — Oi!", "——Oi!", "— —“Oi!”"). Os modelos aprendem e repetem esse defeito.
Este script corrige só o campo "text" e mantém a mesma ordem e os mesmos ids,
para que as rodadas com dados limpos sejam comparáveis às originais.

Correções:
  início de fala com 2+ travessões   "— — Oi"  -> "— Oi"
  fala com aspas depois dos traços  "— —“Oi”" -> "“Oi”"
  linha só com travessões           "— —"     -> (linha removida)
  traços repetidos no meio da linha "x — — y" -> "x — y"

Uso:
  python treino/07_limpar_sft.py
  python treino/06_sft.py --init runs/estudo3ep_33M/final.pt --sft-dir dataset_lab/data/treino/sft_limpo ...

Saída: dataset_lab/data/treino/sft_limpo/ (train.jsonl, eval.jsonl, stats.json)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from common import WORK, write_json

INICIO = re.compile(r"(?m)^—(?:[ \t]*—)+[ \t]*(.*)$")
MEIO = re.compile(r"(?<=\S)[ \t]*—(?:[ \t]*—)+[ \t]*")
LINHAS_VAZIAS = re.compile(r"\n{3,}")
ASPAS = ("“", '"', "«")


def limpar(text: str, cont: Counter) -> str:
    def inicio(m: re.Match) -> str:
        resto = m.group(1)
        if not resto.strip():
            cont["linha_so_travessoes"] += 1
            return ""
        if resto.startswith(ASPAS):
            cont["fala_com_aspas"] += 1
            return resto
        cont["inicio_de_fala"] += 1
        return "— " + resto

    text = INICIO.sub(inicio, text)
    text, n = MEIO.subn(" — ", text)
    cont["meio_de_linha"] += n
    return LINHAS_VAZIAS.sub("\n\n", text).strip("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(WORK / "sft"))
    ap.add_argument("--out", default=str(WORK / "sft_limpo"))
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stats = {}
    for name in ["train", "eval"]:
        cont, docs, alterados, exemplos = Counter(), 0, 0, []
        with open(src / f"{name}.jsonl", encoding="utf-8") as fin, \
                open(out / f"{name}.jsonl", "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                novo = limpar(rec["text"], cont)
                docs += 1
                if novo != rec["text"]:
                    alterados += 1
                    if len(exemplos) < 3:
                        i = next(i for i, (a, b) in enumerate(zip(rec["text"], novo)) if a != b)
                        exemplos.append({"antes": rec["text"][max(0, i - 30):i + 40],
                                         "depois": novo[max(0, i - 30):i + 40]})
                    rec["text"] = novo
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        restantes = sum(1 for line in open(out / f"{name}.jsonl", encoding="utf-8") if "— —" in line or "——" in line)
        stats[name] = {"docs": docs, "docs_alterados": alterados, "correcoes": dict(cont),
                       "docs_ainda_com_traco_duplo": restantes, "exemplos": exemplos}
        print(f"{name}: {alterados:,} de {docs:,} textos alterados ({100 * alterados / docs:.1f}%) | "
              f"{dict(cont)} | restantes com traço duplo: {restantes}")

    for extra in ["excluir_do_pretreino.txt"]:
        if (src / extra).exists():
            shutil.copy2(src / extra, out / extra)
    write_json(out / "stats.json", stats)
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
