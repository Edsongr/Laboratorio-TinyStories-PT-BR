#!/usr/bin/env python3
"""Separa o conjunto de SFT a partir dos dados gerados (que têm prompt e meta).

Os exemplos escolhidos saem do pré-treino (lista em excluir_do_pretreino.txt),
para que o SFT meça o aprendizado do formato pedido -> texto, e não a memória de
textos já vistos no pré-treino.

Sorteio determinístico por hash do id. A ordem do arquivo de treino também é a
do sorteio, então os primeiros N exemplos formam um subconjunto aleatório: dá para
treinar o SFT com 5 mil, 10 mil e 20 mil exemplos só com --max-examples.

Uso:
  python treino/01_split_sft.py                    # 20.000 treino + 2.000 avaliação
  python treino/01_split_sft.py --train 30000 --eval 2000

Saída em dataset_lab/data/treino/sft/:
  train.jsonl, eval.jsonl, excluir_do_pretreino.txt, stats.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import CORPUS, GENERATED, WORK, compact_prompt, is_val, iter_corpus, unit_hash, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=20_000)
    ap.add_argument("--eval", type=int, default=2_000)
    ap.add_argument("--seed", default="sft_v1")
    ap.add_argument("--out", default=str(WORK / "sft"))
    args = ap.parse_args()
    need = args.train + args.eval

    # passada 1: chave de sorteio de cada registro gerado (fora da validação do pré-treino)
    keys = []
    for src, rec in iter_corpus(GENERATED):
        if is_val(rec["id"]) or not rec.get("prompt"):
            continue
        keys.append((unit_hash(rec["id"], args.seed), rec["id"]))
    total = len(keys)
    keys.sort()
    order = {rid: i for i, (_, rid) in enumerate(keys[:need])}
    if len(order) < need:
        raise SystemExit(f"só há {len(order)} registros disponíveis para {need} pedidos")
    print(f"{total:,} registros gerados elegíveis; sorteando {need:,} ({100 * need / total:.2f}%)")

    # passada 2: grava na ordem do sorteio
    picked = [None] * need
    for src, rec in iter_corpus(GENERATED):
        i = order.get(rec["id"])
        if i is None:
            continue
        m = rec.get("meta", {})
        picked[i] = {
            "id": rec["id"], "source": src, "type": rec.get("type"), "publico": m.get("publico"),
            "prompt": compact_prompt(rec), "prompt_original": rec["prompt"], "text": rec["text"],
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ev, tr = picked[:args.eval], picked[args.eval:]
    stats = {"corpus": str(CORPUS), "seed": args.seed, "elegiveis": total}
    for name, rows in (("eval", ev), ("train", tr)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {
            "exemplos": len(rows),
            "texto_mb": round(sum(len(r["text"].encode()) for r in rows) / 1e6, 2),
            "tipo": dict(Counter(r["type"] for r in rows)),
            "publico": dict(Counter(r["publico"] for r in rows)),
        }
    (out / "excluir_do_pretreino.txt").write_text("\n".join(r["id"] for r in picked) + "\n", encoding="utf-8")
    write_json(out / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
