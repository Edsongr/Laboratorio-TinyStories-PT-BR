#!/usr/bin/env python3
"""Codifica o corpus em arquivos binários de tokens (uint16) para o pré-treino.

- Tira do treino os textos separados para o SFT (01_split_sft.py).
- Separa 0,5% de cada fonte para validação, por hash do id (o mesmo para
  qualquer tokenizador), em um arquivo por grupo: val_gerados.bin,
  val_historinhas.bin, val_tinystories.bin. Também codifica a validação oficial
  do TinyStories-pt-BR (val_tinystories_oficial.bin).
- Para cada validação, grava um índice (val_<grupo>.idx.jsonl) com id, tipo,
  público e a posição de cada documento: dá para medir a perda por faixa etária.
- O train.bin sai em ordem aleatória de documentos (embaralhamento em baldes,
  sem carregar o corpus inteiro na memória). Assim qualquer prefixo é uma amostra
  do corpus todo, e o experimento de quantidade de dados é só limitar os tokens
  no 05_pretrain.py (--max-tokens).

Cada documento termina com <|endoftext|>.

Uso:
  python treino/04_encode.py --tokenizer dataset_lab/data/treino/tokenizers/bpe_8k

Saída: dataset_lab/data/treino/tokens/<tokenizador>/
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from common import (EOT, EXT_VALIDATION, SOURCES, WORK, is_val, iter_corpus, load_excluded_ids, rel_path,
                    resolve_tokenizer, unit_hash, write_json)

DTYPE = np.uint16


class ValWriter:
    def __init__(self, path: Path):
        self.bin = open(path.with_suffix(".bin"), "wb")
        self.idx = open(path.with_suffix(".idx.jsonl"), "w", encoding="utf-8")
        self.pos = 0
        self.docs = 0

    def write(self, ids: np.ndarray, rec: dict, src: str):
        m = rec.get("meta", {})
        self.idx.write(json.dumps({"id": rec.get("id"), "source": src, "type": rec.get("type"),
                                   "publico": m.get("publico"), "start": self.pos, "len": int(ids.size)},
                                  ensure_ascii=False) + "\n")
        self.bin.write(ids.tobytes())
        self.pos += int(ids.size)
        self.docs += 1

    def close(self):
        self.bin.close()
        self.idx.close()


def encode_batch(tok: Tokenizer, texts: list[str], eot: int) -> list[np.ndarray]:
    return [np.array(e.ids + [eot], dtype=DTYPE) for e in tok.encode_batch(texts, add_special_tokens=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=str(WORK / "tokenizers" / "bpe_8k"))
    ap.add_argument("--out", default=None, help="Padrão: dataset_lab/data/treino/tokens/<tokenizador>")
    ap.add_argument("--buckets", type=int, default=64, help="Baldes do embaralhamento (mais = menos memória)")
    ap.add_argument("--batch", type=int, default=4096, help="Documentos por chamada ao tokenizador")
    ap.add_argument("--limit-docs", type=int, default=0, help="Só para teste: para depois de N documentos")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok_dir = resolve_tokenizer(args.tokenizer)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    assert tok.get_vocab_size() <= np.iinfo(DTYPE).max + 1
    eot = tok.token_to_id(EOT)
    out = Path(args.out) if args.out else WORK / "tokens" / tok_dir.name
    tmp = out / "_baldes"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    excluded = load_excluded_ids()
    print(f"tokenizador {tok_dir.name} (vocab {tok.get_vocab_size()}); {len(excluded):,} ids de SFT excluídos",
          flush=True)

    bucket_fh = [open(tmp / f"b{i:03d}.bin", "wb") for i in range(args.buckets)]
    bucket_lens = [array("I") for _ in range(args.buckets)]
    vals = {g: ValWriter(out / f"val_{g}") for g in sorted(set(SOURCES.values()))}
    stats = defaultdict(lambda: defaultdict(int))
    t0, n_docs, skipped_sft = time.time(), 0, 0

    def flush(batch):
        encs = encode_batch(tok, [r["text"] for _, r, _ in batch], eot)
        for (src, rec, split), ids in zip(batch, encs):
            g = SOURCES[src]
            s = stats[f"{split}_{g}"]
            s["docs"] += 1
            s["tokens"] += int(ids.size)
            s["bytes"] += len(rec["text"].encode())
            if split == "val":
                vals[g].write(ids, rec, src)
            else:
                b = int(unit_hash(rec["id"], f"bucket{args.seed}") * args.buckets)
                bucket_fh[b].write(ids.tobytes())
                bucket_lens[b].append(int(ids.size))

    batch = []
    for src, rec in iter_corpus():
        if rec["id"] in excluded:
            skipped_sft += 1
            continue
        batch.append((src, rec, "val" if is_val(rec["id"]) else "train"))
        n_docs += 1
        if len(batch) >= args.batch:
            flush(batch)
            batch = []
            if n_docs % (args.batch * 50) == 0:
                tk = sum(v["tokens"] for v in stats.values())
                print(f"  {n_docs:,} docs | {tk / 1e6:,.1f}M tokens | {n_docs / (time.time() - t0):,.0f} docs/s",
                      flush=True)
        if args.limit_docs and n_docs >= args.limit_docs:
            break
    if batch:
        flush(batch)
    for fh in bucket_fh:
        fh.close()

    # validação oficial do TinyStories-pt-BR (nunca usada no treino)
    vo = ValWriter(out / "val_tinystories_oficial")
    for p in sorted(EXT_VALIDATION.glob("*.jsonl")) if not args.limit_docs else []:
        with open(p, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for i in range(0, len(rows), args.batch):
            chunk = rows[i:i + args.batch]
            for rec, ids in zip(chunk, encode_batch(tok, [r["text"] for r in chunk], eot)):
                vo.write(ids, rec, "ext_tinystories_ptbr/validation")
                stats["val_tinystories_oficial"]["docs"] += 1
                stats["val_tinystories_oficial"]["tokens"] += int(ids.size)
                stats["val_tinystories_oficial"]["bytes"] += len(rec["text"].encode())
    vo.close()
    for v in vals.values():
        v.close()

    # junta os baldes, embaralhando os documentos dentro de cada um
    print("embaralhando e gravando train.bin ...", flush=True)
    rng = np.random.default_rng(args.seed)
    total = 0
    with open(out / "train.bin", "wb") as fout:
        for b in range(args.buckets):
            data = np.fromfile(tmp / f"b{b:03d}.bin", dtype=DTYPE)
            lens = np.frombuffer(bucket_lens[b], dtype=np.uint32).astype(np.int64)
            if not lens.size:
                continue
            starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
            for j in rng.permutation(lens.size):
                fout.write(data[starts[j]:starts[j] + lens[j]].tobytes())
            total += int(lens.sum())
    shutil.rmtree(tmp)

    train_tokens = sum(v["tokens"] for k, v in stats.items() if k.startswith("train_"))
    assert total == train_tokens, (total, train_tokens)
    meta = {
        "tokenizer": rel_path(tok_dir), "vocab_size": tok.get_vocab_size(), "dtype": "uint16", "eot_id": eot,
        "train_tokens": train_tokens, "sft_excluidos": skipped_sft, "seed": args.seed,
        "segundos": round(time.time() - t0, 1),
        "por_split": {k: dict(v) | {"bytes_por_token": round(v["bytes"] / max(1, v["tokens"]), 3)}
                      for k, v in sorted(stats.items())},
    }
    write_json(out / "meta.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
