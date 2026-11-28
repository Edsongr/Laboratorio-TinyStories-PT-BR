#!/usr/bin/env python3
"""Treina tokenizador(es) BPE em nível de byte (biblioteca `tokenizers` da Hugging Face).

Como no TinyStories, um vocabulário pequeno é essencial: a camada de embedding
custa vocab x dim parâmetros. Com 32 mil tokens e dim 64, ela sozinha teria 2M de
parâmetros, o dobro do modelo de "1M". O padrão aqui é 8.192 tokens.

A amostra de treino do tokenizador é equilibrada entre os três grupos (gerados,
historinhas, tinystories) e não usa textos de validação nem de SFT.

Uso:
  python treino/02_train_tokenizer.py                          # bpe_8k
  python treino/02_train_tokenizer.py --vocab-sizes 4096,8192,16384

Saída: dataset_lab/data/treino/tokenizers/bpe_<N>k/{tokenizer.json, stats.json}
"""
from __future__ import annotations

import argparse
import random
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from common import (SOURCES, SPECIAL_TOKENS, WORK, is_val, iter_corpus, load_excluded_ids, unit_hash,
                    write_json)


def tok_name(vocab: int) -> str:
    return f"bpe_{vocab // 1024}k" if vocab % 1024 == 0 else f"bpe_{vocab}"


def collect_sample(sample_mb: float, excluded: set[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Amostra equilibrada (mesmos MB por grupo) + uma pequena amostra para estatísticas."""
    # tamanho aproximado de cada grupo no corpus_3gb (MB), para calcular a fração
    group_mb = {"gerados": 1005.6, "historinhas": 1000.0, "tinystories": 995.7}
    per_group = sample_mb / len(group_mb)
    frac = {g: min(1.0, per_group / mb) for g, mb in group_mb.items()}
    texts, probe = [], defaultdict(list)
    got = defaultdict(int)
    for src, rec in iter_corpus():
        rid = rec["id"]
        if is_val(rid):
            if len(probe[SOURCES[src]]) < 2000:
                probe[SOURCES[src]].append(rec["text"])  # estatísticas em texto nunca visto
            continue
        if rid in excluded:
            continue
        g = SOURCES[src]
        if unit_hash(rid, "tokenizer") < frac[g]:
            texts.append(rec["text"])
            got[g] += len(rec["text"].encode())
    print("amostra (MB):", {g: round(b / 1e6, 1) for g, b in got.items()}, flush=True)
    random.Random(0).shuffle(texts)
    return texts, probe


def train_one(vocab: int, texts: list[str], min_freq: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, min_frequency=min_freq, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    return tok


def probe_stats(tok: Tokenizer, probe: dict[str, list[str]]) -> dict:
    out = {}
    for g, texts in probe.items():
        enc = tok.encode_batch(texts, add_special_tokens=False)
        lens = [len(e.ids) + 1 for e in enc]  # +1 do <|endoftext|>
        words = sum(len(t.split()) for t in texts)
        out[g] = {
            "docs": len(texts),
            "tokens_por_palavra": round(sum(lens) / words, 3),
            "bytes_por_token": round(sum(len(t.encode()) for t in texts) / sum(lens), 3),
            "tokens_por_doc_mediana": int(st.median(lens)),
            "tokens_por_doc_p95": int(sorted(lens)[int(0.95 * len(lens))]),
            "docs_acima_512": round(sum(n > 512 for n in lens) / len(lens), 4),
            "docs_acima_1024": round(sum(n > 1024 for n in lens) / len(lens), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab-sizes", default="8192", help="Um ou mais tamanhos, separados por vírgula")
    ap.add_argument("--sample-mb", type=float, default=300, help="Texto usado para treinar o BPE")
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--out", default=str(WORK / "tokenizers"))
    args = ap.parse_args()

    t0 = time.time()
    texts, probe = collect_sample(args.sample_mb, load_excluded_ids())
    print(f"{len(texts):,} textos na amostra ({time.time() - t0:.0f}s)", flush=True)

    for vocab in [int(v) for v in args.vocab_sizes.split(",")]:
        name = tok_name(vocab)
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        t1 = time.time()
        tok = train_one(vocab, texts, args.min_frequency)
        for i, s in enumerate(SPECIAL_TOKENS):
            assert tok.token_to_id(s) == i, f"token especial {s} fora da posição {i}"
        tok.save(str(out / "tokenizer.json"))
        stats = {"nome": name, "vocab_size": tok.get_vocab_size(), "amostra_mb": args.sample_mb,
                 "textos_amostra": len(texts), "special_tokens": SPECIAL_TOKENS,
                 "validacao": probe_stats(tok, probe), "segundos": round(time.time() - t1, 1)}
        write_json(out / "stats.json", stats)
        print(f"\n[{name}] vocab={tok.get_vocab_size()} salvo em {out}")
        for g, s in stats["validacao"].items():
            print(f"  {g:12s} tok/palavra={s['tokens_por_palavra']:.2f}  mediana={s['tokens_por_doc_mediana']}"
                  f"  p95={s['tokens_por_doc_p95']}  >512={100 * s['docs_acima_512']:.1f}%"
                  f"  >1024={100 * s['docs_acima_1024']:.1f}%")
        sample = probe["gerados"][0][:200]
        print("  exemplo:", [tok.decode([i]) for i in tok.encode(sample).ids[:40]])


if __name__ == "__main__":
    main()
