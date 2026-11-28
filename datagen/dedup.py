#!/usr/bin/env python3
"""Junta uma ou mais pastas de dados e remove quase-duplicatas (MinHash + LSH).

Os geradores já removem duplicatas EXATAS dentro da própria pasta. Este script
remove as QUASE iguais (Jaccard >= --threshold em 5-gramas de palavras),
inclusive entre máquinas/modelos diferentes.

Uma pasta (mantém as etapas originais):
  python dedup.py --src /workspace/data/tiny --dst /workspace/data/tiny_dedup --export-txt

Várias máquinas, intercaladas, com novas etapas globais:
  python dedup.py --src tiny_runpod tiny_note tiny_pc --dst tiny_final \\
      --restage 250,500,1000,2000,2500,3000 --export-txt

Com --restage, os textos das fontes são intercalados (um de cada por vez), então
cada etapa recebe uma mistura de todos os modelos. Sem --restage e com várias
fontes, cada uma vai para <dst>/<nome_da_fonte>/stage_...

--export-txt também grava um .txt por etapa (textos separados por <|endoftext|>).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

from datasketch import LeanMinHash, MinHash, MinHashLSH

WORD_RE = re.compile(r"\w+", re.U)
EOT = "<|endoftext|>"
_NUM_PERM = 128
_NGRAM = 5


def fmt_mb(mb: float) -> str:
    return f"{mb / 1000:g}GB" if mb >= 1000 else f"{mb:g}MB"


def _init(num_perm, ngram):
    global _NUM_PERM, _NGRAM
    _NUM_PERM, _NGRAM = num_perm, ngram


def _minhash(item):
    rel, line = item
    try:
        text = json.loads(line).get("text") or ""
    except json.JSONDecodeError:
        return rel, line, None, 0
    w = WORD_RE.findall(text.lower())
    if not w:
        return rel, line, None, 0
    sh = {" ".join(w[i:i + _NGRAM]) for i in range(max(1, len(w) - _NGRAM + 1))}
    m = MinHash(num_perm=_NUM_PERM)
    m.update_batch([s.encode("utf-8") for s in sh])
    return rel, line, LeanMinHash(m), len(text.encode("utf-8"))


def _iter_source(src: Path, prefix: str):
    for p in sorted(src.glob("stage_*/part-*.jsonl")):
        rel = str(Path(prefix) / p.relative_to(src)) if prefix else str(p.relative_to(src))
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield rel, line


def iter_lines(srcs: list[Path]):
    """Intercala as fontes, uma linha de cada por vez."""
    multi = len(srcs) > 1
    its = [_iter_source(s, s.name if multi else "") for s in srcs]
    while its:
        alive = []
        for it in its:
            item = next(it, None)
            if item is not None:
                yield item
                alive.append(it)
        its = alive


class Restager:
    def __init__(self, dst: Path, stages_mb: list[float], shard_mb: int = 64):
        self.dst, self.stages = dst, sorted(stages_mb)
        self.limits = [int(s * 1e6) for s in self.stages]
        self.shard = shard_mb * 1_000_000
        self.total = 0
        self.fh = None
        self.cur = None
        self.fh_bytes = 0
        self.n_part = 0

    def stage_name(self, i):
        lo = 0 if i == 0 else self.stages[i - 1]
        return f"stage_{i + 1:02d}_{fmt_mb(lo)}-{fmt_mb(self.stages[i])}"

    def target(self) -> str | None:
        for i, lim in enumerate(self.limits):
            if self.total < lim:
                if self.fh is None or self.cur != i or self.fh_bytes >= self.shard:
                    if self.fh:
                        self.fh.close()
                    self.n_part = 0 if self.cur != i else self.n_part + 1
                    self.cur = i
                    d = self.dst / self.stage_name(i)
                    d.mkdir(parents=True, exist_ok=True)
                    self.fh = open(d / f"part-{self.n_part:05d}.jsonl", "w", encoding="utf-8")
                    self.fh_bytes = 0
                return self.stage_name(i)
        return None

    def write(self, line: str, nbytes: int):
        self.fh.write(line)
        self.fh_bytes += len(line.encode("utf-8"))
        self.total += nbytes

    def close(self):
        if self.fh:
            self.fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, nargs="+", help="Uma ou mais pastas com stage_*/part-*.jsonl")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--restage", default=None, help="Novas etapas cumulativas em MB, ex.: 250,500,1000")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--ngram", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--export-txt", action="store_true")
    args = ap.parse_args()

    srcs = [Path(s) for s in args.src]
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    lsh = MinHashLSH(threshold=args.threshold, num_perm=args.num_perm)
    restager = Restager(dst, [float(x) for x in args.restage.split(",")]) if args.restage else None
    handles, txt_handles = {}, {}
    kept = dropped = bad = 0
    por_fonte: dict[str, list[int]] = {}
    t0 = time.time()

    with Pool(args.workers, initializer=_init, initargs=(args.num_perm, args.ngram)) as pool:
        for i, (rel, line, lm, nbytes) in enumerate(pool.imap(_minhash, iter_lines(srcs), chunksize=256)):
            fonte = Path(rel).parts[0] if len(srcs) > 1 else srcs[0].name
            cont = por_fonte.setdefault(fonte, [0, 0])
            if lm is None:
                bad += 1
                continue
            if lsh.query(lm):
                dropped += 1
                cont[1] += 1
                continue
            if restager:
                stage = restager.target()
                if stage is None:
                    print("[info] última etapa cheia; o restante foi ignorado", flush=True)
                    break
                restager.write(line, nbytes)
            else:
                stage = str(Path(rel).parent)
                if rel not in handles:
                    out_p = dst / rel
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    handles[rel] = open(out_p, "w", encoding="utf-8")
                handles[rel].write(line)
            lsh.insert(str(i), lm, check_duplication=False)
            kept += 1
            cont[0] += 1
            if args.export_txt:
                if stage not in txt_handles:
                    txt_p = dst / f"{stage.replace('/', '__')}.txt"
                    txt_handles[stage] = open(txt_p, "w", encoding="utf-8")
                txt_handles[stage].write(json.loads(line)["text"].strip() + f"\n{EOT}\n")
            if (i + 1) % 50_000 == 0:
                print(f"{i + 1:,} lidos | mantidos {kept:,} | quase-duplicatas {dropped:,} | "
                      f"{(i + 1) / (time.time() - t0):,.0f} docs/s", flush=True)

    for h in list(handles.values()) + list(txt_handles.values()):
        h.close()
    if restager:
        restager.close()
        print(f"Texto total mantido: {restager.total / 1e6:,.1f} MB")
    total = kept + dropped
    print(f"FIM: {total:,} docs | mantidos {kept:,} | removidos {dropped:,} "
          f"({100 * dropped / max(total, 1):.1f}%) | inválidos {bad}")
    for f, (k, d) in por_fonte.items():
        print(f"  {f}: mantidos {k:,} | quase-duplicatas {d:,} ({100 * d / max(k + d, 1):.1f}%)")


if __name__ == "__main__":
    main()
