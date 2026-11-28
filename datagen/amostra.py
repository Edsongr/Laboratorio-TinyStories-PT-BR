#!/usr/bin/env python3
"""Mostra N textos aleatórios de um dataset (para conferir a qualidade).

  python amostra.py /workspace/data/tiny -n 3
  python amostra.py /workspace/data/music -n 3 --tipo letra
  python amostra.py /workspace/data/tiny --rejeitados   # amostra do que o filtro descartou
"""
import argparse
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("-n", type=int, default=3)
ap.add_argument("--tipo", default=None)
ap.add_argument("--rejeitados", action="store_true")
ap.add_argument("--prompt", action="store_true", help="Mostra também o prompt usado")
a = ap.parse_args()

d = Path(a.dir)
files = [d / "rejeitados_amostra.jsonl"] if a.rejeitados else sorted(d.glob("stage_*/part-*.jsonl"))[-3:]
recs = []
for p in files:
    if p.exists():
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if a.tipo is None or r.get("type") == a.tipo:
                recs.append(r)
for r in random.sample(recs, k=min(a.n, len(recs))):
    print("=" * 80)
    if a.rejeitados:
        print(f"[REJEITADO: {r['reason']}] [{r['type']}]\n{r['raw']}")
    else:
        print(f"[{r['type']}] {json.dumps(r.get('meta', {}), ensure_ascii=False)}")
        if a.prompt:
            print("--- prompt ---\n" + r.get("prompt", "") + "\n--- texto ---")
        print(r["text"])
