#!/usr/bin/env python3
"""Os modelos decoram? Sobreposição dos textos gerados com os dados de treino.

Para cada texto da bateria (08_testes.py), procura no pré-treino (train.bin, o que
os modelos realmente viram) e nos textos do SFT trechos idênticos de n tokens
(n = 12, 24 e 48; um token tem ~0,8 palavra). Mede:

  % n-gramas no treino  quanto do texto aparece igual em algum lugar do treino
  maior trecho          o maior pedaço contínuo do texto que existe igual no treino
  textos com trecho >= 48 / >= 96 tokens

Controle: os textos de referência (escritos pelo gerador para os mesmos pedidos,
nunca vistos no treino) passam pela mesma medida. Eles mostram quanta sobreposição
é natural em textos do mesmo estilo; um modelo que decora fica muito acima disso.

Busca exata por hash de 64 bits dos n-gramas de tokens (colisão desprezível).

Uso:
  python treino/12_memorizacao.py --bateria testes/sft_limpo_final
Saída: testes/memorizacao_<nome da bateria>/memorizacao.md e .json
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "dataset_lab" / "data" / "treino" / "tokens" / "bpe_8k"
SFT = ROOT / "dataset_lab" / "data" / "treino" / "sft_limpo"
NS = [12, 24, 48]
BASE = np.uint64(1000003)


def hashes(a: np.ndarray, n: int) -> np.ndarray:
    """Hash polinomial (mod 2^64) de cada janela de n tokens."""
    a = a.astype(np.uint64)
    m = len(a) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(n):
            h = h * BASE + a[i:i + m] + np.uint64(1)
    return h


def varrer(fonte, alvo: np.ndarray, n: int, bloco: int = 20_000_000) -> np.ndarray:
    """Quais hashes de `alvo` (ordenado, único) aparecem na fonte (memmap ou lista de arrays)."""
    achados = np.zeros(len(alvo), dtype=bool)
    partes = [fonte] if isinstance(fonte, np.ndarray) else fonte
    for arr in partes:
        for ini in range(0, len(arr), bloco):
            pedaco = np.asarray(arr[ini:min(len(arr), ini + bloco + n - 1)])
            h = hashes(pedaco, n)
            pos = np.searchsorted(alvo, h)
            pos[pos == len(alvo)] = 0
            achados[pos[alvo[pos] == h]] = True
    return achados


def maior_sequencia(b: np.ndarray) -> int:
    melhor = atual = 0
    for v in b:
        atual = atual + 1 if v else 0
        melhor = max(melhor, atual)
    return melhor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bateria", default="testes/sft_limpo_final")
    args = ap.parse_args()
    pasta = ROOT / args.bateria
    tok_dir = ROOT / json.loads((TOK / "meta.json").read_text())["tokenizer"]
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))

    # textos: modelos + referência
    textos = []
    refs = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(SFT / "eval.jsonl", encoding="utf-8")}
    vistos = set()
    for p in sorted(pasta.glob("*.jsonl")):
        if p.name.startswith("notas_"):
            continue
        for l in map(json.loads, open(p, encoding="utf-8")):
            textos.append({"grupo": l["modelo"], "caso": l["caso"], "amostra": l["amostra"], "texto": l["texto"]})
            if l["caso"] not in vistos and l.get("id") in refs:
                vistos.add(l["caso"])
                textos.append({"grupo": "referência", "caso": l["caso"], "amostra": 0, "texto": refs[l["id"]]})
    ids = [np.array(e.ids, dtype=np.uint16) for e in tok.encode_batch([t["texto"] for t in textos],
                                                                         add_special_tokens=False)]
    print(f"{len(textos)} textos, {sum(map(len, ids)):,} tokens", flush=True)

    train = np.memmap(TOK / "train.bin", dtype=np.uint16, mode="r")
    sft_ids = [np.array(e.ids, dtype=np.uint16) for e in tok.encode_batch(
        [json.loads(l)["text"] for l in open(SFT / "train.jsonl", encoding="utf-8")], add_special_tokens=False)]
    print(f"pré-treino {len(train):,} tokens | SFT {len(sft_ids):,} textos, {sum(map(len, sft_ids)):,} tokens",
          flush=True)

    res = {f: {n: [] for n in NS} for f in ("pre", "sft")}
    for n in NS:
        hs = [hashes(a, n) for a in ids]
        alvo = np.unique(np.concatenate(hs))
        for fonte_nome, fonte in (("pre", train), ("sft", sft_ids)):
            t0 = time.time()
            achados = varrer(fonte, alvo, n)
            for h in hs:
                b = achados[np.searchsorted(alvo, h)] if len(h) else np.zeros(0, bool)
                res[fonte_nome][n].append(b)
            print(f"n={n} {fonte_nome}: {achados.mean():.2%} dos n-gramas distintos encontrados "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # agregação por grupo
    grupos = defaultdict(list)
    for i, t in enumerate(textos):
        grupos[t["grupo"]].append(i)
    ordem = sorted(grupos, key=lambda g: (g == "referência", float(g.rstrip("M")) if g.endswith("M") else 0))
    n0 = NS[0]
    saida = {}
    exemplos = {}
    for g in ordem:
        r = {}
        for f in ("pre", "sft"):
            for n in NS:
                fr = [b.mean() for i in grupos[g] if len(b := res[f][n][i])]
                r[f"{f}_frac_{n}"] = float(np.mean(fr))
            spans = []
            for i in grupos[g]:
                b = res[f][n0][i]
                k = maior_sequencia(b)
                spans.append(k + n0 - 1 if k else 0)
            r[f"{f}_maior_media"] = float(np.mean(spans))
            r[f"{f}_maior_max"] = int(max(spans))
            r[f"{f}_textos_48"] = int(sum(s >= 48 for s in spans))
            r[f"{f}_textos_96"] = int(sum(s >= 96 for s in spans))
            # trecho mais longo do grupo, para inspeção
            i = grupos[g][int(np.argmax(spans))]
            b = res[f][n0][i]
            melhor, atual, fim = 0, 0, 0
            for j, v in enumerate(b):
                atual = atual + 1 if v else 0
                if atual > melhor:
                    melhor, fim = atual, j
            if melhor:
                ini = fim - melhor + 1
                exemplos[(g, f)] = tok.decode(ids[i][ini:fim + n0].tolist())
        r["textos"] = len(grupos[g])
        saida[g] = r

    out = ROOT / "testes" / f"memorizacao_{pasta.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "memorizacao.json").write_text(json.dumps({"ns": NS, "grupos": saida,
                                                      "exemplos": {f"{g}|{f}": t for (g, f), t in exemplos.items()}},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    pc = lambda v: f"{100 * v:.1f}%"
    md = [f"# Os modelos decoram? Bateria {pasta.name}\n",
          "Trechos dos textos gerados que aparecem idênticos no treino. Tokens: ~0,8 palavra cada. "
          "A referência (texto do gerador, nunca visto no treino) é o controle: mostra a sobreposição natural "
          "de textos no mesmo estilo.\n"]
    for f, titulo in (("pre", "Pré-treino (train.bin, 676 M tokens)"), ("sft", "SFT (30 mil textos)")):
        md += [f"\n## {titulo}\n",
               "| grupo | textos | " + " | ".join(f"% {n}-gramas no treino" for n in NS) +
               " | maior trecho (média) | maior trecho (máx.) | textos com trecho ≥ 48 | ≥ 96 |",
               "|---|---|" + "---|" * (len(NS) + 4)]
        for g in ordem:
            r = saida[g]
            md.append(f"| {g} | {r['textos']} | " + " | ".join(pc(r[f'{f}_frac_{n}']) for n in NS) +
                      f" | {r[f'{f}_maior_media']:.0f} | {r[f'{f}_maior_max']} | {r[f'{f}_textos_48']} | "
                      f"{r[f'{f}_textos_96']} |")
        md.append("\n### Maior trecho idêntico de cada grupo\n")
        for g in ordem:
            if (g, f) in exemplos:
                md.append(f"- **{g}** ({saida[g][f'{f}_maior_max']} tokens): “{exemplos[(g, f)].strip()}”")
    (out / "memorizacao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nsalvo em {out / 'memorizacao.md'}")


if __name__ == "__main__":
    main()
