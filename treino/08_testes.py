#!/usr/bin/env python3
"""Bateria de testes dos modelos (SFT ou pré-treino), com pedidos fixos.

Para cada checkpoint, gera textos para o mesmo conjunto de pedidos e mede,
automaticamente, a aderência ao pedido e defeitos conhecidos:

  palavras      % das palavras pedidas que aparecem (aceita flexão: "sair" -> "saiu")
  personagens   % dos nomes próprios pedidos que aparecem
  terminou      % dos textos que terminaram com <|endoftext|> (não foram cortados)
  traco_duplo   textos com "— —" / "——"
  rep3          % de trigramas de palavras repetidos (repetição/loop)
  palavras_txt  tamanho médio do texto em palavras

Os pedidos vêm do eval.jsonl do SFT (nunca vistos no treino), estratificados por
tipo x público. O mesmo --seed gera a mesma amostragem para todos os modelos.

Uso:
  python treino/08_testes.py runs/sft_limpo_estudo3ep_*_30k/final.pt --nome sft_limpo
  python treino/08_testes.py runs/estudo3ep_*/final.pt --modo livre --nome pretreino

Saída: testes/<nome>/<modelo>.jsonl (todas as gerações) e testes/<nome>/resumo.md
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from common import EOT, ROOT, WORK, resolve_tokenizer, sft_prefix
from model import load_checkpoint

LIVRE = ["Era uma vez", "Era uma vez um menino chamado", "Num dia de chuva, a gatinha",
         "Lá no fundo do mar, um peixinho", "Há muito tempo, no Brasil,", "A professora entrou na sala e disse:",
         "— Mãe, posso ir brincar lá fora?", "O dragão olhou para a pequena aldeia e"]
ORDEM_PUBLICO = ["3 a 5", "6 a 8", "9 a 11", "12 a 14"]
TRACO = re.compile(r"—[ \t]*—")
NOME = re.compile(r"\b[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõçà]+(?:[- ][A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõçà]+)*")
NAO_NOMES = {"Um", "Uma", "O", "A", "Os", "As", "Seu", "Sua", "Dona", "Senhor", "Senhora", "Tio", "Tia", "Vovó", "Vovô"}


def campos(prompt: str) -> dict[str, str]:
    out = {}
    for line in prompt.splitlines():
        k, _, v = line.partition(":")
        out[k.strip().lower()] = v.strip()
    return out


def radical(w: str) -> str:
    w = w.lower()
    if len(w) > 3 and w.endswith(("ar", "er", "ir", "or")):
        return w[:max(3, len(w) - 2)]
    return w[:max(3, len(w) - 1)] if len(w) >= 4 else w


def pedidos(eval_path: Path, por_grupo: int) -> list[dict]:
    grupos = defaultdict(list)
    for line in open(eval_path, encoding="utf-8"):
        r = json.loads(line)
        grupos[(r["type"], r["publico"])].append(r)
    chave = lambda k: (k[0], next((i for i, p in enumerate(ORDEM_PUBLICO) if p in (k[1] or "")), 9))
    sel = []
    for k in sorted(grupos, key=chave):
        sel += grupos[k][:por_grupo]
    return sel


def checar(texto: str, prompt: str | None) -> dict:
    ws = re.findall(r"\w+", texto.lower())
    tri = list(zip(ws, ws[1:], ws[2:]))
    m = {"palavras_txt": len(ws), "traco_duplo": bool(TRACO.search(texto)),
         "rep3": round(1 - len(set(tri)) / len(tri), 3) if tri else 0.0}
    if prompt:
        c = campos(prompt)
        pal = [p.strip() for p in (c.get("palavras") or c.get("palavra") or "").split(",") if p.strip()]
        if pal:
            achou = [p for p in pal if re.search(r"\b" + re.escape(radical(p)), texto.lower())]
            m["palavras"] = round(len(achou) / len(pal), 3)
        nomes = [n for n in NOME.findall(c.get("personagens", "")) if n not in NAO_NOMES]
        if nomes:
            m["personagens"] = round(sum(n.lower() in texto.lower() for n in nomes) / len(nomes), 3)
    return m


@torch.no_grad()
def gerar(model, tok, prefixo: str, n: int, max_new: int, temp: float, top_k: int, eot: int, device):
    ids = tok.encode(prefixo, add_special_tokens=False).ids
    x = torch.tensor([ids] * n, device=device)
    max_new = min(max_new, model.cfg.block_size - len(ids))
    y = model.generate(x, max_new, temp, top_k, stop_id=None)
    saida = []
    for row in y[:, len(ids):].tolist():
        fim = eot in row
        row = row[:row.index(eot)] if fim else row
        saida.append((tok.decode(row, skip_special_tokens=True), fim))
    return saida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--nome", required=True, help="Nome da bateria (pasta em testes/)")
    ap.add_argument("--modo", choices=["pedido", "livre"], default="pedido",
                    help="pedido = modelos com SFT; livre = continuação de texto (pré-treino)")
    ap.add_argument("--eval", default=str(WORK / "sft_limpo" / "eval.jsonl"))
    ap.add_argument("--por-grupo", type=int, default=5, help="Pedidos por tipo x público (7 grupos)")
    ap.add_argument("-n", type=int, default=3, help="Amostras por pedido")
    ap.add_argument("--max-new", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--exemplos", type=int, default=2, help="Textos de exemplo por modelo no resumo")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    out = ROOT / "testes" / args.nome
    out.mkdir(parents=True, exist_ok=True)
    casos = pedidos(Path(args.eval), args.por_grupo) if args.modo == "pedido" else [{"prompt": p} for p in LIVRE]
    print(f"{len(casos)} pedidos x {args.n} amostras x {len(args.checkpoints)} modelos ({device})", flush=True)

    resumo = []
    for ck_path in args.checkpoints:
        model, ck = load_checkpoint(ck_path, device)
        model.eval()
        tok = Tokenizer.from_file(str(resolve_tokenizer(ck["tokenizer"]) / "tokenizer.json"))
        eot = tok.token_to_id(EOT)
        nome = Path(ck_path).parent.name
        t0, linhas = time.time(), []
        for i, caso in enumerate(casos):
            torch.manual_seed(args.seed + i)
            prefixo = sft_prefix(caso["prompt"]) if args.modo == "pedido" else caso["prompt"]
            with ctx:
                amostras = gerar(model, tok, prefixo, args.n, args.max_new, args.temperature, args.top_k, eot,
                                 device)
            for j, (txt, fim) in enumerate(amostras):
                if args.modo == "livre":
                    txt = caso["prompt"] + txt
                linhas.append({"modelo": ck["config"]["name"], "checkpoint": ck_path, "caso": i, "amostra": j,
                               "id": caso.get("id"), "type": caso.get("type"), "publico": caso.get("publico"),
                               "prompt": caso["prompt"], "texto": txt, "terminou": fim,
                               **checar(txt, caso["prompt"] if args.modo == "pedido" else None)})
        with open(out / f"{nome}.jsonl", "w", encoding="utf-8") as f:
            for l in linhas:
                f.write(json.dumps(l, ensure_ascii=False) + "\n")

        media = lambda k: (sum(l[k] for l in linhas if k in l) / max(1, sum(k in l for l in linhas)))
        log = Path(ck_path).parent / "log.jsonl"
        ev = [json.loads(l) for l in open(log)] if log.exists() else []
        ultima = ev[-1].get("eval_loss") if ev and "eval_loss" in ev[-1] else (
            ev[-1].get("val", {}).get("gerados") if ev else None)
        r = {"execucao": nome, "modelo": ck["config"]["name"], "params": model.num_params(),
             "perda_final": ultima, "palavras": media("palavras"), "personagens": media("personagens"),
             "terminou": media("terminou"), "traco_duplo": sum(l["traco_duplo"] for l in linhas),
             "rep3": media("rep3"), "palavras_txt": media("palavras_txt"), "textos": len(linhas),
             "segundos": round(time.time() - t0, 1), "linhas": linhas}
        resumo.append(r)
        print(f"{nome}: palavras {r['palavras']:.0%} | personagens {r['personagens']:.0%} | "
              f"terminou {r['terminou']:.0%} | traço duplo {r['traco_duplo']} | rep3 {r['rep3']:.1%} | "
              f"{r['palavras_txt']:.0f} palavras | {r['segundos']:.0f}s", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    resumo.sort(key=lambda r: r["params"])
    md = [f"# Testes: {args.nome}\n",
          f"{len(casos)} pedidos ({args.modo}) x {args.n} amostras | temperatura {args.temperature} | "
          f"top-k {args.top_k} | seed {args.seed}\n",
          "| execução | params | perda final | palavras | personagens | terminou | traço duplo | rep3 | palavras/texto |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in resumo:
        pf = f"{r['perda_final']:.4f}" if r["perda_final"] is not None else "-"
        md.append(f"| {r['execucao']} | {r['params']:,} | {pf} | {r['palavras']:.0%} | {r['personagens']:.0%} | "
                  f"{r['terminou']:.0%} | {r['traco_duplo']}/{r['textos']} | {r['rep3']:.1%} | "
                  f"{r['palavras_txt']:.0f} |")
    if args.modo == "pedido":
        md += ["\n## Aderência às palavras por público\n", "| execução | " + " | ".join(ORDEM_PUBLICO) + " |",
               "|---|" + "---|" * len(ORDEM_PUBLICO)]
        for r in resumo:
            cel = []
            for p in ORDEM_PUBLICO:
                v = [l["palavras"] for l in r["linhas"] if "palavras" in l and p in (l["publico"] or "")]
                cel.append(f"{sum(v) / len(v):.0%}" if v else "-")
            md.append(f"| {r['execucao']} | " + " | ".join(cel) + " |")
    md.append("\n## Exemplos (mesmos pedidos, primeira amostra)\n")
    for i in range(min(args.exemplos, len(casos))):
        md.append(f"### Pedido {i + 1}\n\n```\n{casos[i]['prompt']}\n```\n")
        for r in resumo:
            l = next(l for l in r["linhas"] if l["caso"] == i and l["amostra"] == 0)
            md.append(f"**{r['execucao']}**\n\n{l['texto']}\n")
    (out / "resumo.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nresumo: {out / 'resumo.md'}")


if __name__ == "__main__":
    main()
