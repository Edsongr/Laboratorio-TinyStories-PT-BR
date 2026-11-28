#!/usr/bin/env python3
"""Gera texto a partir de um checkpoint (pré-treino ou SFT).

Uso:
  # continuação livre (modelo pré-treinado)
  python treino/generate.py runs/estudo_33M/final.pt "Era uma vez um gato"

  # pedido (modelo com SFT); campos no mesmo formato do treino
  python treino/generate.py runs/sft_33M_20k/final.pt --pedido \
      "Tipo: história
Público: crianças de 3 a 5 anos
Palavras: bola, pular, azul
Personagens: Tiago
Tom: alegre"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from common import EOT, resolve_tokenizer, sft_prefix
from model import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("texto", nargs="?", default="Era uma vez")
    ap.add_argument("--pedido", action="store_true", help="Trata o texto como pedido do SFT")
    ap.add_argument("-n", type=int, default=3, help="Quantas amostras")
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model, ck = load_checkpoint(args.checkpoint, device)
    model.eval()
    tok = Tokenizer.from_file(str(resolve_tokenizer(ck["tokenizer"]) / "tokenizer.json"))
    prompt = sft_prefix(args.texto) if args.pedido else args.texto
    ids = tok.encode(prompt, add_special_tokens=False).ids
    x = torch.tensor([ids], device=device)
    for i in range(args.n):
        y = model.generate(x, args.max_new, args.temperature, args.top_k, stop_id=tok.token_to_id(EOT))
        out = tok.decode(y[0, len(ids):].tolist(), skip_special_tokens=True)
        print(f"===== amostra {i + 1} =====")
        print(out if args.pedido else args.texto + out)


if __name__ == "__main__":
    main()
