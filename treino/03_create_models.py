#!/usr/bin/env python3
"""Cria as configurações das arquiteturas (1M, 3M, 7M, 9M, 13M, 22M, 33M).

Cada modelo vira um JSON em treino/configs/<familia>/<nome>.json, lido pelo
05_pretrain.py. O script instancia cada modelo para contar os parâmetros reais
(com o vocabulário do tokenizador escolhido) e mostra uma tabela.

Famílias:
  estudo    profundidade e largura variando juntas (tabela do generate-data.md)
  largura   8 camadas fixas, variando só a dimensão (efeito isolado do tamanho)

Convenção da contagem: o nome do modelo (1M, 3M...) se refere ao total de
parâmetros, INCLUINDO a embedding (que é compartilhada com a saída). A tabela
também mostra o total sem embedding, para comparar com o estudo original.

Uso:
  python treino/03_create_models.py --tokenizer dataset_lab/data/treino/tokenizers/bpe_8k
  python treino/03_create_models.py --familia largura --block-size 1024
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import CONFIGS, WORK, rel_path, resolve_tokenizer
from model import GPT, GPTConfig

# nome: (n_embd, n_layer, n_head, lr)
FAMILIES = {
    "estudo": {
        "1M": (64, 8, 2, 3e-3),
        "3M": (128, 8, 4, 2e-3),
        "7M": (192, 12, 3, 1.5e-3),
        "9M": (256, 8, 4, 1.2e-3),
        "13M": (320, 8, 5, 1e-3),
        "22M": (384, 11, 6, 8e-4),
        "33M": (512, 9, 8, 6e-4),
    },
    "largura": {
        "1M": (64, 8, 2, 3e-3),
        "3M": (128, 8, 4, 2e-3),
        "7M": (224, 8, 4, 1.5e-3),
        "9M": (256, 8, 4, 1.2e-3),
        "13M": (320, 8, 5, 1e-3),
        "22M": (448, 8, 7, 8e-4),
        "33M": (544, 8, 8, 6e-4),
    },
}


def vocab_of(tokenizer_dir: Path) -> int:
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json")).get_vocab_size()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=str(WORK / "tokenizers" / "bpe_8k"))
    ap.add_argument("--familia", choices=sorted(FAMILIES), default="estudo")
    ap.add_argument("--block-size", type=int, default=1024,
                    help="Contexto. 1024 cobre ~99%% dos textos inteiros (veja o stats.json do tokenizador)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--out", default=None, help="Padrão: treino/configs/<familia>")
    args = ap.parse_args()

    tok_dir = resolve_tokenizer(args.tokenizer)
    vocab = vocab_of(tok_dir)
    out = Path(args.out) if args.out else CONFIGS / args.familia
    out.mkdir(parents=True, exist_ok=True)

    print(f"família={args.familia}  vocab={vocab} ({tok_dir.name})  block_size={args.block_size}\n")
    print(f"{'modelo':>6} {'dim':>4} {'cam':>4} {'cab':>4} {'hd':>4} {'total':>11} {'sem emb':>11} "
          f"{'emb %':>6} {'GFLOP/tok':>9} {'lr':>8}")
    for name, (d, L, H, lr) in FAMILIES[args.familia].items():
        cfg = GPTConfig(name=name, vocab_size=vocab, block_size=args.block_size, n_layer=L, n_head=H,
                        n_embd=d, dropout=args.dropout, lr=lr)
        m = GPT(cfg)
        total, ne = m.num_params(), m.num_params(non_embedding=True)
        info = cfg.to_dict() | {"familia": args.familia, "tokenizer": rel_path(tok_dir),
                                "params_total": total, "params_sem_embedding": ne}
        (out / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"{name:>6} {d:>4} {L:>4} {H:>4} {d // H:>4} {total:>11,} {ne:>11,} "
              f"{100 * (total - ne) / total:>5.1f}% {m.flops_per_token() / 1e9:>9.3f} {lr:>8.1e}")
    print(f"\nconfigs salvas em {out}")


if __name__ == "__main__":
    main()
