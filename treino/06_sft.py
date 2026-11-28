#!/usr/bin/env python3
"""SFT: ensina o modelo pré-treinado a escrever o texto pedido.

Formato de cada exemplo (a perda conta só a resposta):
  <|pedido|>Tipo: história
  Público: crianças de 6 a 8 anos
  Palavras: urso, chorar, fraco
  ...
  <|resposta|>Era uma vez ...<|endoftext|>

Os exemplos vêm do 01_split_sft.py e ficaram fora do pré-treino. O pedido padrão
é o "compacto" (montado do meta); --prompt-style original usa o prompt longo
que foi enviado ao modelo gerador.

Experimento de quantidade de SFT: --max-examples 5000 / 10000 / 20000 usa os
primeiros N exemplos do train.jsonl (já em ordem aleatória).

Uso:
  python treino/06_sft.py --init runs/estudo_33M/final.pt
  python treino/06_sft.py --init runs/estudo_1M/final.pt --max-examples 5000 --out runs/sft_1M_5k
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from common import PAD, RUNS, WORK, resolve_tokenizer, sft_answer, sft_prefix
from model import load_checkpoint


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="Checkpoint do pré-treino (final.pt)")
    ap.add_argument("--sft-dir", default=str(WORK / "sft"))
    ap.add_argument("--out", default=None, help="Padrão: runs/sft_<modelo>_<N>")
    ap.add_argument("--prompt-style", choices=["compacto", "original"], default="compacto")
    ap.add_argument("--max-examples", type=int, default=0, help="0 = todos")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="Padrão: 0,1 x o lr máximo do pré-treino")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--n-samples", type=int, default=4, help="Textos gerados a cada avaliação")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-steps", type=int, default=0, help="Só para teste")
    return ap.parse_args()


def load_examples(path: Path, tok: Tokenizer, style: str, block: int, limit: int, eot: int):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if limit:
        rows = rows[:limit]
    exs, skipped = [], 0
    for r in rows:
        prompt = r["prompt"] if style == "compacto" else r["prompt_original"]
        p = tok.encode(sft_prefix(prompt), add_special_tokens=False).ids
        a = tok.encode(sft_answer(r["text"]), add_special_tokens=False).ids
        if len(p) + len(a) > block + 1:
            skipped += 1
            continue
        ids = p + a
        labels = [-100] * len(p) + a
        exs.append((ids[:-1], labels[1:], r, len(p)))
    return exs, skipped


def collate(batch, pad_id, device):
    L = max(len(x) for x, *_ in batch)
    xs = torch.full((len(batch), L), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (x, y, *_) in enumerate(batch):
        xs[i, :len(x)] = torch.tensor(x)
        ys[i, :len(y)] = torch.tensor(y)
    return xs.to(device), ys.to(device)


@torch.no_grad()
def eval_loss(model, exs, micro, pad_id, device, ctx) -> float:
    """Perda média por token da resposta."""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(exs), micro):
        x, y = collate(exs[i:i + micro], pad_id, device)
        with ctx:
            logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                                 ignore_index=-100, reduction="sum")
        tot += loss.item()
        n += (y != -100).sum().item()
    model.train()
    return tot / max(1, n)


@torch.no_grad()
def gen_samples(model, tok, exs, n, device, ctx, eot) -> str:
    model.eval()
    parts = []
    for x, _, r, plen in exs[:n]:
        idx = torch.tensor([x[:plen]], device=device)
        with ctx:
            y = model.generate(idx, model.cfg.block_size - plen, temperature=0.7, top_k=50, stop_id=eot)
        parts.append(f"[PEDIDO]\n{r['prompt']}\n[GERADO]\n"
                     f"{tok.decode(y[0, plen:].tolist(), skip_special_tokens=True)}")
    model.train()
    return "\n---\n".join(parts)


def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dev_type = "cuda" if device == "cuda" else "cpu"
    if args.dtype == "bfloat16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        args.dtype = "float16"
    ptdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    ctx = torch.autocast(device_type=dev_type, dtype=ptdtype) if device == "cuda" else nullcontext()
    torch.manual_seed(args.seed)

    model, ck = load_checkpoint(args.init, device)
    cfg = model.cfg
    tok = Tokenizer.from_file(str(resolve_tokenizer(ck["tokenizer"]) / "tokenizer.json"))
    pad_id, eot = tok.token_to_id(PAD), tok.token_to_id("<|endoftext|>")
    sft_dir = Path(args.sft_dir)
    train, sk_tr = load_examples(sft_dir / "train.jsonl", tok, args.prompt_style, cfg.block_size,
                                 args.max_examples, eot)
    evals, sk_ev = load_examples(sft_dir / "eval.jsonl", tok, args.prompt_style, cfg.block_size, 0, eot)
    n_label = f"{len(train) // 1000}k" if len(train) >= 1000 else str(len(train))
    out = Path(args.out) if args.out else RUNS / f"sft_{cfg.name}_{n_label}"
    out.mkdir(parents=True, exist_ok=True)

    assert args.batch_size % args.micro_batch == 0, "--micro-batch precisa dividir --batch-size"
    accum = args.batch_size // args.micro_batch
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = int(args.epochs * steps_per_epoch)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    pre_lr = ck.get("run", {}).get("lr_max", cfg.lr)
    lr_max = args.lr or 0.1 * pre_lr
    warmup = max(1, int(args.warmup_frac * total_steps))

    def lr_at(step):
        if step < warmup:
            return lr_max * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.1 * lr_max + 0.45 * lr_max * (1 + math.cos(math.pi * prog))

    opt = model.configure_optimizer(lr_max, args.weight_decay, device_type=dev_type)
    scaler = torch.amp.GradScaler(enabled=(args.dtype == "float16"))
    info = {"init": args.init, "modelo": cfg.name, "prompt_style": args.prompt_style,
            "exemplos_treino": len(train), "exemplos_eval": len(evals),
            "descartados_por_tamanho": {"train": sk_tr, "eval": sk_ev}, "epochs": args.epochs,
            "total_steps": total_steps, "batch_size": args.batch_size, "lr_max": lr_max, "seed": args.seed}
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)

    log = open(out / "log.jsonl", "a", encoding="utf-8")
    base_eval = eval_loss(model, evals, args.micro_batch, pad_id, device, ctx)
    log.write(json.dumps({"step": 0, "eval_loss": base_eval}) + "\n")
    print(f"perda de avaliação antes do SFT: {base_eval:.4f}", flush=True)

    rng = random.Random(args.seed)
    order: list[int] = []
    step, t0 = 0, time.time()
    model.train()
    while step < total_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_acc = 0.0
        for _ in range(accum):
            if len(order) < args.micro_batch:
                perm = list(range(len(train)))
                rng.shuffle(perm)
                order += perm
            batch = [train[i] for i in order[:args.micro_batch]]
            del order[:args.micro_batch]
            x, y = collate(batch, pad_id, device)
            with ctx:
                _, loss = model(x, y)
            scaler.scale(loss / accum).backward()
            loss_acc += loss.item() / accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        last = step == total_steps
        if step % 20 == 0 or last:
            print(f"passo {step}/{total_steps} | perda {loss_acc:.4f} | lr {lr_at(step - 1):.2e}", flush=True)
        if step % args.eval_every == 0 or last:
            el = eval_loss(model, evals, args.micro_batch, pad_id, device, ctx)
            log.write(json.dumps({"step": step, "train_loss": loss_acc, "eval_loss": el,
                                  "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            print(f"  avaliação: {el:.4f}", flush=True)
            with open(out / "amostras.txt", "a", encoding="utf-8") as f:
                f.write(f"\n===== passo {step} =====\n"
                        f"{gen_samples(model, tok, evals, args.n_samples, device, ctx, eot)}\n")
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step,
                "tokenizer": ck["tokenizer"], "run": info}, out / "final.pt")
    log.close()
    print(f"fim: {out / 'final.pt'} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
