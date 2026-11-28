#!/usr/bin/env python3
"""Pré-treino de um modelo a partir de uma config (03_create_models.py) e dos tokens (04_encode.py).

Todos os modelos devem ver exatamente os mesmos tokens na mesma ordem: a ordem
dos blocos é sorteada com --seed, igual para qualquer tamanho de modelo.

- Lote em tokens (--batch-tokens) fixo para todos os modelos; o micro-lote
  (--micro-batch) se ajusta à memória da GPU com acumulação de gradiente.
- LR com aquecimento linear e decaimento cosseno até --min-lr-ratio x lr.
- Avalia a perda em cada arquivo val_*.bin (gerados, historinhas, tinystories,
  tinystories_oficial) e gera algumas amostras de texto a cada --eval-every passos.
- Log em <out>/log.jsonl, amostras em <out>/amostras.txt, checkpoint em
  <out>/ckpt.pt (o último) e <out>/final.pt. --resume continua de onde parou.

Uso:
  python treino/05_pretrain.py --config treino/configs/estudo/1M.json
  python treino/05_pretrain.py --config treino/configs/estudo/33M.json --micro-batch 16 --compile
  # experimento de quantidade de dados: só os primeiros 250M tokens
  python treino/05_pretrain.py --config treino/configs/estudo/9M.json --max-tokens 250e6 --out runs/9M_250M
"""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from common import EOT, RUNS, WORK, rel_path, resolve_tokenizer
from model import GPT, GPTConfig

SAMPLE_PROMPTS = ["Era uma vez", "Lívia estava no parque quando", "Há muito tempo, no Egito,"]


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None, help="Pasta dos tokens (padrão: tokens/<tokenizador da config>)")
    ap.add_argument("--out", default=None, help="Padrão: runs/<familia>_<nome>")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=float, default=0, help="Usa só os primeiros N tokens do train.bin")
    ap.add_argument("--batch-tokens", type=int, default=65_536, help="Tokens por passo de otimização")
    ap.add_argument("--micro-batch", type=int, default=16, help="Sequências por passada na GPU")
    ap.add_argument("--lr", type=float, default=None, help="Padrão: o lr da config")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=20, help="Micro-lotes por arquivo de validação")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="Só para teste: para depois de N passos")
    return ap.parse_args()


class TrainData:
    """Blocos contíguos de block_size+1 tokens, em ordem sorteada a cada época."""

    def __init__(self, path: Path, block: int, max_tokens: int, seed: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        n = len(self.data) if not max_tokens else min(len(self.data), int(max_tokens))
        self.block = block
        self.n_blocks = (n - 1) // block
        self.seed = seed
        self._epoch, self._perm = -1, None

    def batch(self, global_seq: int, size: int):
        """Sequências [global_seq, global_seq+size) do fluxo infinito de épocas."""
        xs = []
        for g in range(global_seq, global_seq + size):
            ep, i = divmod(g, self.n_blocks)
            if ep != self._epoch:
                self._epoch = ep
                self._perm = np.random.default_rng(self.seed + ep).permutation(self.n_blocks)
            s = int(self._perm[i]) * self.block
            xs.append(np.asarray(self.data[s:s + self.block + 1], dtype=np.int64))
        a = torch.from_numpy(np.stack(xs))
        return a[:, :-1], a[:, 1:]


def val_files(data_dir: Path) -> dict[str, np.memmap]:
    return {p.stem.removeprefix("val_"): np.memmap(p, dtype=np.uint16, mode="r")
            for p in sorted(data_dir.glob("val_*.bin")) if p.stat().st_size > 0}


@torch.no_grad()
def evaluate(model, vals, block, micro, n_batches, device, ctx) -> dict[str, float]:
    model.eval()
    out = {}
    for name, data in vals.items():
        n_blocks = (len(data) - 1) // block
        if n_blocks < 1:
            continue
        # blocos fixos, espalhados uniformemente pelo arquivo: a mesma amostra em toda avaliação
        k = min(n_blocks, n_batches * micro)
        idx = np.linspace(0, n_blocks - 1, k).astype(np.int64)
        losses = []
        for i in range(0, k, micro):
            a = torch.from_numpy(np.stack([np.asarray(data[j * block:j * block + block + 1], dtype=np.int64)
                                           for j in idx[i:i + micro]])).to(device)
            with ctx:
                _, loss = model(a[:, :-1], a[:, 1:])
            losses.append(loss.item())
        out[name] = float(np.mean(losses))
    model.train()
    return out


@torch.no_grad()
def samples(model, tok, device, ctx, max_new=200) -> str:
    model.eval()
    eot = tok.token_to_id(EOT)
    parts = []
    for p in SAMPLE_PROMPTS:
        idx = torch.tensor([tok.encode(p).ids], device=device)
        with ctx:
            y = model.generate(idx, max_new, temperature=0.8, top_k=50, stop_id=eot)
        parts.append(tok.decode(y[0].tolist(), skip_special_tokens=True))
    model.train()
    return "\n---\n".join(parts)


def main():
    args = get_args()
    cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = GPTConfig.load(args.config)
    tok_dir = resolve_tokenizer(cfg_raw["tokenizer"])
    data_dir = Path(args.data) if args.data else WORK / "tokens" / tok_dir.name
    out = Path(args.out) if args.out else RUNS / f"{cfg_raw.get('familia', 'custom')}_{cfg.name}"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["vocab_size"] == cfg.vocab_size, "tokens e config com vocabulários diferentes"

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dev_type = "cuda" if device == "cuda" else "cpu"
    if args.dtype == "bfloat16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        args.dtype = "float16"
    ptdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    ctx = torch.autocast(device_type=dev_type, dtype=ptdtype) if device == "cuda" else nullcontext()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    T = cfg.block_size
    train = TrainData(data_dir / "train.bin", T, int(args.max_tokens), args.seed)
    vals = val_files(data_dir)
    seqs_per_step = max(1, args.batch_tokens // T)
    if seqs_per_step % args.micro_batch:
        raise SystemExit(f"--micro-batch {args.micro_batch} precisa dividir {seqs_per_step} sequências por passo "
                         f"(--batch-tokens/{T}); assim todos os modelos veem os mesmos dados")
    accum = seqs_per_step // args.micro_batch
    total_steps = int(args.epochs * train.n_blocks / seqs_per_step)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(args.warmup_frac * total_steps))
    lr_max = args.lr or cfg.lr
    lr_min = lr_max * args.min_lr_ratio

    def lr_at(step):
        if step < warmup:
            return lr_max * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * prog))

    model = GPT(cfg).to(device)
    opt = model.configure_optimizer(lr_max, args.weight_decay, device_type=dev_type)
    scaler = torch.amp.GradScaler(enabled=(args.dtype == "float16"))
    step, best = 0, {}
    ck_path = out / "ckpt.pt"
    if args.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        print(f"[retomada] passo {step}")
    raw_model = model
    if args.compile:
        model = torch.compile(model)

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    run_info = {"config": cfg.to_dict(), "params_total": raw_model.num_params(),
                "params_sem_embedding": raw_model.num_params(non_embedding=True), "data": str(data_dir),
                "train_tokens_disponiveis": train.n_blocks * T, "epochs": args.epochs,
                "total_steps": total_steps, "tokens_por_passo": seqs_per_step * T, "micro_batch": args.micro_batch,
                "accum": accum, "lr_max": lr_max, "lr_min": lr_min, "warmup": warmup, "seed": args.seed,
                "device": device, "dtype": args.dtype}
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_info, indent=2), flush=True)

    def save(path, extra=None):
        torch.save({"model": raw_model.state_dict(), "optimizer": opt.state_dict(), "config": cfg.to_dict(),
                    "step": step, "tokenizer": rel_path(tok_dir), "run": run_info, **(extra or {})}, path)

    log = open(out / "log.jsonl", "a", encoding="utf-8")
    model.train()
    t0, t_last, tokens_last = time.time(), time.time(), 0
    while step < total_steps:
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        base = step * seqs_per_step
        for a in range(accum):
            x, y = train.batch(base + a * args.micro_batch, args.micro_batch)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with ctx:
                _, loss = model(x, y)
            scaler.scale(loss / accum).backward()
            loss_acc += loss.item() / accum
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens_last += seqs_per_step * T

        last = step == total_steps
        if step % 50 == 0 or last:
            dt = time.time() - t_last
            print(f"passo {step}/{total_steps} | perda {loss_acc:.4f} | lr {lr:.2e} | gnorm {gnorm:.2f} | "
                  f"{tokens_last / dt:,.0f} tok/s", flush=True)
            t_last, tokens_last = time.time(), 0
        if step % args.eval_every == 0 or last:
            vl = evaluate(model, vals, T, args.micro_batch, args.eval_batches, device, ctx)
            rec = {"step": step, "tokens": step * seqs_per_step * T, "lr": lr, "train_loss": loss_acc,
                   "gnorm": gnorm, "val": vl, "elapsed_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("  val: " + " | ".join(f"{k} {v:.4f}" for k, v in vl.items()), flush=True)
            txt = samples(raw_model, tok, device, ctx)
            with open(out / "amostras.txt", "a", encoding="utf-8") as f:
                f.write(f"\n===== passo {step} =====\n{txt}\n")
        if step % args.save_every == 0 or last:
            save(ck_path)
    save(out / "final.pt")
    log.close()
    print(f"fim: {out / 'final.pt'} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
