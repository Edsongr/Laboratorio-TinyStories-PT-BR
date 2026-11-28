#!/usr/bin/env python3
"""Gera o dataset tiny pelo Batch API do Gemini, pela METADE do preço do modo online.

O Google processa os pedidos em segundo plano (normalmente em minutos ou horas,
no máximo 24h). Os resultados passam pelos mesmos filtros do gen_tiny.py e vão
para a mesma estrutura de etapas (pode ser a mesma pasta da geração anterior).

Fluxo:
  export GEMINI_API_KEY=...
  python gen_tiny_batch.py enviar  --out DIR --n 5000 --max-cost-usd 28
  python gen_tiny_batch.py status  --out DIR
  python gen_tiny_batch.py baixar  --out DIR          # baixa e valida os lotes concluídos
  python gen_tiny_batch.py aguardar --out DIR         # fica checando e baixa sozinho quando terminar

O gasto real (tokens cobrados) é somado em DIR/custo_api.json, o mesmo arquivo
usado pelo modo online (gen_tiny.py --backend gemini).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from pathlib import Path

import gen_tiny as T
import vocab as V
from common import CostLedger, StagedWriter, gemini_body, gemini_parse

DONE_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def _client():
    from google import genai
    return genai.Client()  # lê GEMINI_API_KEY


def _state_name(job) -> str:
    st = job.state
    return getattr(st, "name", None) or str(st)


class Estado:
    def __init__(self, out: Path):
        self.dir = out / "batches"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "estado.json"
        self.lotes: list[dict] = json.loads(self.path.read_text()) if self.path.exists() else []

    def save(self):
        self.path.write_text(json.dumps(self.lotes, ensure_ascii=False, indent=2))

    def pendente_usd(self) -> float:
        return sum(l["estimativa_usd"] for l in self.lotes if not l.get("baixado") and not l.get("descartado"))


def _estimate_tokens(job) -> tuple[int, int]:
    _, wmin, wmax, _ = next(x for x in V.LENGTHS if x[0] == job.meta["tamanho"])
    tin = int(len(job.system + job.user) / 3.2) + 20
    tout = int((wmin + wmax) / 2 * 1.9) + 40  # palavras→tokens em PT-BR, com folga
    return tin, tout


def cmd_enviar(args):
    out = Path(args.out)
    estado = Estado(out)
    ledger = CostLedger(out, args.price_in, args.price_out, args.max_cost_usd)
    rng = random.Random(args.seed)

    # proporção 50/50 em BYTES: fatos históricos são mais longos que histórias
    writer = StagedWriter(args.out, [float(s) for s in args.stages.split(",")])
    avg = {c: (writer.cat_bytes[c] / writer.cat_records[c]) if writer.cat_records.get(c) else 1.0
           for c in ("historia", "fato_historico")}
    deficit = writer.cat_bytes.get("historia", 0) - writer.cat_bytes.get("fato_historico", 0)
    # para igualar bytes, a categoria de textos mais longos deve ser sorteada menos vezes
    p_fato_eq = avg["historia"] / (avg["historia"] + avg["fato_historico"])
    p_fato = p_fato_eq if abs(deficit) < 5e6 else (0.65 if deficit > 0 else 0.35)
    writer.close()

    jobs_path = estado.dir / f"lote_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    req_path = jobs_path.with_suffix(".requests.jsonl")
    spec_path = jobs_path.with_suffix(".jobs.jsonl")
    est_in = est_out = 0
    with open(req_path, "w", encoding="utf-8") as fr, open(spec_path, "w", encoding="utf-8") as fs:
        for i in range(args.n):
            job = T.make_history(rng) if rng.random() < p_fato else T.make_story(rng)
            key = f"k{i:06d}"
            body = gemini_body(job.system, job.user, max_tokens=job.max_tokens, temperature=args.temperature,
                               top_p=args.top_p,
                               thinking_level=None if args.thinking_level == "none" else args.thinking_level)
            fr.write(json.dumps({"key": key, "request": body}, ensure_ascii=False) + "\n")
            fs.write(json.dumps({"key": key, "category": job.category, "meta": job.meta, "prompt": job.user},
                                ensure_ascii=False) + "\n")
            a, b = _estimate_tokens(job)
            est_in += a
            est_out += b
    est_usd = (est_in * args.price_in + est_out * args.price_out) / 1e6
    est_bruta = est_usd
    # calibra a estimativa com o custo real dos lotes já baixados
    def bruta(l):
        return l.get("estimativa_bruta_usd") or l["estimativa_usd"]
    feitos = [l for l in estado.lotes if l.get("baixado") and l.get("custo_real_usd") and l.get("estimativa_usd")]
    if feitos:
        fator = sum(l["custo_real_usd"] for l in feitos) / sum(bruta(l) for l in feitos)
        fator = min(max(fator, 0.3), 1.5)
        print(f"[calibração] lotes anteriores custaram {fator:.0%} da estimativa; ajustando "
              f"${est_usd:.2f} → ${est_usd * fator * 1.1:.2f} (com 10% de folga)")
        est_usd = est_usd * fator * 1.1
    total_previsto = ledger.prev["usd"] + estado.pendente_usd() + est_usd
    print(f"Lote: {args.n:,} pedidos | estimativa ${est_usd:.2f} "
          f"(~{est_in / 1e6:.2f}M tokens entrada, ~{est_out / 1e6:.2f}M saída, preço batch)")
    print(f"Já gasto: ${ledger.prev['usd']:.2f} | em andamento: ${estado.pendente_usd():.2f} | "
          f"total previsto: ${total_previsto:.2f}"
          + (f" de ${args.max_cost_usd:.2f}" if args.max_cost_usd > 0 else ""))
    if args.max_cost_usd > 0 and total_previsto > args.max_cost_usd:
        req_path.unlink()
        spec_path.unlink()
        sys.exit("Passaria do limite. Diminua --n ou aumente --max-cost-usd. Nada foi enviado.")
    if args.simular:
        print(f"[simulação] arquivos gerados mas NÃO enviados: {req_path}")
        return

    from google.genai import types
    client = _client()
    up = client.files.upload(file=str(req_path),
                             config=types.UploadFileConfig(display_name=req_path.stem, mime_type="jsonl"))
    job = client.batches.create(model=args.model, src=up.name, config={"display_name": req_path.stem})
    estado.lotes.append({"nome": job.name, "arquivo_entrada": up.name, "jobs": str(spec_path),
                         "n": args.n, "modelo": args.model, "estimativa_usd": round(est_usd, 4),
                         "estimativa_bruta_usd": round(est_bruta, 4),
                         "price_in": args.price_in, "price_out": args.price_out,
                         "criado": time.strftime("%F %T"), "estado": _state_name(job), "baixado": False})
    estado.save()
    print(f"Enviado: {job.name} ({_state_name(job)}). Acompanhe com: python gen_tiny_batch.py status --out {args.out}")


def cmd_status(args) -> list[dict]:
    estado = Estado(Path(args.out))
    if not estado.lotes:
        print("Nenhum lote enviado ainda.")
        return []
    client = _client()
    for l in estado.lotes:
        if not l.get("baixado"):
            try:
                l["estado"] = _state_name(client.batches.get(name=l["nome"]))
            except Exception as e:  # noqa: BLE001
                l["estado"] = f"erro ao consultar: {e}"
        print(f"{l['nome']} | {l['n']:,} pedidos | {l['estado']} | criado {l['criado']} | "
              f"{'baixado' if l.get('baixado') else 'pendente'}")
    estado.save()
    return estado.lotes


def cmd_baixar(args):
    out = Path(args.out)
    estado = Estado(out)
    client = _client()
    writer = StagedWriter(args.out, [float(s) for s in args.stages.split(",")], shard_mb=args.shard_mb)
    ledger = CostLedger(out, args.price_in, args.price_out, 0)
    rejects_fh = open(out / "rejeitados_amostra.jsonl", "a", encoding="utf-8")
    for l in estado.lotes:
        if l.get("baixado"):
            continue
        job = client.batches.get(name=l["nome"])
        l["estado"] = _state_name(job)
        if l["estado"] != "JOB_STATE_SUCCEEDED":
            if l["estado"] in DONE_STATES:
                l["descartado"] = True
                print(f"{l['nome']}: terminou como {l['estado']}, sem resultados para baixar.")
            else:
                print(f"{l['nome']}: ainda {l['estado']}.")
            continue
        specs = {}
        with open(l["jobs"], encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                specs[s["key"]] = s
        data = client.files.download(file=job.dest.file_name)
        tin = tout = ok = 0
        rej: dict[str, int] = {}
        for line in data.decode("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            spec = specs.get(r.get("key"))
            resp = r.get("response")
            if spec is None or not resp:
                rej["erro_api"] = rej.get("erro_api", 0) + 1
                continue
            raw, o, i, truncated, fr = gemini_parse(resp)
            tin += i
            tout += o
            text = T.postprocess(raw)
            reason = "truncado" if truncated else (f"bloqueado_{fr.lower()}" if not raw else
                                                   T.make_validator(spec["category"], spec["meta"])(text))
            if reason is None and writer.is_dup(text):
                reason = "duplicata"
            if reason:
                rej[reason] = rej.get(reason, 0) + 1
                if random.random() < 0.05:
                    rejects_fh.write(json.dumps({"reason": reason, "type": spec["category"],
                                                 "prompt": spec["prompt"], "raw": raw}, ensure_ascii=False) + "\n")
                continue
            rec = {"id": uuid.uuid4().hex, "type": spec["category"], "text": text, "meta": spec["meta"],
                   "prompt": spec["prompt"], "model": l["modelo"], "ts": int(time.time())}
            if writer.write(rec):
                ok += 1
        usd = (tin * l["price_in"] + tout * l["price_out"]) / 1e6
        ledger.prev["usd"] += usd
        ledger.prev["tokens_in"] += tin
        ledger.prev["tokens_out"] += tout
        ledger.save()
        l.update({"baixado": True, "aceitos": ok, "rejeitados": rej, "custo_real_usd": round(usd, 4),
                  "tokens_in": tin, "tokens_out": tout})
        estado.save()
        print(f"{l['nome']}: {ok:,}/{l['n']:,} aceitos | custo real ${usd:.2f} "
              f"(${1000 * usd / max(ok, 1):.2f}/mil aceitos) | rejeitados {rej}")
    estado.save()
    writer.close()
    rejects_fh.close()
    print(f"Dataset: {writer.records:,} docs, {writer.total_bytes / 1e6:,.1f} MB de texto | "
          f"gasto total na pasta: ${ledger.prev['usd']:.2f}")


def cmd_aguardar(args):
    while True:
        lotes = cmd_status(args)
        pend = [l for l in lotes if not l.get("baixado") and not l.get("descartado")]
        if any(l["estado"] in DONE_STATES for l in pend):
            cmd_baixar(args)
            pend = [l for l in Estado(Path(args.out)).lotes if not l.get("baixado") and not l.get("descartado")]
        if not pend:
            print("Todos os lotes foram baixados.")
            return
        print(f"--- aguardando {args.intervalo}s ---", flush=True)
        time.sleep(args.intervalo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["enviar", "status", "baixar", "aguardar"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--n", type=int, default=2000, help="Pedidos neste lote")
    ap.add_argument("--stages", default="250,500,1000,2000,2500,3000")
    ap.add_argument("--shard-mb", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--thinking-level", default="minimal", help="minimal|low|medium|high|none")
    ap.add_argument("--price-in", type=float, default=0.15, help="US$/1M tokens de entrada (preço batch)")
    ap.add_argument("--price-out", type=float, default=1.25, help="US$/1M tokens de saída (preço batch)")
    ap.add_argument("--max-cost-usd", type=float, default=0, help="Limite do gasto TOTAL da pasta (0 = sem)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--simular", action="store_true", help="Gera os arquivos e a estimativa, sem enviar")
    ap.add_argument("--intervalo", type=int, default=120, help="Segundos entre checagens (aguardar)")
    args = ap.parse_args()
    {"enviar": cmd_enviar, "status": cmd_status, "baixar": cmd_baixar, "aguardar": cmd_aguardar}[args.comando](args)


if __name__ == "__main__":
    main()
