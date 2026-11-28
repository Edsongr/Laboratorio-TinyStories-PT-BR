#!/usr/bin/env python3
"""Avalia cada texto com um modelo-juiz (como o "GPT-Eval" do TinyStories) e
guarda só os aprovados, mantendo a estrutura de pastas.

Notas de 1 a 10: gramática, coerência, consistência (personagens, fatos e
lógica não se contradizem), adequação ao público e se seguiu a instrução.
Para letras/poemas também: rima e métrica.

  python avaliar.py --src /workspace/data/tiny --dst /workspace/data/tiny_aval \\
      --model gemma3:27b-it-q8_0 --concurrency 12

Pode parar e retomar: as notas ficam em <dst>/notas.jsonl e os textos já
avaliados são pulados. Para mudar o corte depois, sem reavaliar:

  python avaliar.py --src ... --dst ... --refiltrar --min-media 7.5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import time
from pathlib import Path

from common import LLMClient

CRITERIOS = ["gramatica", "coerencia", "consistencia", "adequacao_publico", "segue_instrucao"]
CRITERIOS_MUSICA = CRITERIOS + ["rima_e_metrica"]

SYSTEM = (
    "Você é um avaliador rigoroso de textos em português do Brasil para um dataset de treino. "
    "Responda apenas com JSON válido."
)


def build_prompt(rec: dict) -> tuple[str, list[str]]:
    musical = rec.get("type") in ("letra", "poema", "poesia")
    crit = CRITERIOS_MUSICA if musical else CRITERIOS
    extra = ""
    if rec.get("type") == "fato_historico":
        extra = ("- Em 'consistencia', penalize forte qualquer erro factual histórico "
                 "(datas, nomes, lugares ou acontecimentos errados).\n")
    if musical:
        extra = ("- Em 'rima_e_metrica', verifique se o esquema de rima pedido foi seguido de verdade "
                 "e se os versos têm ritmo.\n")
    chaves = ", ".join(f'"{c}": <1-10>' for c in crit)
    user = (
        "Avalie o TEXTO abaixo, que foi escrito a partir da INSTRUÇÃO.\n\n"
        f"INSTRUÇÃO:\n{rec.get('prompt', '(sem instrução)')}\n\n"
        f"TEXTO:\n{rec['text']}\n\n"
        "Critérios (nota de 1 a 10, seja exigente; 10 é raro):\n"
        "- gramatica: português correto e natural, sem palavras inventadas ou trechos em outra língua.\n"
        "- coerencia: a história faz sentido do começo ao fim, com causa e consequência.\n"
        "- consistencia: nomes, personagens, objetos e fatos não se contradizem ao longo do texto.\n"
        "- adequacao_publico: vocabulário e tema adequados ao público pedido.\n"
        "- segue_instrucao: usou as palavras obrigatórias e respeitou o formato pedido.\n"
        f"{extra}"
        f'Responda só com JSON: {{{chaves}, "problema": "<frase curta ou vazio>"}}'
    )
    return user, crit


def iter_records(src: Path):
    for p in sorted(src.glob("stage_*/part-*.jsonl")):
        rel = p.relative_to(src)
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("text"):
                    yield str(rel), rec


def aprovado(nota: dict, crit: list[str], min_media: float, min_cada: float) -> bool:
    vals = [nota.get(c) for c in crit]
    if any(not isinstance(v, (int, float)) for v in vals):
        return False
    return sum(vals) / len(vals) >= min_media and min(vals) >= min_cada


class Saida:
    def __init__(self, dst: Path):
        self.dst = dst
        self.handles: dict[str, object] = {}

    def write(self, rel: str, rec: dict):
        if rel not in self.handles:
            p = self.dst / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            self.handles[rel] = open(p, "a", encoding="utf-8")
        self.handles[rel].write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.handles[rel].flush()

    def close(self):
        for h in self.handles.values():
            h.close()


def refiltrar(args):
    """Refaz a pasta de aprovados a partir de notas.jsonl, com novos cortes."""
    src, dst = Path(args.src), Path(args.dst)
    notas = {}
    with open(dst / "notas.jsonl", encoding="utf-8") as f:
        for line in f:
            try:
                n = json.loads(line)
                notas[n["id"]] = n
            except (json.JSONDecodeError, KeyError):
                continue
    for p in dst.glob("stage_*/part-*.jsonl"):
        p.unlink()
    out = Saida(dst)
    ok = tot = 0
    for rel, rec in iter_records(src):
        n = notas.get(rec.get("id"))
        if not n:
            continue
        tot += 1
        if aprovado(n["notas"], n["criterios"], args.min_media, args.min_cada):
            rec["avaliacao"] = n["notas"]
            out.write(rel, rec)
            ok += 1
    out.close()
    print(f"{ok:,}/{tot:,} aprovados ({100 * ok / max(tot, 1):.1f}%) com média >= {args.min_media} "
          f"e cada nota >= {args.min_cada}")


async def avaliar(args):
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    notas_path = dst / "notas.jsonl"
    feitos = set()
    if notas_path.exists():
        for line in open(notas_path, encoding="utf-8"):
            try:
                feitos.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
        print(f"[retomada] {len(feitos):,} textos já avaliados", flush=True)

    think = {"auto": None, "on": True, "off": False}[args.think]
    client = LLMClient(args.base_url, args.model, backend=args.backend, think=think)
    out = Saida(dst)
    notas_fh = open(notas_path, "a", encoding="utf-8")
    fila: asyncio.Queue = asyncio.Queue(maxsize=args.concurrency * 4)
    st = {"n": 0, "ok": 0, "falhas": 0, "soma": 0.0, "t0": time.time()}
    reprov = {}

    async def produtor():
        for rel, rec in iter_records(src):
            if rec.get("id") in feitos:
                continue
            await fila.put((rel, rec))
        for _ in range(args.concurrency):
            await fila.put(None)

    async def worker():
        while True:
            item = await fila.get()
            if item is None:
                return
            rel, rec = item
            user, crit = build_prompt(rec)
            nota = None
            for _ in range(3):
                try:
                    raw, _, _ = await client.chat(SYSTEM, user, max_tokens=200, temperature=0.0, top_p=1.0,
                                                  num_ctx=args.num_ctx, repeat_penalty=1.0, json_mode=True)
                    nota = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
                    break
                except Exception:  # noqa: BLE001
                    await asyncio.sleep(2)
            if nota is None:
                st["falhas"] += 1
                continue
            ok = aprovado(nota, crit, args.min_media, args.min_cada)
            notas_fh.write(json.dumps({"id": rec.get("id"), "type": rec.get("type"), "model": rec.get("model"),
                                       "criterios": crit, "notas": nota, "aprovado": ok},
                                      ensure_ascii=False) + "\n")
            notas_fh.flush()
            st["n"] += 1
            vals = [nota.get(c) for c in crit if isinstance(nota.get(c), (int, float))]
            st["soma"] += sum(vals) / max(len(vals), 1)
            if ok:
                st["ok"] += 1
                rec["avaliacao"] = nota
                out.write(rel, rec)
            else:
                k = f"{rec.get('type')}/{rec.get('model')}"
                reprov[k] = reprov.get(k, 0) + 1

    async def relatorio():
        while True:
            await asyncio.sleep(30)
            el = time.time() - st["t0"]
            print(f"[{time.strftime('%H:%M:%S')}] {st['n']:,} avaliados | {st['n'] / el * 3600:,.0f}/h | "
                  f"aprovados {100 * st['ok'] / max(st['n'], 1):.0f}% | média {st['soma'] / max(st['n'], 1):.2f} | "
                  f"falhas {st['falhas']} | reprovados por tipo/modelo: {reprov}", flush=True)

    tasks = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    prod = asyncio.create_task(produtor())
    rep = asyncio.create_task(relatorio())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: [t.cancel() for t in tasks + [prod]])
    await asyncio.gather(*tasks, return_exceptions=True)
    prod.cancel()
    rep.cancel()
    out.close()
    notas_fh.close()
    await client.close()
    print(f"FIM: {st['n']:,} avaliados | aprovados {st['ok']:,} ({100 * st['ok'] / max(st['n'], 1):.1f}%) | "
          f"falhas {st['falhas']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--backend", choices=["ollama", "vllm", "openai"], default="ollama")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="gemma3:27b-it-q8_0")
    ap.add_argument("--think", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--num-ctx", type=int, default=2048,
                    help="Use o mesmo valor dos geradores se rodar no mesmo Ollama (senão ele recarrega o modelo)")
    ap.add_argument("--min-media", type=float, default=7.0, help="Média mínima das notas")
    ap.add_argument("--min-cada", type=float, default=5.0, help="Nenhuma nota pode ser menor que isso")
    ap.add_argument("--refiltrar", action="store_true", help="Refaz os aprovados a partir das notas salvas")
    args = ap.parse_args()
    if args.refiltrar:
        refiltrar(args)
    else:
        asyncio.run(avaliar(args))


if __name__ == "__main__":
    main()
