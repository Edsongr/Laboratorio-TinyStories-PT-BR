#!/usr/bin/env python3
"""Extrai ~1 GB de texto de um dataset externo do Hugging Face, no mesmo formato
dos dados gerados (stage_XX_.../part-NNNNN.jsonl), para compor o corpus de 3 GB.

Fontes:
  historinhas  -> Boakpe/historinhas        (JSON único, coluna `texto`)
  tinystories  -> DominuZ/TinyStories-pt-BR (Parquet, coluna `text`)

Uso (na raiz do lab_tiny):
  uv run --no-project --with pyarrow --with httpx python datagen/extract_ext.py --source historinhas
  uv run --no-project --with pyarrow --with httpx python datagen/extract_ext.py --source tinystories

Como funciona:
  1. Baixa os arquivos brutos para dataset_lab/data/_raw/<fonte>/ (com retomada),
     fixados numa revisão (commit) do dataset para o estudo ser reprodutível.
  2. Sorteia os textos de forma determinística: cada texto recebe uma chave
     hash(seed + índice), e os textos são gravados em ordem de chave. Assim cada
     etapa (250 MB, 500 MB, 1 GB) é uma amostra aleatória do dataset inteiro, e
     rodar de novo com a mesma seed dá exatamente o mesmo resultado.
  3. Normaliza espaços e aplica filtros leves (curto, idioma, alfabeto
     estrangeiro, repetição) e dedup exata, usando as mesmas funções dos geradores.
  4. Grava em etapas com o StagedWriter (o tamanho conta só o campo `text`).
     Se for interrompido, rodar de novo continua de onde parou.

Para o TinyStories-pt-BR, o split `validation` inteiro também é gravado em
<out>/validation/ (fora das etapas): serve de avaliação externa, nunca de treino.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import StagedWriter, basic_quality  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset_lab" / "data"

SOURCES = {
    "historinhas": {
        "repo": "Boakpe/historinhas",
        "revision": "5c9e42e00b6dc440a15c06b76dcefe506ba6c7fb",
        "files": ["historinhas_train.json"],
        "validation_files": [],
        "out": "ext_historinhas",
        "stages": "250,500,1000",
        "publico": "crianças de 5 a 10 anos (estimado)",
        "model": "desconhecido (sintético, Boakpe/historinhas)",
        "license": "apache-2.0",
    },
    "tinystories": {
        "repo": "DominuZ/TinyStories-pt-BR",
        "revision": "355be24c78815de230a0b6e6b6dae163c4e96404",
        "files": [f"data/train-{i:05d}-of-00008.parquet" for i in range(8)],
        "validation_files": ["data/validation-00000-of-00001.parquet"],
        "out": "ext_tinystories_ptbr",
        # 1.005,6 MB gerados + 1.000 MB historinhas + 995 MB = ~3.000 MB
        "stages": "250,500,995",
        "publico": "crianças de 3 a 4 anos",
        "model": "TranslateGemma-4B (tradução de TinyStories, GPT-3.5/GPT-4)",
        "license": "cdla-sharing-1.0",
    },
}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download(repo: str, revision: str, path: str, dst_dir: Path) -> Path:
    dst = dst_dir / path
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "lab-tiny-extract"})
    with urllib.request.urlopen(req) as r:
        total = int(r.headers.get("Content-Length") or r.headers.get("X-Linked-Size") or 0)
    have = dst.stat().st_size if dst.exists() else 0
    if total and have == total:
        print(f"[download] já existe: {dst.relative_to(ROOT)} ({total / 1e6:,.1f} MB)", flush=True)
        return dst
    if have > total > 0:
        dst.unlink()
        have = 0
    headers = {"User-Agent": "lab-tiny-extract"}
    if have:
        headers["Range"] = f"bytes={have}-"
    print(f"[download] {repo}/{path} -> {dst.relative_to(ROOT)} "
          f"({have / 1e6:,.1f}/{total / 1e6:,.1f} MB)", flush=True)
    t0, last = time.time(), 0.0
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r, \
            open(dst, "ab" if have else "wb") as f:
        if have and r.status != 206:  # servidor ignorou o Range: recomeça
            f.seek(0)
            f.truncate()
            have = 0
        done = have
        while chunk := r.read(8 * 1024 * 1024):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 5:
                last = time.time()
                speed = (done - have) / max(1e-6, last - t0) / 1e6
                print(f"  {done / 1e6:,.0f}/{total / 1e6:,.0f} MB ({speed:.1f} MB/s)", flush=True)
    if total and dst.stat().st_size != total:
        raise RuntimeError(f"download incompleto: {dst} ({dst.stat().st_size} de {total} bytes); rode de novo")
    return dst


# --------------------------------------------------------------------------- #
# Leitura (streaming, sem carregar o arquivo inteiro)
# --------------------------------------------------------------------------- #
def iter_json_array(path: Path, chunk_chars: int = 16 * 1024 * 1024):
    """Lê um arquivo `[ {...}, {...} ]` objeto a objeto."""
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf, pos, eof = "", 0, False
        while True:
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n,[":
                    pos += 1
                if pos < len(buf) or eof:
                    break
                chunk = f.read(chunk_chars)
                eof = not chunk
                buf, pos = buf[pos:] + chunk, 0
            if pos >= len(buf) or buf[pos] == "]":
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                chunk = f.read(chunk_chars)
                eof = not chunk
                buf, pos = buf[pos:] + chunk, 0
                continue
            yield obj
            pos = end


def iter_rows(name: str, files: list[Path]):
    """Gera (índice_global, texto, meta) na ordem original do dataset."""
    idx = 0
    if name == "historinhas":
        for p in files:
            for obj in iter_json_array(p):
                meta = {k: obj.get(k) for k in ("titulo", "tema", "personagem", "moral", "cenario", "tonalidade")}
                yield idx, obj.get("texto") or "", meta
                idx += 1
    else:
        import pyarrow.parquet as pq
        for p in files:
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=20_000, columns=["text"]):
                for t in batch.column(0).to_pylist():
                    yield idx, t or "", {}
                    idx += 1


# --------------------------------------------------------------------------- #
# Limpeza e sorteio
# --------------------------------------------------------------------------- #
def normalize(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def sort_key(seed: int, idx: int) -> int:
    h = hashlib.blake2b(f"{seed}:{idx}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big")


def record(cfg: dict, name: str, split: str, idx: int, text: str, meta: dict) -> dict:
    rid = hashlib.md5(f"{cfg['repo']}:{split}:{idx}".encode()).hexdigest()
    return {
        "id": rid,
        "type": "historia",
        "text": text,
        "meta": {"publico": cfg["publico"], "split": split, "indice_original": idx, **meta},
        "source": cfg["repo"],
        "revision": cfg["revision"],
        "license": cfg["license"],
        "model": cfg["model"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--out", help="Pasta de saída (padrão: dataset_lab/data/<ext_...>)")
    ap.add_argument("--stages", help="Etapas cumulativas em MB (padrão por fonte; a última é o total)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--raw-dir", default=str(DATA / "_raw"), help="Onde guardar os arquivos baixados")
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--max-words", type=int, default=2000)
    ap.add_argument("--max-rep", type=float, default=0.30, help="Fração máxima de 4-gramas repetidos")
    ap.add_argument("--margin", type=float, default=1.15,
                    help="Quantos bytes a mais separar como candidatos, para cobrir os rejeitados")
    args = ap.parse_args()

    cfg = SOURCES[args.source]
    out = Path(args.out) if args.out else DATA / cfg["out"]
    stages = [float(x) for x in (args.stages or cfg["stages"]).split(",")]
    raw_dir = Path(args.raw_dir) / cfg["out"]
    t0 = time.time()

    # 1) download
    files = [download(cfg["repo"], cfg["revision"], p, raw_dir) for p in cfg["files"]]
    val_files = [download(cfg["repo"], cfg["revision"], p, raw_dir) for p in cfg["validation_files"]]

    writer = StagedWriter(str(out), stages)
    if writer.done and (out / "stats.json").exists():  # sem stats.json: a última rodada caiu no fim
        print(f"[ok] {out} já está completo ({writer.total_bytes / 1e6:,.1f} MB). Nada a fazer.")
        return
    target = writer.target_bytes
    already = writer.records  # numa retomada, estes voltam como "duplicata" e não contam

    # 2) passada 1: chave de sorteio e tamanho de cada texto
    print("[passada 1] medindo os textos ...", flush=True)
    keys: list[tuple[int, int, int]] = []
    total_bytes = 0
    for idx, text, _ in iter_rows(args.source, files):
        b = len(text.encode("utf-8"))
        total_bytes += b
        keys.append((sort_key(args.seed, idx), idx, b))
    n_total = len(keys)
    print(f"[passada 1] {n_total:,} textos, {total_bytes / 1e6:,.1f} MB no dataset", flush=True)
    keys.sort()
    cand: dict[int, int] = {}  # idx -> posição no sorteio
    acc = 0
    for pos, (_, idx, b) in enumerate(keys):
        if acc >= target * args.margin:
            break
        cand[idx] = pos
        acc += b
    del keys
    print(f"[sorteio] {len(cand):,} candidatos ({acc / 1e6:,.1f} MB) para um alvo de {target / 1e6:,.1f} MB",
          flush=True)

    # 3) passada 2: guarda só os candidatos, já limpos e filtrados
    print("[passada 2] lendo e filtrando os candidatos ...", flush=True)
    rejects: Counter = Counter()
    picked: list[tuple[int, dict, str] | None] = [None] * len(cand)
    for idx, text, meta in iter_rows(args.source, files):
        pos = cand.get(idx)
        if pos is None:
            continue
        text = normalize(text)
        why = basic_quality(text, min_words=args.min_words, max_words=args.max_words, max_rep=args.max_rep)
        if why:
            rejects[why] += 1
            continue
        picked[pos] = (idx, meta, text)

    # 4) grava na ordem do sorteio
    print("[gravando] ...", flush=True)
    dups = 0
    for item in picked:
        if writer.done:
            break
        if item is None:
            continue
        idx, meta, text = item
        if not writer.write(record(cfg, args.source, "train", idx, text, meta)):
            dups += 1
    writer.close()
    del picked

    if not writer.done:
        print(f"[aviso] só {writer.total_bytes / 1e6:,.1f} MB de {target / 1e6:,.1f} MB: "
              f"aumente --margin e rode de novo (continua de onde parou).", flush=True)

    # 5) validation (só TinyStories): avaliação externa, fora das etapas
    val_stats = None
    if val_files:
        vdir = out / "validation"
        vdir.mkdir(parents=True, exist_ok=True)
        n = vb = 0
        with open(vdir / "part-00000.jsonl", "w", encoding="utf-8") as f:
            for p in val_files:
                import pyarrow.parquet as pq
                for batch in pq.ParquetFile(p).iter_batches(batch_size=20_000, columns=["text"]):
                    for t in batch.column(0).to_pylist():
                        t = normalize(t or "")
                        if t:
                            f.write(json.dumps(record(cfg, args.source, "validation", n, t, {}),
                                               ensure_ascii=False) + "\n")
                            vb += len(t.encode("utf-8"))
                        n += 1
        val_stats = {"records": n, "text_bytes": vb}
        print(f"[validation] {n:,} contos, {vb / 1e6:,.1f} MB -> {vdir}", flush=True)

    stats = {
        "source": cfg["repo"],
        "revision": cfg["revision"],
        "license": cfg["license"],
        "publico": cfg["publico"],
        "seed": args.seed,
        "stages_mb": stages,
        "dataset_records": n_total,
        "dataset_text_bytes": total_bytes,
        "records": writer.records,
        "text_bytes": writer.total_bytes,
        "rejects": dict(rejects),
        "dup_exata": dups - already,
        "filtros": {"min_words": args.min_words, "max_words": args.max_words, "max_rep": args.max_rep},
        "validation": val_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] {writer.records:,} registros, {writer.total_bytes / 1e6:,.1f} MB de texto em {out}")
    print(f"     rejeitados: {dict(rejects)} | dup exata: {dups - already}")


if __name__ == "__main__":
    main()
