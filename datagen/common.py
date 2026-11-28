"""Utilitários compartilhados pelos geradores de dados.

- LLMClient: fala com o Ollama (/api/chat) ou com qualquer servidor compatível
  com OpenAI (vLLM, llama.cpp server...) via /v1/chat/completions.
- StagedWriter: grava JSONL em etapas cumulativas (250MB, 500MB, 1GB...),
  com retomada automática e deduplicação exata.
- run_generation: laço assíncrono com N workers, estatísticas e parada limpa.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import signal
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import os

import httpx

GEMINI_URL = "https://generativelanguage.googleapis.com"


def gemini_body(system: str, user: str, *, max_tokens: int, temperature: float, top_p: float,
                thinking_level: str | None, json_mode: bool = False) -> dict:
    """Corpo de requisição generateContent (REST). Usado no modo online e no batch."""
    gen = {"temperature": temperature, "topP": top_p,
           # no Gemini o limite de saída inclui os tokens de "thinking": damos uma folga
           "maxOutputTokens": max_tokens + 256}
    if thinking_level:
        gen["thinkingConfig"] = {"thinkingLevel": thinking_level.upper()}
    if json_mode:
        gen["responseMimeType"] = "application/json"
    return {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen}


def gemini_parse(d: dict) -> tuple[str, int, int, bool, str]:
    """Retorna (texto, tokens_saida_cobrados, tokens_entrada, truncado, finish_reason)."""
    um = d.get("usageMetadata") or {}
    out_tok = int(um.get("candidatesTokenCount") or 0) + int(um.get("thoughtsTokenCount") or 0)
    in_tok = int(um.get("promptTokenCount") or 0)
    cands = d.get("candidates") or []
    if not cands:
        return "", out_tok, in_tok, False, "SEM_CANDIDATO"
    c = cands[0]
    parts = (c.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    fr = c.get("finishReason", "")
    return text, out_tok, in_tok, fr == "MAX_TOKENS", fr


# --------------------------------------------------------------------------- #
# Cliente LLM
# --------------------------------------------------------------------------- #
class LLMClient:
    def __init__(self, base_url: str, model: str, backend: str = "ollama",
                 timeout: float = 900.0, think: bool | None = None,
                 keep_alive: str = "24h", api_key: str = "EMPTY"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.backend = backend
        self.think = think
        self.extra: dict = {}   # campos extras no payload (API OpenAI), ex. reasoning_effort
        self.keep_alive = keep_alive
        self.api_key = api_key
        self.thinking_level: str | None = None   # só Gemini
        self.tokens_in = 0
        self.tokens_out = 0
        if backend == "gemini":
            self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            if not self.api_key:
                raise SystemExit("Defina a variável de ambiente GEMINI_API_KEY antes de usar --backend gemini")
            if "11434" in self.base_url or not self.base_url.startswith("http"):
                self.base_url = GEMINI_URL
        limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=30.0), limits=limits)

    async def close(self):
        await self.http.aclose()

    async def chat(self, system: str, user: str, *, max_tokens: int, temperature: float,
                   top_p: float, num_ctx: int, repeat_penalty: float,
                   json_mode: bool = False) -> tuple[str, int, bool]:
        """Retorna (texto, tokens_gerados, truncado_por_limite)."""
        if self.backend == "gemini":
            return await self._chat_gemini(system, user, max_tokens=max_tokens, temperature=temperature,
                                           top_p=top_p, json_mode=json_mode)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.backend == "ollama":
            payload = {
                "model": self.model,
                "messages": msgs,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": max_tokens,
                    "num_ctx": num_ctx,
                    "repeat_penalty": repeat_penalty,
                },
            }
            if self.think is not None:
                payload["think"] = self.think
            if json_mode:
                payload["format"] = "json"
            r = await self.http.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            d = r.json()
            text = d.get("message", {}).get("content", "") or ""
            return text, int(d.get("eval_count") or 0), d.get("done_reason") == "length"

        payload = {
            "model": self.model,
            "messages": msgs,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if repeat_penalty and repeat_penalty != 1.0:
            payload["repetition_penalty"] = repeat_penalty  # extensão do vLLM
        payload.update(self.extra)
        r = await self.http.post(f"{self.base_url}/v1/chat/completions", json=payload,
                                 headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        d = r.json()
        ch = d["choices"][0]
        text = ch.get("message", {}).get("content", "") or ""
        ntok = int((d.get("usage") or {}).get("completion_tokens") or 0)
        self.tokens_in += int((d.get("usage") or {}).get("prompt_tokens") or 0)
        self.tokens_out += ntok
        return text, ntok, ch.get("finish_reason") == "length"

    async def _chat_gemini(self, system, user, *, max_tokens, temperature, top_p, json_mode):
        body = gemini_body(system, user, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                           thinking_level=self.thinking_level, json_mode=json_mode)
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        r = await self.http.post(url, json=body, headers={"x-goog-api-key": self.api_key})
        if r.status_code == 400 and self.thinking_level and "thinking" in r.text.lower():
            print(f"[aviso] o modelo recusou thinkingLevel={self.thinking_level}; seguindo sem esse campo. "
                  f"Resposta: {r.text[:200]}", flush=True)
            self.thinking_level = None
            return await self._chat_gemini(system, user, max_tokens=max_tokens, temperature=temperature,
                                           top_p=top_p, json_mode=json_mode)
        if r.status_code >= 400:
            raise httpx.HTTPStatusError(f"HTTP {r.status_code}: {r.text[:300]}", request=r.request, response=r)
        text, out_tok, in_tok, truncated, _ = gemini_parse(r.json())
        self.tokens_in += in_tok
        self.tokens_out += out_tok
        return text, out_tok, truncated


# --------------------------------------------------------------------------- #
# Limpeza e filtros de qualidade
# --------------------------------------------------------------------------- #
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
PREAMBLE_RE = re.compile(
    r"^\s*(claro|certo|com certeza|aqui está|aqui estão|aqui vai|segue|ok|perfeito|que legal)\b[^\n]*\n",
    re.I)
TRAILER_RE = re.compile(
    r"\n\s*(espero que (tenha|você|goste)|gostou d[ao] (história|texto|poema|letra|música)|"
    r"se quiser,? (posso|eu posso)|posso (escrever|fazer|criar)|nota:|observação:|obs\.?:)[^\n]*$",
    re.I)
FOREIGN_SCRIPT_RE = re.compile(r"[Ѐ-ӿ؀-ۿ぀-ヿ一-鿿가-힯]")
WORD_RE = re.compile(r"[a-zà-öø-ÿ']+", re.I)

PT_STOP = {"de", "que", "não", "uma", "um", "com", "para", "o", "a", "e", "é", "ele", "ela", "em",
           "se", "na", "no", "do", "da", "mas", "por", "como", "os", "as", "seu", "sua", "muito",
           "foi", "era", "eu", "você", "eles", "elas", "dos", "das", "ao", "lá", "já", "tão", "meu",
           "minha", "nos", "nas", "pra", "quando", "mais", "tudo", "isso", "esse", "essa"}
EN_STOP = {"the", "and", "is", "was", "of", "to", "it", "you", "that", "he", "she", "with",
           "for", "they", "this", "are", "were", "have", "has", "his", "her"}


def clean_text(t: str, drop_title: bool = False) -> str:
    t = THINK_RE.sub("", t).replace("\r\n", "\n").strip()
    for _ in range(2):
        t = PREAMBLE_RE.sub("", t, count=1).lstrip()
    for _ in range(3):
        t = TRAILER_RE.sub("", t).rstrip()
    t = re.sub(r"\*\*|__", "", t)                         # negrito markdown
    t = re.sub(r"^\s*#{1,6}\s*", "", t, flags=re.M)        # títulos markdown
    t = re.sub(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$", "", t, flags=re.M)  # linhas separadoras
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    if drop_title:
        lines = t.split("\n")
        if len(lines) > 2:
            first = lines[0].strip()
            first_l = first.lower()
            looks_title = (first_l.startswith("título") or
                           (len(first) < 80 and not re.search(r"[.!?…:\"”»]$", first) and lines[1].strip() == ""))
            if looks_title:
                t = "\n".join(lines[1:]).strip()
    return t


def words_of(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def repetition_ratio(words: list[str], n: int = 4) -> float:
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def basic_quality(text: str, *, min_words: int, max_words: int, max_rep: float) -> str | None:
    """Retorna o motivo da rejeição ou None se o texto passou."""
    if not text:
        return "vazio"
    ws = words_of(text)
    n = len(ws)
    if n < min_words:
        return "curto"
    if n > max_words:
        return "longo"
    if FOREIGN_SCRIPT_RE.search(text):
        return "alfabeto_estrangeiro"
    pt = sum(w in PT_STOP for w in ws) / n
    en = sum(w in EN_STOP for w in ws) / n
    if pt < 0.15 or en > 0.03:
        return "idioma"
    if repetition_ratio(ws) > max_rep:
        return "repeticao"
    if "como modelo de linguagem" in text.lower() or "como uma ia" in text.lower():
        return "meta_ia"
    return None


def text_hash(text: str) -> int:
    norm = re.sub(r"\W+", " ", text.lower()).strip()
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "big")


# --------------------------------------------------------------------------- #
# Escrita em etapas
# --------------------------------------------------------------------------- #
def fmt_mb(mb: float) -> str:
    return f"{mb / 1000:g}GB" if mb >= 1000 else f"{mb:g}MB"


class StagedWriter:
    """Grava em out/stage_XX_<de>-<até>/part-NNNNN.jsonl.

    Cada etapa contém só o incremento. Para treinar com "1GB", use as pastas
    stage_01 + stage_02 + stage_03 (cumulativo). O tamanho contado é o do campo
    `text` em UTF-8 (não conta o JSON nem o prompt).
    """

    def __init__(self, out_dir: str, stages_mb: list[float], shard_mb: int = 64):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.stages = sorted(stages_mb)
        self.stage_limits = [int(s * 1_000_000) for s in self.stages]
        self.shard_bytes = shard_mb * 1_000_000
        self.total_bytes = 0
        self.records = 0
        self.cat_bytes: dict[str, int] = defaultdict(int)
        self.cat_records: dict[str, int] = defaultdict(int)
        self.seen: set[int] = set()
        self._fh = None
        self._fh_stage: int | None = None
        self._fh_bytes = 0
        self._load_existing()

    @property
    def target_bytes(self) -> int:
        return self.stage_limits[-1]

    def stage_dir(self, i: int) -> Path:
        lo = 0 if i == 0 else self.stages[i - 1]
        return self.out / f"stage_{i + 1:02d}_{fmt_mb(lo)}-{fmt_mb(self.stages[i])}"

    def current_stage(self) -> int | None:
        for i, lim in enumerate(self.stage_limits):
            if self.total_bytes < lim:
                return i
        return None

    @property
    def done(self) -> bool:
        return self.current_stage() is None

    def _load_existing(self):
        files = sorted(self.out.glob("stage_*/part-*.jsonl"))
        if not files:
            return
        print(f"[retomada] lendo {len(files)} arquivos existentes em {self.out} ...", flush=True)
        for p in files:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # última linha truncada por queda
                    t = rec.get("text") or ""
                    if not t:
                        continue
                    self.seen.add(text_hash(t))
                    b = len(t.encode("utf-8"))
                    self.total_bytes += b
                    self.records += 1
                    cat = rec.get("type", "?")
                    self.cat_bytes[cat] += b
                    self.cat_records[cat] += 1
        print(f"[retomada] {self.records:,} registros, {self.total_bytes / 1e6:,.1f} MB de texto", flush=True)

    def is_dup(self, text: str) -> bool:
        return text_hash(text) in self.seen

    def _open(self, stage: int):
        if self._fh is not None:
            self._fh.close()
        if self._fh_stage is not None and self._fh_stage != stage:
            (self.stage_dir(self._fh_stage) / "_COMPLETO").write_text(
                f"{self.records} registros, {self.total_bytes} bytes\n")
        d = self.stage_dir(stage)
        d.mkdir(parents=True, exist_ok=True)
        idx = len(list(d.glob("part-*.jsonl")))
        self._fh = open(d / f"part-{idx:05d}.jsonl", "a", encoding="utf-8")
        self._fh_stage = stage
        self._fh_bytes = 0

    def write(self, rec: dict) -> bool:
        text = rec["text"]
        h = text_hash(text)
        if h in self.seen:
            return False
        st = self.current_stage()
        if st is None:
            return False
        if self._fh is None or self._fh_stage != st or self._fh_bytes >= self.shard_bytes:
            self._open(st)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        self._fh.write(line)
        self._fh.flush()
        self._fh_bytes += len(line.encode("utf-8"))
        b = len(text.encode("utf-8"))
        self.seen.add(h)
        self.total_bytes += b
        self.records += 1
        self.cat_bytes[rec["type"]] += b
        self.cat_records[rec["type"]] += 1
        if self.done and self._fh_stage is not None:
            (self.stage_dir(self._fh_stage) / "_COMPLETO").write_text(
                f"{self.records} registros, {self.total_bytes} bytes\n")
        return True

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def pick_category(writer: StagedWriter, shares: dict[str, float], rng: random.Random) -> str:
    """Sorteia a categoria mantendo a proporção (em bytes) próxima do alvo."""
    cats, weights = zip(*shares.items())
    if writer.total_bytes < 5_000_000 or rng.random() < 0.3:
        return rng.choices(cats, weights=weights)[0]
    total = max(writer.total_bytes, 1)
    deficit = {c: shares[c] - writer.cat_bytes.get(c, 0) / total for c in cats}
    return max(deficit, key=deficit.get)


# --------------------------------------------------------------------------- #
# Laço de geração
# --------------------------------------------------------------------------- #
@dataclass
class Job:
    category: str
    system: str
    user: str
    meta: dict
    max_tokens: int
    postprocess: Callable[[str], str]
    validate: Callable[[str], str | None]


@dataclass
class Stats:
    start: float = field(default_factory=time.time)
    start_bytes: int = 0
    tokens: int = 0
    requests: int = 0
    accepted: int = 0
    errors: int = 0
    rejects: Counter = field(default_factory=Counter)


def add_common_args(p: argparse.ArgumentParser, *, out: str, stages: str, concurrency: int,
                    max_hours: float):
    p.add_argument("--backend", choices=["ollama", "vllm", "openai", "gemini"], default="ollama",
                   help="ollama = /api/chat | vllm (ou openai) = servidor LOCAL compatível | "
                        "gemini = API paga do Google (precisa de GEMINI_API_KEY)")
    p.add_argument("--base-url", default="http://127.0.0.1:11434")
    p.add_argument("--model", default="gemma3:27b-it-q8_0")
    p.add_argument("--out", default=out)
    p.add_argument("--stages", default=stages,
                   help="Etapas cumulativas em MB, separadas por vírgula. A última é o alvo final.")
    p.add_argument("--concurrency", type=int, default=concurrency,
                   help="Requisições simultâneas (some os dois geradores ≈ OLLAMA_NUM_PARALLEL)")
    p.add_argument("--max-hours", type=float, default=max_hours, help="0 = sem limite de tempo")
    p.add_argument("--max-records", type=int, default=0, help="Para depois de N aceitos (teste)")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repeat-penalty", type=float, default=1.1)
    p.add_argument("--num-ctx", type=int, default=2048)
    p.add_argument("--think", choices=["auto", "on", "off"], default="auto",
                   help="Para modelos com raciocínio (qwen3 etc.) use off. 'auto' não envia o campo.")
    p.add_argument("--shard-mb", type=int, default=64)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--report-every", type=int, default=30, help="Segundos entre relatórios")
    p.add_argument("--dry-run", action="store_true", help="Só imprime 3 prompts de exemplo")
    p.add_argument("--api-key-env", default=None,
                   help="Nome da variável de ambiente com a chave da API (backend vllm/openai), ex.: RUNPOD_API_KEY")
    g = p.add_argument_group("API paga (gemini)")
    g.add_argument("--thinking-level", default="minimal",
                   help="Gemini: minimal|low|medium|high|none. 'Thinking' é cobrado como saída; minimal = mais barato")
    g.add_argument("--max-cost-usd", type=float, default=0,
                   help="Para quando o gasto TOTAL desta pasta de saída chegar a esse valor (0 = sem limite)")
    g.add_argument("--price-in", type=float, default=0.30, help="US$ por 1M tokens de entrada")
    g.add_argument("--price-out", type=float, default=2.50, help="US$ por 1M tokens de saída (inclui thinking)")


def build_client(args) -> LLMClient:
    think = {"auto": None, "on": True, "off": False}[args.think]
    c = LLMClient(args.base_url, args.model, backend=args.backend, think=think)
    if getattr(args, "api_key_env", None):
        key = os.environ.get(args.api_key_env, "")
        if not key:
            raise SystemExit(f"A variável de ambiente {args.api_key_env} está vazia")
        c.api_key = key
    if args.backend == "gemini" and args.thinking_level.lower() != "none":
        c.thinking_level = args.thinking_level
    return c


class CostLedger:
    """Acumula o gasto com API paga em <out>/custo_api.json, somando todas as execuções."""

    def __init__(self, out: Path, price_in: float, price_out: float, budget: float):
        self.path = out / "custo_api.json"
        self.price_in, self.price_out, self.budget = price_in, price_out, budget
        self.prev = {"usd": 0.0, "tokens_in": 0, "tokens_out": 0}
        if self.path.exists():
            try:
                self.prev.update(json.loads(self.path.read_text()))
            except (json.JSONDecodeError, OSError):
                pass
        self.client: LLMClient | None = None

    def run_usd(self) -> float:
        c = self.client
        return (c.tokens_in * self.price_in + c.tokens_out * self.price_out) / 1e6 if c else 0.0

    def total_usd(self) -> float:
        return self.prev["usd"] + self.run_usd()

    def over_budget(self) -> bool:
        return self.budget > 0 and self.total_usd() >= self.budget

    def save(self):
        c = self.client
        data = {"usd": self.total_usd(),
                "tokens_in": self.prev["tokens_in"] + (c.tokens_in if c else 0),
                "tokens_out": self.prev["tokens_out"] + (c.tokens_out if c else 0),
                "price_in": self.price_in, "price_out": self.price_out, "atualizado": time.strftime("%F %T")}
        try:
            self.path.write_text(json.dumps(data, indent=2))
        except OSError:
            pass


def _fmt_dur(s: float) -> str:
    s = int(max(s, 0))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return (f"{d}d " if d else "") + f"{h:02d}:{m:02d}:{s:02d}"


def _report(stats: Stats, writer: StagedWriter, out: Path, final: bool = False,
            ledger: "CostLedger | None" = None):
    el = time.time() - stats.start
    new_bytes = writer.total_bytes - stats.start_bytes
    bps = new_bytes / el if el > 0 else 0
    tps = stats.tokens / el if el > 0 else 0
    remaining = writer.target_bytes - writer.total_bytes
    eta = remaining / bps if bps > 0 else float("inf")
    pct = 100 * writer.total_bytes / writer.target_bytes
    total = max(writer.total_bytes, 1)
    cats = " ".join(f"{c}={100 * b / total:.0f}%" for c, b in sorted(writer.cat_bytes.items()))
    acc_rate = 100 * stats.accepted / stats.requests if stats.requests else 0
    st = writer.current_stage()
    stage_s = writer.stage_dir(st).name if st is not None else "CONCLUÍDO"
    line = (f"[{time.strftime('%H:%M:%S')}] {'FINAL ' if final else ''}"
            f"{writer.total_bytes / 1e6:,.1f}/{writer.target_bytes / 1e6:,.0f} MB ({pct:.2f}%) | "
            f"{writer.records:,} docs | {tps:,.0f} tok/s | {bps * 3600 / 1e6:,.1f} MB/h | "
            f"aceitos {acc_rate:.0f}% | erros {stats.errors} | ETA {_fmt_dur(eta) if eta != float('inf') else '?'} | "
            f"{stage_s} | {cats}")
    if ledger is not None:
        ledger.save()
        new_docs = max(stats.accepted, 1)
        line += (f" | custo ${ledger.total_usd():.2f}"
                 + (f"/${ledger.budget:.2f}" if ledger.budget > 0 else "")
                 + f" (${1000 * ledger.run_usd() / new_docs:.2f}/mil docs aceitos)")
    if stats.rejects:
        line += " | rejeitados: " + ", ".join(f"{k}={v}" for k, v in stats.rejects.most_common())
    print(line, flush=True)
    if not final and stats.requests >= 200 and stats.accepted < stats.requests * 0.05:
        print("[AVISO] menos de 5% dos textos estão sendo aceitos. Veja os motivos acima e rode "
              "'python amostra.py <saida> --rejeitados' para ver exemplos.", flush=True)
    try:
        (out / "stats.json").write_text(json.dumps({
            "elapsed_s": el, "text_bytes": writer.total_bytes, "records": writer.records,
            "target_bytes": writer.target_bytes, "tokens_this_run": stats.tokens,
            "tok_per_s": tps, "mb_per_hour": bps * 3600 / 1e6, "eta_s": None if eta == float("inf") else eta,
            "requests": stats.requests, "accepted": stats.accepted, "errors": stats.errors,
            "rejects": dict(stats.rejects), "cat_bytes": dict(writer.cat_bytes),
            "cat_records": dict(writer.cat_records),
        }, ensure_ascii=False, indent=2))
    except OSError:
        pass


async def run_generation(*, args, writer: StagedWriter, make_job: Callable[[], Job]):
    out = Path(args.out)
    if args.dry_run:
        for _ in range(3):
            j = make_job()
            print("=" * 80, f"\n[{j.category}] max_tokens={j.max_tokens}\nSYSTEM:\n{j.system}\n\nUSER:\n{j.user}\n")
        return

    client = build_client(args)
    ledger = None
    if args.backend == "gemini" or args.max_cost_usd > 0:
        ledger = CostLedger(out, args.price_in, args.price_out, args.max_cost_usd)
        ledger.client = client
        print(f"[custo] já gasto nesta pasta: ${ledger.prev['usd']:.2f}"
              + (f" | limite: ${args.max_cost_usd:.2f}" if args.max_cost_usd > 0 else " | SEM limite (use --max-cost-usd)"),
              flush=True)
        if ledger.over_budget():
            print("[custo] limite já atingido; nada a fazer.", flush=True)
            await client.close()
            return
    stats = Stats(start_bytes=writer.total_bytes)
    deadline = time.time() + args.max_hours * 3600 if args.max_hours > 0 else None
    stop = asyncio.Event()
    rng = random.Random()
    rejects_fh = open(out / "rejeitados_amostra.jsonl", "a", encoding="utf-8")
    gen_kwargs = dict(temperature=args.temperature, top_p=args.top_p,
                      num_ctx=args.num_ctx, repeat_penalty=args.repeat_penalty)

    # Checagem de conexão, com novas tentativas (endpoints serverless podem dar 502/503 ao acordar)
    for tentativa in range(1, 13):
        try:
            await client.chat("Responda só com 'ok'.", "ok?", max_tokens=5, **gen_kwargs)
            break
        except Exception as e:  # noqa: BLE001
            espera = min(10 * tentativa, 60)
            print(f"[erro] conexão com {args.base_url} ({args.model}) falhou na tentativa {tentativa}/12: "
                  f"{str(e)[:160]} — tentando de novo em {espera}s", flush=True)
            if tentativa == 12:
                await client.close()
                sys.exit(1)
            await asyncio.sleep(espera)

    def should_stop() -> bool:
        if stop.is_set() or writer.done:
            return True
        if deadline and time.time() >= deadline:
            print("[info] limite de horas atingido", flush=True)
            return True
        if args.max_records and stats.accepted >= args.max_records:
            return True
        if ledger is not None and ledger.over_budget():
            if not stop.is_set():
                print(f"[custo] limite de ${ledger.budget:.2f} atingido, encerrando", flush=True)
                stop.set()
            return True
        return False

    async def worker():
        backoff = 1.0
        while not should_stop():
            job = make_job()
            stats.requests += 1
            try:
                raw, ntok, truncated = await client.chat(job.system, job.user,
                                                         max_tokens=job.max_tokens, **gen_kwargs)
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                stats.errors += 1
                if stats.errors <= 20 or stats.errors % 100 == 0:
                    print(f"[erro] {type(e).__name__}: {e} (aguardando {backoff:.0f}s)", flush=True)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            stats.tokens += ntok
            text = job.postprocess(raw)
            reason = "truncado" if truncated else job.validate(text)
            if reason is None and writer.is_dup(text):
                reason = "duplicata"
            if reason:
                stats.rejects[reason] += 1
                if rng.random() < 0.05:
                    rejects_fh.write(json.dumps({"reason": reason, "type": job.category,
                                                 "prompt": job.user, "raw": raw}, ensure_ascii=False) + "\n")
                    rejects_fh.flush()
                continue
            rec = {
                "id": uuid.uuid4().hex,
                "type": job.category,
                "text": text,
                "meta": job.meta,
                "prompt": job.user,
                "model": args.model,
                "ts": int(time.time()),
            }
            if writer.write(rec):
                stats.accepted += 1

    async def reporter():
        while True:
            await asyncio.sleep(args.report_every)
            _report(stats, writer, out, ledger=ledger)

    loop = asyncio.get_running_loop()
    workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    rep = asyncio.create_task(reporter())

    def on_signal():
        print("\n[info] sinal recebido, encerrando (os registros já gravados estão salvos)...", flush=True)
        stop.set()
        for w in workers:
            w.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, on_signal)
        except NotImplementedError:
            pass

    print(f"[início] modelo={args.model} backend={args.backend} concorrência={args.concurrency} "
          f"alvo={writer.target_bytes / 1e6:,.0f} MB saída={out}", flush=True)
    await asyncio.gather(*workers, return_exceptions=True)
    rep.cancel()
    _report(stats, writer, out, final=True, ledger=ledger)
    writer.close()
    rejects_fh.close()
    await client.close()
