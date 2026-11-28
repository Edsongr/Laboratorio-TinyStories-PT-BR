#!/usr/bin/env python3
"""Gerador 1: dataset TinyStories PT-BR.

50% histórias infantis/juvenis + 50% fatos históricos em narrativas simples
(com diálogo e analogias). Grava em etapas cumulativas para o experimento
de quantidade de dados (250MB, 500MB, 1GB, 2GB, 2.5GB, 3GB).

Exemplo:
  python gen_tiny.py --model gemma3:27b-it-q8_0 --concurrency 7
"""
from __future__ import annotations

import argparse
import asyncio
import random
import re

import vocab as V
from common import (Job, StagedWriter, add_common_args, basic_quality, clean_text,
                    pick_category, run_generation)

SHARES = {"historia": 0.5, "fato_historico": 0.5}

SYSTEM_STORY = (
    "Você é um escritor brasileiro de livros infantis. Escreve em português do Brasil correto e natural, "
    "com vocabulário simples, frases curtas e uma sequência lógica de acontecimentos. "
    "Cada fala de personagem fica em um parágrafo próprio, começando com travessão (—). "
    "Responda SOMENTE com o texto da história: sem título, sem markdown, sem comentários antes ou depois."
)

SYSTEM_HISTORY = (
    "Você é um escritor brasileiro de livros de história para crianças e adolescentes. Explica fatos "
    "históricos reais em português do Brasil simples, com narrativa, diálogos curtos e analogias do dia a dia. "
    "Use apenas fatos amplamente conhecidos e corretos; se não tiver certeza de uma data, número ou nome, "
    "não cite. Cada fala fica em um parágrafo próprio, começando com travessão (—). Responda SOMENTE com o texto: sem título, sem markdown, sem comentários antes ou depois."
)


def _weighted(rng, items, idx_weight=-1):
    return rng.choices(items, weights=[it[idx_weight] for it in items])[0]


def _characters(rng: random.Random) -> list[str]:
    n = rng.choices([1, 2, 3, 4], weights=[0.2, 0.45, 0.25, 0.1])[0]
    chars = []
    names = rng.sample(V.NAMES, k=n)
    for name in names:
        if rng.random() < 0.3:
            sp = rng.choice(V.ANIMAL_SPECIES)
            chars.append(f"{sp} {'chamada' if sp.startswith('uma ') else 'chamado'} {rng.choice(V.PET_NAMES)}")
        else:
            chars.append(name)
    return chars


def _stem(word: str) -> str:
    w = word.lower().replace("-", " ").split()[0]
    return w[: max(3, len(w) - 2)]


DIALOGUE_RE = re.compile(r'^\s*[—–-]\s*\S|["“”«»]', re.M)


def postprocess(text: str) -> str:
    return clean_text(text, drop_title=True)


def make_validator(category: str, meta: dict):
    """Reconstrói o validador só a partir dos metadados (usado também pelo modo batch)."""
    _, wmin, wmax, _ = next(x for x in V.LENGTHS if x[0] == meta["tamanho"])
    stem = _stem(meta["palavras"][0]) if category == "historia" else None
    # diálogo foi pedido? (fatos históricos sempre pedem; histórias, pela característica ou pelo estilo)
    want_dialogue = (category == "fato_historico" or "diálogo" in meta.get("caracteristicas", [])
                     or "diálogo" in meta.get("estilo", ""))

    def validate(text: str) -> str | None:
        r = basic_quality(text, min_words=int(wmin * 0.6), max_words=int(wmax * 1.6), max_rep=0.2)
        if r:
            return r
        if stem and stem not in text.lower():
            return "sem_palavra_obrigatoria"
        if want_dialogue and not DIALOGUE_RE.search(text):
            return "dialogo_sem_marcacao"
        return None

    return validate


def make_story(rng: random.Random) -> Job:
    noun, verb, adj = rng.choice(V.NOUNS), rng.choice(V.VERBS), rng.choice(V.ADJECTIVES)
    audience, aud_rule, _ = _weighted(rng, V.AUDIENCES)
    length_label, wmin, wmax, _ = _weighted(rng, V.LENGTHS)
    chars = _characters(rng)
    setting = rng.choice(V.SETTINGS)
    tone = rng.choice(V.TONES)
    style = rng.choice(V.STORY_STYLES)
    feats = rng.sample(list(V.FEATURES), k=rng.choices([1, 2, 3], weights=[0.35, 0.45, 0.2])[0])
    conflict = rng.choice(V.CONFLICTS) if rng.random() < 0.6 else None
    ending = "triste ou agridoce" if "final triste" in feats else rng.choice(V.ENDINGS)

    lines = [
        f"Escreva uma história original para {audience}.",
        f"Linguagem: {aud_rule}.",
        f'Use obrigatoriamente o verbo "{verb}", o substantivo "{noun}" e o adjetivo "{adj}" '
        "(pode conjugar e flexionar).",
        f"Personagens: {', '.join(chars)}.",
        f"Cenário: {setting}.",
        f"Tom: {tone}.",
        f"Estilo: {style}.",
    ]
    if conflict:
        lines.append(f"Problema que o personagem principal enfrenta: {conflict}.")
    feat_txt = [V.FEATURES[f] for f in feats if f != "final triste"]
    if feat_txt:
        lines.append("Faça com que " + "; ".join(feat_txt) + ".")
    lines.append(f"Final: {ending}.")
    lines.append(f"Tamanho: história {length_label}, entre {wmin} e {wmax} palavras.")
    lines.append("A história precisa ter começo, meio e fim, e cada acontecimento deve ter um motivo claro.")

    meta = {"publico": audience, "tamanho": length_label, "palavras": [noun, verb, adj],
            "personagens": chars, "cenario": setting, "tom": tone, "estilo": style,
            "caracteristicas": feats, "conflito": conflict, "final": ending}
    return Job("historia", SYSTEM_STORY, "\n".join(lines), meta,
               max_tokens=int(wmax * 2.2) + 120,
               postprocess=postprocess, validate=make_validator("historia", meta))


def make_history(rng: random.Random) -> Job:
    topic = rng.choice(V.HISTORY_TOPICS)
    angle = rng.choice(V.HISTORY_ANGLES)
    style = rng.choice(V.HISTORY_STYLES)
    audience, aud_rule, _ = _weighted(rng, V.AUDIENCES[1:])  # 6+ anos
    length_label, wmin, wmax, _ = _weighted(rng, V.LENGTHS[1:])
    analogy = rng.choice(V.ANALOGY_DOMAINS)
    tone = rng.choice(["curioso", "alegre", "calmo", "emocionante", "inspirador", "divertido"])
    noun = rng.choice(V.NOUNS)

    lines = [
        f"Escreva um texto que ensine sobre: {topic}.",
        f"Foco: {angle}.",
        f"Público: {audience}. Linguagem: {aud_rule}.",
        f"Formato: {style}.",
        "Use diálogos simples (com travessão —) entre os personagens.",
        f"Explique as ideias difíceis com pelo menos uma analogia ligada a {analogy}.",
        f'Se couber naturalmente, use a palavra "{noun}".',
        f"Tom: {tone}.",
        f"Tamanho: entre {wmin} e {wmax} palavras.",
        "Mostre a causa e a consequência dos acontecimentos. Os fatos históricos devem ser verdadeiros.",
    ]

    meta = {"tema": topic, "foco": angle, "formato": style, "publico": audience,
            "tamanho": length_label, "analogia": analogy, "tom": tone, "palavra": noun}
    return Job("fato_historico", SYSTEM_HISTORY, "\n".join(lines), meta,
               max_tokens=int(wmax * 2.2) + 120,
               postprocess=postprocess, validate=make_validator("fato_historico", meta))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p, out="/workspace/data/tiny", stages="250,500,1000,2000,2500,3000",
                    concurrency=10, max_hours=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    stages = [float(s) for s in args.stages.split(",")]
    writer = StagedWriter(args.out, stages, shard_mb=args.shard_mb)

    def make_job() -> Job:
        cat = pick_category(writer, SHARES, rng)
        return make_story(rng) if cat == "historia" else make_history(rng)

    asyncio.run(run_generation(args=args, writer=writer, make_job=make_job))


if __name__ == "__main__":
    main()
