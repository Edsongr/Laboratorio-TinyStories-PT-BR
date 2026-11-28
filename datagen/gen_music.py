#!/usr/bin/env python3
"""Gerador 2: letras de música, poemas e poesias em PT-BR.

- Letras de música: 65% (requisito: >= 60%). Contam uma história com lógica,
  têm pelo menos 2 estrofes + 1 refrão, e a maioria tem refrão rimado.
- Poemas (formas fixas): 20%.
- Poesias (formas livres): 15%.
Esquemas de rima variam entre [ABC], [ABAB], [AABB], [ABCC].

Por padrão roda por 24h ou até 30GB, o que vier primeiro.

Exemplo:
  python gen_music.py --model gemma3:27b-it-q8_0 --concurrency 5 --max-hours 24
"""
from __future__ import annotations

import argparse
import asyncio
import random
import re

import vocab as V
import vocab_music as M
from common import (Job, StagedWriter, add_common_args, basic_quality, clean_text,
                    pick_category, run_generation)

SHARES = {"letra": 0.65, "poema": 0.20, "poesia": 0.15}

SYSTEM_SONG = (
    "Você é um compositor brasileiro experiente. Escreve letras de música originais em português do Brasil, "
    "com rimas bem feitas, ritmo natural e uma história com começo, meio e fim. "
    "Responda SOMENTE no formato pedido: sem markdown, sem acordes, sem comentários antes ou depois."
)

SYSTEM_POEM = (
    "Você é um poeta brasileiro. Escreve poemas originais em português do Brasil, com imagens claras, "
    "linguagem acessível e atenção ao ritmo e às rimas pedidas. "
    "Responda SOMENTE no formato pedido: sem markdown, sem comentários antes ou depois."
)

FORMAT_RULE = ("Formato da resposta: na primeira linha escreva 'Título: ' seguido do título; "
               "deixe uma linha em branco e depois escreva o texto.")


def _scheme_desc(code: str) -> str:
    return f"[{code}] — {M.RHYME_SCHEMES[code]}"


def make_song(rng: random.Random) -> Job:
    genre, theme, mood, pov = (rng.choice(M.GENRES), rng.choice(M.THEMES),
                               rng.choice(M.MOODS), rng.choice(M.POVS))
    structure = rng.choice(M.SONG_STRUCTURES)
    verse_scheme = rng.choice(list(M.RHYME_SCHEMES))
    reps = rng.choice([1, 2])
    verse_lines = len(verse_scheme) * reps
    rhymed_chorus = rng.random() < 0.85
    chorus_scheme = rng.choice(["AABB", "ABAB", "ABCC"]) if rhymed_chorus else "ABC"
    chorus_lines = len(chorus_scheme)
    word = rng.choice(V.NOUNS)
    n_verses = sum(s.startswith("Verso") for s in structure)

    lines = [
        "Escreva a letra de uma música original.",
        f"Gênero: {genre}. Tema: {theme}. Clima: {mood}. Ponto de vista: {pov}.",
        "A letra deve contar uma história com lógica: cada estrofe continua a anterior, "
        "e o refrão resume a ideia central.",
        "Estrutura (marque cada seção entre colchetes, exatamente assim): "
        + ", ".join(f"[{s}]" for s in structure) + ".",
        f"Cada [Verso] tem {verse_lines} versos com esquema de rima {_scheme_desc(verse_scheme)}"
        + ((" (dois blocos de 3 versos)" if verse_scheme == "ABC" else " (repita o padrão com rimas novas)")
           if reps == 2 else "") + ".",
        f"O [Refrão] tem {chorus_lines} versos com esquema de rima {_scheme_desc(chorus_scheme)}. "
        "Ele é fácil de cantar e se repete igual sempre que aparecer.",
        f'Use em algum momento a palavra "{word}".',
        "Use português do Brasil natural e evite clichês muito repetidos.",
        FORMAT_RULE,
    ]

    def validate(text: str) -> str | None:
        r = basic_quality(text, min_words=70, max_words=650, max_rep=0.55)
        if r:
            return r
        if not text.lower().startswith("título"):
            return "sem_titulo"
        if not re.search(r"\[\s*refr[ãa]o", text, re.I):
            return "sem_refrao"
        if len(re.findall(r"\[\s*verso", text, re.I)) < min(2, n_verses):
            return "poucas_estrofes"
        return None

    meta = {"genero": genre, "tema": theme, "clima": mood, "ponto_de_vista": pov,
            "estrutura": structure, "rima_verso": verse_scheme, "versos_por_estrofe": verse_lines,
            "rima_refrao": chorus_scheme, "refrao_rimado": rhymed_chorus, "palavra": word}
    return Job("letra", SYSTEM_SONG, "\n".join(lines), meta, max_tokens=1000,
               postprocess=clean_text, validate=validate)


def make_poem(rng: random.Random) -> Job:
    form, form_desc, uses_scheme = rng.choice(M.POEM_FORMS)
    theme, mood = rng.choice(M.THEMES), rng.choice(M.MOODS)
    word = rng.choice(V.NOUNS)
    scheme = rng.choice(list(M.RHYME_SCHEMES)) if uses_scheme else None

    lines = [f"Escreva um poema original em forma de {form}, {form_desc}.",
             f"Tema: {theme}. Clima: {mood}."]
    if scheme:
        if scheme == "ABC":
            lines.append(f"Esquema de rima: {_scheme_desc(scheme)}. Neste caso use estrofes de 3 versos.")
        else:
            lines.append(f"Esquema de rima de cada estrofe: {_scheme_desc(scheme)}.")
    if form == "acróstico":
        acro = rng.choice([w for w in V.NOUNS if 4 <= len(w) <= 8 and "-" not in w])
        lines.append(f'A palavra do acróstico é "{acro.upper()}".')
        word = acro
    else:
        lines.append(f'Use em algum momento a palavra "{word}".')
    lines.append("Separe as estrofes com uma linha em branco.")
    lines.append(FORMAT_RULE)

    def validate(text: str) -> str | None:
        r = basic_quality(text, min_words=25, max_words=500, max_rep=0.4)
        if r:
            return r
        if not text.lower().startswith("título"):
            return "sem_titulo"
        if sum(1 for ln in text.split("\n") if ln.strip()) < 4:
            return "poucos_versos"
        return None

    meta = {"forma": form, "tema": theme, "clima": mood, "rima": scheme, "palavra": word}
    return Job("poema", SYSTEM_POEM, "\n".join(lines), meta, max_tokens=800,
               postprocess=clean_text, validate=validate)


def make_poetry(rng: random.Random) -> Job:
    form, form_desc = rng.choice(M.POETRY_FORMS)
    theme, mood = rng.choice(M.THEMES), rng.choice(M.MOODS)
    word = rng.choice(V.NOUNS)
    # Poesia livre: maioria sem rima fixa ([ABC]), às vezes com rimas ocasionais.
    scheme = "ABC" if rng.random() < 0.6 else rng.choice(["ABAB", "AABB", "ABCC"])
    lines = [
        f"Escreva uma poesia original: {form}, {form_desc}.",
        f"Tema: {theme}. Clima: {mood}.",
        ("Sem rima fixa (verso branco, padrão [ABC])." if scheme == "ABC"
         else f"Use rimas de forma leve, seguindo quando possível o esquema {_scheme_desc(scheme)}."),
        f'Use em algum momento a palavra "{word}".',
        "Use imagens concretas do cotidiano brasileiro e uma linguagem que um adolescente entenda.",
        FORMAT_RULE,
    ]

    def validate(text: str) -> str | None:
        r = basic_quality(text, min_words=40, max_words=600, max_rep=0.3)
        if r:
            return r
        if not text.lower().startswith("título"):
            return "sem_titulo"
        return None

    meta = {"forma": form, "tema": theme, "clima": mood, "rima": scheme, "palavra": word}
    return Job("poesia", SYSTEM_POEM, "\n".join(lines), meta, max_tokens=800,
               postprocess=clean_text, validate=validate)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p, out="/workspace/data/music", stages="500,1000,2000,5000,10000,20000,30000",
                    concurrency=6, max_hours=24)
    args = p.parse_args()

    rng = random.Random(args.seed)
    stages = [float(s) for s in args.stages.split(",")]
    writer = StagedWriter(args.out, stages, shard_mb=args.shard_mb)
    makers = {"letra": make_song, "poema": make_poem, "poesia": make_poetry}

    def make_job() -> Job:
        return makers[pick_category(writer, SHARES, rng)](rng)

    asyncio.run(run_generation(args=args, writer=writer, make_job=make_job))


if __name__ == "__main__":
    main()
