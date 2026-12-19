#!/usr/bin/env python3
"""
Génère des exercices à trous avec le LLM et les pousse dans MongoDB (statut 'pending').

Usage :
    python generate.py                          # tous les points de grammaire, 3 phrases chacun
    python generate.py --per-spec 5             # 5 phrases par point de grammaire
    python generate.py --only futur_simple      # un seul point de grammaire
"""

import argparse
import json
import re
import time
from datetime import datetime, timezone

from pymongo.errors import DuplicateKeyError

from catalog import SPECS, Spec
from common import MODEL, content_hash, extract_json, get_collection, get_llm

SYSTEM_PROMPT = """Tu es un professeur de français langue étrangère.
Tu crées des exercices à trous pour des étudiants américains.

Règles STRICTES :
- Chaque exercice est une phrase française naturelle contenant UN mot entre parenthèses.
- Le mot entre parenthèses est la forme de base (infinitif, singulier, masculin...),
  JAMAIS la forme attendue.
- La réponse attendue est UN seul mot ou un groupe de mots très court (max 3 mots).
- Il n'y a qu'une seule réponse correcte possible.
- Les phrases sont variées (sujets, vocabulaire différents) et adaptées au niveau demandé.
- Réponds UNIQUEMENT avec du JSON valide, sans texte avant ou après, sans markdown.
- Si la demande est incohérente, réponds : {"exercises": []}

Format exact :
{"exercises": [
  {"question_content": "...", "question_answer_expected": "..."}
]}
"""


def build_user_prompt(spec: Spec, n: int) -> str:
    example = json.dumps({"exercises": [spec.example]}, ensure_ascii=False)
    return (
        f"Niveau : {spec.level}\n"
        f"Point de grammaire : {spec.instruction}\n"
        f"Nombre d'exercices à produire : {n}\n\n"
        f"Exemple de format :\n{example}\n"
    )


def validate_item(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    q, a = item.get("question_content"), item.get("question_answer_expected")
    if not isinstance(q, str) or not isinstance(a, str):
        return None
    q, a = q.strip(), a.strip()
    if not q or not a or "%s" in q or "%s" in a:
        return None
    match = re.search(r"\(([^()]+)\)", q)
    if not match:                                     # il faut un mot entre parenthèses
        return None
    if len(a.split()) > 3:                            # réponse courte uniquement
        return None
    if a.lower() == match.group(1).strip().lower():   # la réponse ne doit pas être donnée
        return None
    return {"question_content": q, "question_answer_expected": a}


def generate_for_spec(llm, spec: Spec, n: int, retries: int) -> list[dict]:
    for attempt in range(1, retries + 1):
        try:
            response = llm.chat.completions.create(
                model=MODEL,
                temperature=0.8,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(spec, n)},
                ],
            )
            parsed = extract_json(response.choices[0].message.content)
        except Exception as e:
            print(f"    tentative {attempt}: erreur d'appel ({e})")
            time.sleep(2)
            continue

        if isinstance(parsed, dict):
            parsed = parsed.get("exercises", [])
        items = parsed if isinstance(parsed, list) else []
        valid = [v for v in (validate_item(i) for i in items) if v]
        if valid:
            return valid
        print(f"    tentative {attempt}: sortie invalide, nouvel essai")
    return []


def save_items(col, spec: Spec, items: list[dict]) -> int:
    inserted = 0
    for it in items:
        doc = {
            "discipline": "FRENCH",
            "level": spec.level,
            "grammar_point": spec.grammar_point,
            "tags": [spec.level, spec.grammar_point, "fill_in_the_blank"],
            "question": it["question_content"],
            "answer_expected": it["question_answer_expected"],
            "status": "pending",          # pending | approved | rejected
            "model": MODEL,
            "content_hash": content_hash(it["question_content"]),
            "created_at": datetime.now(timezone.utc),
        }
        try:
            col.insert_one(doc)
            inserted += 1
        except DuplicateKeyError:
            pass                           # doublon : ignoré
    return inserted


def main():
    parser = argparse.ArgumentParser(description="Génère des exercices de français dans MongoDB.")
    parser.add_argument("--per-spec", type=int, default=3, help="phrases par point de grammaire")
    parser.add_argument("--only", help="identifiant d'un point de grammaire (ex: futur_simple)")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    if not MODEL:
        raise SystemExit("OLLAMA_MODEL n'est pas défini dans .env")

    specs = [s for s in SPECS if not args.only or s.grammar_point == args.only]
    if not specs:
        raise SystemExit(f"Point de grammaire inconnu : {args.only}")

    col, llm = get_collection(), get_llm()
    total = 0
    for idx, spec in enumerate(specs, start=1):
        print(f"[{idx}/{len(specs)}] {spec.level} · {spec.grammar_point}")
        items = generate_for_spec(llm, spec, args.per_spec, args.retries)
        added = save_items(col, spec, items)
        total += added
        print(f"    -> {added} exercice(s) enregistré(s)")

    print(f"\nTerminé : {total} exercices ajoutés (statut 'pending').")


if __name__ == "__main__":
    main()
