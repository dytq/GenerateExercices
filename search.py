#!/usr/bin/env python3
"""
Recherche d'exercices en langage naturel, classifiée par tev1 (endpoint /v1/systemone d'Ollama).

1. tev1 reçoit la demande + deux questions "choice" (point de grammaire, niveau)
   et renvoie la probabilité de CHAQUE option -> tout est affiché dans les logs.
2. On cherche dans MongoDB en partant de l'option la plus probable ; si elle ne fournit pas
   assez d'exercices, on complète avec les options suivantes (par probabilité décroissante,
   seuil MIN_FALLBACK_PROBA).
3. Les résultats sont affichés sous forme de phrases.

Usage :
    python search.py                                          # mode interactif
    python search.py "5 phrases sur le futur simple"          # une seule requête
    python search.py --pending --debug "3 exercices sur l'imparfait"
"""

import argparse
import json
import os
import re
import unicodedata
import urllib.error
import urllib.request

from catalog import LEVELS, SPEC_BY_ID, SPECS
from common import LLM_TIMEOUT, OLLAMA_PORT, OLLAMA_URL, get_collection

CLASSIFIER_MODEL = os.getenv("CLASSIFIER_MODEL") or "tev1:4b"
KEEP_ALIVE = os.getenv("CLASSIFIER_KEEP_ALIVE", "5m")
MIN_FALLBACK = float(os.getenv("MIN_FALLBACK_PROBA", "0.10"))   # seuil pour compléter avec l'option suivante
NONE_ID = "none"
DEFAULT_COUNT, MAX_COUNT = 5, 20


# ------------------------------- tev1 (systemone) ------------------------------- #
def build_questions() -> dict:
    grammar = {s.grammar_point: f"{s.label} : {s.instruction}" for s in SPECS}
    grammar[NONE_ID] = "Aucun de ces points de grammaire n'est demandé."
    level = {lvl: f"Le professeur demande explicitement le niveau {lvl}." for lvl in LEVELS}
    level[NONE_ID] = "Aucun niveau n'est mentionné."
    return {
        "grammar_point": {
            "type": "choice",
            "instructions": "Which grammar point does the teacher want exercises about?",
            "criteria": grammar,
        },
        "level": {
            "type": "choice",
            "instructions": "Which proficiency level does the teacher explicitly ask for?",
            "criteria": level,
        },
    }


def systemone(state: str, questions: dict) -> dict:
    url = f"http://{OLLAMA_URL}:{OLLAMA_PORT}/v1/systemone"
    body = json.dumps({
        "model": CLASSIFIER_MODEL,
        "state": f"Teacher's request (in French): {state}",
        "questions": questions,
        "keep_alive": KEEP_ALIVE,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} : {e.read().decode('utf-8', 'replace')[:300]}") from e


def parse_choice(answer: dict, options: list[str]):
    """Retourne (options triées par probabilité décroissante, confiance globale)."""
    probs = answer.get("probabilities")
    if isinstance(probs, list) and len(probs) == len(options):
        probs = dict(zip(options, probs))
    if not isinstance(probs, dict) or not probs:
        choice = answer.get("choice")
        probs = {choice: 1.0} if choice else {}

    clean = {}
    for k, v in probs.items():
        try:
            clean[str(k)] = float(v)
        except (TypeError, ValueError):
            pass
    total = sum(clean.values())
    if total > 0:
        clean = {k: v / total for k, v in clean.items()}
    ranked = sorted(clean.items(), key=lambda kv: -kv[1])
    return ranked, answer.get("confidence")


def log_distribution(title: str, ranked: list, confidence, labels: dict):
    print(f"  {title}")
    for i, (opt, p) in enumerate(ranked):
        mark = "  <-- retenu" if i == 0 else ""
        print(f"    {p * 100:5.1f}%  {labels.get(opt, opt)}{mark}")
    if confidence is not None:
        try:
            print(f"    confiance globale (concentration) : {float(confidence) * 100:.0f}%")
        except (TypeError, ValueError):
            pass


def pick_candidates(field: str, ranked: list) -> list:
    """Option la plus probable + options suivantes au-dessus du seuil. 'none' est exclu."""
    out = []
    for i, (opt, p) in enumerate(ranked):
        if opt == NONE_ID:
            continue
        if i == 0 or p >= MIN_FALLBACK:
            out.append((field, opt, p))
    return out


# ------------------------------- classification ------------------------------- #
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def extract_count(query: str) -> int:
    m = re.search(r"\b(\d{1,2})\b", query)
    return max(1, min(MAX_COUNT, int(m.group(1)))) if m else DEFAULT_COUNT


def classify_keywords(query: str) -> list:
    """Filet de sécurité si tev1 est injoignable : mots-clés du catalogue."""
    q = normalize(query)
    candidates = sorted(((kw, s) for s in SPECS for kw in s.keywords), key=lambda x: -len(x[0]))
    for kw, spec in candidates:
        if kw in q:
            return [("grammar_point", spec.grammar_point, 1.0)]
    m = re.search(r"\b(a1|a2|b1|b2)\b", q)
    return [("level", m.group(1).upper(), 1.0)] if m else []


def classify(query: str, debug: bool = False) -> list:
    """Retourne la liste de candidats [(champ, valeur, probabilité)] triée par priorité."""
    grammar_ids = [s.grammar_point for s in SPECS] + [NONE_ID]
    level_ids = LEVELS + [NONE_ID]
    try:
        raw = systemone(query, build_questions())
        if debug:
            print(json.dumps(raw, ensure_ascii=False, indent=2))
        answers = raw.get("answers", raw)

        g_ranked, g_conf = parse_choice(answers["grammar_point"], grammar_ids)
        l_ranked, l_conf = parse_choice(answers["level"], level_ids)
    except Exception as e:
        print(f"(tev1 indisponible : {e})\n(repli sur le classifieur à mots-clés)")
        return classify_keywords(query)

    g_labels = {s.grammar_point: f"{s.label} [{s.grammar_point}]" for s in SPECS}
    g_labels[NONE_ID] = "aucun thème reconnu"
    l_labels = {lvl: f"niveau {lvl}" for lvl in LEVELS}
    l_labels[NONE_ID] = "aucun niveau mentionné"

    print(f"[classifieur {CLASSIFIER_MODEL}]")
    log_distribution("Point de grammaire :", g_ranked, g_conf, g_labels)
    log_distribution("Niveau :", l_ranked, l_conf, l_labels)

    if g_ranked and g_ranked[0][0] != NONE_ID:
        return pick_candidates("grammar_point", g_ranked)
    return pick_candidates("level", l_ranked) if l_ranked and l_ranked[0][0] != NONE_ID else []


# ------------------------------- recherche Mongo ------------------------------- #
def find_exercises(col, field: str, value: str, size: int, include_pending: bool, exclude_ids: list):
    match = {
        "status": {"$in": ["approved", "pending"]} if include_pending else "approved",
        field: value,
        "_id": {"$nin": exclude_ids},
    }
    return list(col.aggregate([{"$match": match}, {"$sample": {"size": size}}]))


def candidate_label(field: str, value: str) -> str:
    return SPEC_BY_ID[value].label if field == "grammar_point" else f"niveau {value}"


# ---------------------------------- affichage ---------------------------------- #
def show_themes():
    print("\nPoints de grammaire disponibles :")
    for s in SPECS:
        print(f"  [{s.level}] {s.label}")
    print()


def handle(col, query: str, include_pending: bool, force_answers: bool, debug: bool):
    if normalize(query).strip() in {"themes", "aide", "help"}:
        show_themes()
        return

    count = extract_count(query)
    candidates = classify(query, debug)
    if not candidates:
        print("Je n'ai pas compris quel thème ou niveau vous cherchez.")
        show_themes()
        return

    groups, seen_ids, remaining = [], [], count
    print("  Recherche dans MongoDB :")
    for field, value, prob in candidates:
        if remaining <= 0:
            break
        docs = find_exercises(col, field, value, remaining, include_pending, seen_ids)
        print(f"    {prob * 100:5.1f}%  {candidate_label(field, value)} : {len(docs)} exercice(s) trouvé(s)")
        if docs:
            groups.append((field, value, prob, docs))
            seen_ids += [d["_id"] for d in docs]
            remaining -= len(docs)

    if not groups:
        hint = "" if include_pending else " (essayez --pending pour inclure les exercices non relus)"
        print(f"\nAucun exercice trouvé{hint}\n")
        return

    all_docs, n = [], 0
    for field, value, prob, docs in groups:
        print(f"\n=== {candidate_label(field, value)} — confiance {prob * 100:.1f}% ===")
        for ex in docs:
            n += 1
            all_docs.append(ex)
            print(f"{n}. {ex['question']}")
    if n < count:
        print(f"\n(seulement {n} exercice(s) disponible(s) sur {count} demandés)")

    if force_answers or re.search(r"corrig|reponse", normalize(query)):
        print("\n--- Corrigé ---")
        for i, ex in enumerate(all_docs, start=1):
            print(f"{i}. {ex['answer_expected']}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Recherche d'exercices de français (classifieur tev1).")
    parser.add_argument("query", nargs="*", help="demande en langage naturel (sinon mode interactif)")
    parser.add_argument("--pending", action="store_true", help="inclure les exercices non relus")
    parser.add_argument("--corrige", action="store_true", help="afficher aussi les réponses")
    parser.add_argument("--debug", action="store_true", help="afficher la réponse JSON brute de tev1")
    args = parser.parse_args()

    col = get_collection()

    if args.query:
        handle(col, " ".join(args.query), args.pending, args.corrige, args.debug)
        return

    print("Décrivez les exercices voulus (ex : « 5 phrases sur le futur simple »).")
    print("Tapez 'themes' pour la liste, 'quit' pour sortir.")
    while True:
        try:
            query = input("\nVotre demande > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in {"quit", "exit", "q"}:
            break
        handle(col, query, args.pending, args.corrige, args.debug)


if __name__ == "__main__":
    main()
