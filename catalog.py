"""Catalogue des points de grammaire : source unique pour generate.py ET search.py."""

from dataclasses import dataclass

LEVELS = ["A1", "A2", "B1", "B2"]


@dataclass
class Spec:
    grammar_point: str   # identifiant stable (tag)
    level: str
    label: str           # nom lisible
    keywords: tuple      # mots-clés (sans accents) pour le classifieur de secours
    instruction: str     # consigne donnée au modèle générateur
    example: dict        # exemple few-shot


SPECS = [
    Spec("etre_present", "A1", "verbe être au présent",
         ("etre",),
         "Conjuguer le verbe ÊTRE au présent de l'indicatif.",
         {"question_content": "Nous (être) à Paris.", "question_answer_expected": "sommes"}),
    Spec("avoir_present", "A1", "verbe avoir au présent",
         ("avoir",),
         "Conjuguer le verbe AVOIR au présent de l'indicatif.",
         {"question_content": "Tu (avoir) un chat.", "question_answer_expected": "as"}),
    Spec("pluriel_noms", "A1", "pluriel des noms",
         ("pluriel", "pluriels"),
         "Mettre un nom au pluriel (règles : -s, -x, -aux).",
         {"question_content": "J'ai deux (cheval).", "question_answer_expected": "chevaux"}),
    Spec("verbes_er_present", "A1", "verbes en -er au présent",
         ("verbes en er", "premier groupe", "1er groupe", "-er"),
         "Conjuguer un verbe du 1er groupe (-ER) au présent de l'indicatif.",
         {"question_content": "Ils (parler) français.", "question_answer_expected": "parlent"}),
    Spec("accord_adjectif", "A2", "accord des adjectifs",
         ("adjectif", "adjectifs", "accord"),
         "Accorder un adjectif en genre et en nombre avec le nom.",
         {"question_content": "Elle porte une robe (bleu).", "question_answer_expected": "bleue"}),
    Spec("passe_compose_avoir", "A2", "passé composé avec avoir",
         ("passe compose avec avoir", "passe compose", "auxiliaire avoir"),
         "Conjuguer un verbe au passé composé avec l'auxiliaire AVOIR.",
         {"question_content": "Hier, j'(manger) une pomme.", "question_answer_expected": "ai mangé"}),
    Spec("passe_compose_etre", "A2", "passé composé avec être",
         ("passe compose avec etre", "auxiliaire etre"),
         "Conjuguer un verbe au passé composé avec l'auxiliaire ÊTRE (accord inclus).",
         {"question_content": "Elles (aller) au marché.", "question_answer_expected": "sont allées"}),
    Spec("futur_simple", "A2", "futur simple",
         ("futur",),
         "Conjuguer un verbe au futur simple.",
         {"question_content": "Demain, nous (finir) le travail.", "question_answer_expected": "finirons"}),
    Spec("imparfait", "B1", "imparfait",
         ("imparfait",),
         "Conjuguer un verbe à l'imparfait de l'indicatif.",
         {"question_content": "Quand j'étais petit, je (jouer) dehors.", "question_answer_expected": "jouais"}),
    Spec("subjonctif_present", "B1", "subjonctif présent",
         ("subjonctif",),
         "Conjuguer un verbe au subjonctif présent après une expression qui l'exige.",
         {"question_content": "Il faut que tu (faire) tes devoirs.", "question_answer_expected": "fasses"}),
]

SPEC_BY_ID = {s.grammar_point: s for s in SPECS}
