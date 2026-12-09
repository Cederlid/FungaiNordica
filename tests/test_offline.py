"""Fast checks of the text rules, without the language model (a few seconds).

Run in the server container:
    docker exec -i -w /app fungai-rag-server python - < tests/test_offline.py
Each case below is a real answer or question that once went wrong, or one a rule must
leave alone.
"""
import sys

sys.path.insert(0, "/app")

from rag.checks import fix_words
from rag.identifier import _hymenium
from rag.llm import _loop_cut
from server import is_new_question

failures = []


def check(what, got, want):
    if got != want:
        failures.append(f"{what}\n    got:  {got!r}\n    want: {want!r}")


# fix_words: the model's Swedish, corrected to the book's words
WORDS = [
    ("Sporeerna är 8-10 μm", "Sporerna är 8-10 μm"),
    ("Spormassan (sporeavtrycket) är vit", "Sporavtrycket är vit"),
    ("ta ett spormasseavtryck", "ta ett sporavtryck"),
    ("**Spormassans färg (spore deposit):** olivbrun", "**Sporavtryckets färg (spore deposit):** olivbrun"),
    ("Luvan och skivorna är beige. Luvans färg", "Hatten och skivorna är beige. Hattens färg"),
    ("Mössan är 10–45 mm, mössans kant", "Hatten är 10–45 mm, hattens kant"),
    ("Stjälkens tjocklek: stjälken är tjock", "Fotens tjocklek: foten är tjock"),
    ("en tunnare stjäl", "en tunnare fot"),
    ("stjälkbasen, två stjälkar, stjälkarna", "fotbasen, två fötter, fötterna"),
    ("lila bara på stjälken (foten)", "lila bara på foten"),
    ("enbart på foten (stammen)", "enbart på foten"),
    ("**Stam:** 60 mm, nät över stamen", "**Fot:** 60 mm, nät över foten"),
    ("violett i stambasen, prickar vid stamtoppen", "violett i fotbasen, prickar vid fotens topp"),
    # left alone: a tree trunk, and words that only look alike
    ("på stammar och stubbar av björk", "på stammar och stubbar av björk"),
    ("på fallna stammar av gran, i stammen", "på fallna stammar av gran, i stammen"),
    ("vårtiga (verrucose), mandelformade (amygdaloid)", "vårtiga (verrucose), mandelformade (amygdaloid)"),
    ("Hur ser foten ut på Leccinum scabrum?", "Hur ser foten ut på Leccinum scabrum?"),
]
for text, want in WORDS:
    check(f"fix_words({text!r})", fix_words(text), want)

# is_new_question: True searches the message on its own, False with the earlier messages
QUESTIONS = [
    ("hur skiljer man den från en som har lila bara på foten?", False),
    ("How do I tell it apart from one with purple only on the stem base?", False),
    ("vilken art?", False),  # short
    ("skivorna blir bruna när man trycker", False),  # no question
    ("Brown cap with white gills and a ring on the stem in spruce forest, what could it be?", True),
    ("Jag hittade en svamp med brun hatt och vita skivor under gran, vad är det för art?", True),
    ("brun hatt, vita skivor, ring på foten, växer under gran, vad kan den vara?", True),
    ("Vad kännetecknar släktet Cortinarius och hur skiljer det sig från Inocybe?", True),
]
for text, want in QUESTIONS:
    check(f"is_new_question({text!r})", is_new_question(text), want)

# _hymenium: tubes or gills under the cap, as the user reports it
HYMENIUM = [
    ("orange svamp med rör under hatten, växer under asp", "tubes"),
    ("the cap had pores underneath", "tubes"),
    ("Sopp under gran", "tubes"),
    ("brun hatt, vita skivor", "gills"),
    ("när man rör den blir den blå, vita skivor", "gills"),  # the verb
    ("brun hatt, inga rör utan skivor", ""),  # "utan skivor" negated too: neither said
    ("gul hatt, luktar aprikos", ""),
]
for text, want in HYMENIUM:
    check(f"_hymenium({text!r})", _hymenium(text), want)

# _loop_cut: where a looping answer is cut, None for a normal one
LOOP = "*   **Skivor:** Färg, hur de sitter på foten (fria, " + "utskurna, " * 12
check("_loop_cut(loop)", LOOP[:_loop_cut(LOOP)], "*   **Skivor:** Färg, hur de sitter på foten (fria, utskurna,")
for text in ["| --- " * 40, "\n" * 200, "Amanita virosa, Amanita phalloides och Amanita citrina. " * 2,
             "- Lepista nuda\n- Lepista saeva\n- Lepista sordida\n- Lepista irina\n"]:
    check(f"_loop_cut({text[:30]!r}...)", _loop_cut(text), None)

for f in failures:
    print("FAIL", f)
print(f"{len(failures)} failed" if failures else
      f"all {len(WORDS) + len(QUESTIONS) + len(HYMENIUM) + 5} passed")
sys.exit(bool(failures))
