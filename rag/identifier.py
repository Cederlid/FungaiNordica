import re

from rag.keypath import _couplets, key_path, species_index
from rag.checks import checked, cleaned
from rag.characters import character_score, compare, description_characters, user_characters
from rag.lexical import common_names
from rag.vectorstore import get_collection, query_chunks
from rag.llm import identify as llm_identify, identify_stream as llm_identify_stream

_N_RESULTS = 5
_MAX_CANDIDATES = 5  # the first 4 by search and characters, the last by characters alone
_RRF_K = 60  # as in the hybrid search
_SCORED = 20  # chunks whose support decides the candidate order
_POOL = 100  # ranked chunks searched for the best species of a genus a couplet leads to
# genus introductions hold characters the species descriptions leave out (gill
# colour, spore deposit, habitat); the first chunks cover them
_INTRO_CHUNKS = 2
# a candidate's place in the search order counts 1 / (_RRF_K + place); each point of
# character agreement adds _CHAR_WEIGHT, so a confirmed cap colour (3 points) lifts a
# species about four places near the top and a contradicted one sinks it as far
_CHAR_WEIGHT = 0.0003
# every species in the book is also ranked by character score alone, a third channel
# beside the embedding and BM25 search: a species the search missed enters when few
# others match as well. Species with the same score share the middle place of their
# group, so "brown cap" (hundreds of ties) adds next to nothing. On the test descriptions
# 0.0002-0.0004 / 0.2-0.4 scored alike: top-1 35 -> 42 of 85, top-6 63 -> 67
_CHAR_RANK_WEIGHT = 0.3
# a find is more often a common species than a rare one: each step of the book's frequency
# ("very common" +2 ... "very rare" -2) counts like 2-3 character points, so it decides
# between species the characters fit about equally. On the test descriptions 0.0008-0.001
# scored alike: top-1 43 -> 55 of 85, among the candidates 69 -> 73
_FREQ_WEIGHT = 0.0008
_CHAR_GENERA = 3  # the other species of the best-ranked genera count as found at the end of the search
_GENUS_WIDE = {"attach", "spacing", "surface"}  # characters a genus introduction may give a species

# spore deposit colour words -> the Key to genera sections they allow (C white to
# very pale pinkish, D pink, E greenish, F pale to dull brown, G very dark brown to black)
_COLOUR = [
    (r"black\w*|purpl\w*|chocolate|mörkbrun\w*|svart\w*", "G"),
    (r"brown\w*|rust\w*|ochre|cinnamon|tobacco|brun\w*", "FG"),
    (r"buff", "CF"),
    (r"pink\w*|salmon|flesh|rosa", "CD"),
    (r"green\w*|grön\w*", "E"),
    (r"white|whitish|cream\w*|yellow\w*|vit\w*|gul\w*", "C"),
]
_DARK = {"dark", "mörk", "mörkt"}
# words that may sit between "spore" and the colour, or inside a colour phrase:
# "spore print is very dark brown", "whitish to cream or greenish", "sporavtrycket var vitt"
_LINK = {"print", "deposit", "colour", "color", "coloured", "colored", "is", "are", "was", "were", "it",
         "and", "or", "to", "turned", "very", "quite", "rather", "light", "pale", "vivid", "dull", "dark",
         "grey", "greyish", "red", "reddish", "a", "är", "var", "blev", "den", "det", "och", "eller",
         "till", "mycket", "ganska", "ljus", "ljust", "mörk", "mörkt"}
_SPORE = re.compile(r"spores?|sporavtryck\w*|sporpulver\w*|sporer\w*")


def _colour_keys(word: str, prev: str) -> str:
    for pattern, keys in _COLOUR:
        if re.fullmatch(pattern, word):
            return "G" if keys == "FG" and prev in _DARK else keys
    return ""


def _phrase_keys(words: list[str]) -> str:
    """Sections allowed by the colour words of a phrase, up to the first other word."""
    keys, dark = set(), ""  # "dark" carries on: "dark purplish brown", "chocolate brown"
    for w in words:
        k = _colour_keys(w, dark)
        if not k and w not in _LINK:
            break
        keys |= set(k)
        if w in _DARK or k == "G":
            dark = "dark"
    return "".join(sorted(keys))


def _deposit_keys(features: str) -> str:
    """Key to genera sections allowed by a reported spore deposit colour ("" if none given).

    Every colour in the phrase counts ("yellow brown", "brownish pink"), so a
    mixed colour never rules out a section it names.
    """
    words = re.findall(r"[a-zåäö]+|[,.;!?]", features.lower())  # punctuation ends a phrase
    keys = set()
    for i, w in enumerate(words):
        if not (_SPORE.fullmatch(w) or (w == "sp" and words[i + 1:i + 2] == ["deposit"])):
            continue
        keys |= set(_phrase_keys(words[i + 1:]))
        # "dark brown spores": a colour phrase ending right before the spore word
        if i == 0 or not _colour_keys(words[i - 1], ""):
            continue
        start = i
        while start > max(0, i - 4) and (words[start - 1] in _LINK or _colour_keys(words[start - 1], "")):
            start -= 1
        keys |= set(_phrase_keys(words[start:i]))
    return "".join(sorted(keys))


def _genera_key(steps: list[str]) -> str:
    """The spore-deposit section (C-G) of the Key to genera a key path passes through."""
    for s in steps:
        m = re.match(r"Key to genera, Key ([C-G])\b", s)
        if m:
            return m.group(1)
    return ""


_sections_cache = None  # (doc count, {genus: sections})


def _genus_sections(collection) -> dict:
    """Genus -> every spore-deposit section (C-G) of the Key to genera that leads to it.

    Some genera are keyed under several colours (Lepista under C and D, Psathyrella
    under F and G), while a key path follows only one route.
    """
    global _sections_cache
    count = collection.count()
    if _sections_cache is None or _sections_cache[0] != count:
        sections = {}
        for r in _couplets(collection):
            m = re.match(r"Key ([C-G])\b", r["key"] or "")
            if r["genus"] or not m:
                continue
            for _, target in r["leads"]:
                genus = target.split(" ")[0]
                if genus[:1].isupper() and genus != "Key":
                    sections[genus] = "".join(sorted(set(sections.get(genus, "")) | {m.group(1)}))
        _sections_cache = (count, sections)
    return _sections_cache[1]


_tube_cache = None  # (doc count, genera)


def _tube_genera(collection) -> set:
    """Genera the Key to genera reaches through Key B (Hymenium as tubes)."""
    global _tube_cache
    count = collection.count()
    if _tube_cache is None or _tube_cache[0] != count:
        genera = set()
        for r in _couplets(collection):
            if r["genus"] or not (r["key"] or "").startswith("Key B"):
                continue
            for _, target in r["leads"]:
                genus = target.split(" ")[0]
                if genus[:1].isupper() and genus != "Key":
                    genera.add(genus)
        _tube_cache = (count, genera)
    return _tube_cache[1]


_TUBES = {"rör", "rören", "porer", "porerna", "sopp", "soppen", "soppar", "tubes", "tube", "pores", "bolete"}
_GILLS = {"skivor", "skivorna", "lameller", "lamellerna", "gills", "gill", "lamellae"}
_NOT = {"inga", "ingen", "inte", "utan", "no", "not", "without"}


def _hymenium(features: str) -> str:
    """"tubes" or "gills" when the user says which the cap has underneath ("" if neither or both)."""
    words = re.findall(r"[a-zåäö]+", features.lower())
    said = {("tubes" if w in _TUBES else "gills") for i, w in enumerate(words)
            if (w in _TUBES or w in _GILLS) and not set(words[max(0, i - 2):i]) & _NOT
            # "när man rör den": the verb, not the tubes
            and not (w == "rör" and words[i + 1:i + 2] and words[i + 1] in {"den", "vid", "inte", "dem"})}
    return said.pop() if len(said) == 1 else ""


def _genus_intro(collection, genus: str) -> list[str]:
    got = collection.get(where={"$and": [{"kind": "intro"}, {"genus": genus}]}, include=["documents"])
    return got["documents"][:_INTRO_CHUNKS]


def _target_species(target: str, species: dict, ranked: list[tuple[str, dict]]) -> str:
    """The species a couplet target stands for: the species itself, or for a genus
    ("Agaricus p. 519" in the Key to genera) its best-ranked species."""
    name = re.sub(r"\s+p\.\s*\d+$", "", target)
    if name in species:
        return name
    if " " in name:  # a sub-key ("Key D") or an unindexed species
        return ""
    for _, meta in ranked:
        if meta.get("kind") == "species" and meta.get("genus") == name and meta.get("species") in species:
            return meta["species"]
    return ""


def _candidates(chunks: list[tuple[str, dict]], species: dict, ranked=()) -> list[str]:
    """Species named by the retrieved chunks, best supported first.

    A species gains a reciprocal-rank score from every chunk pointing at it, its
    own description and the couplets that lead to it, so a species backed by
    both outranks one that only a single loose chunk mentions.
    """
    ranked = ranked or chunks
    scores = {}
    for rank, (_, meta) in enumerate(chunks):
        if meta.get("kind") == "species":
            found = [meta.get("species", "")]
        elif meta.get("kind") == "couplet":
            found = [_target_species(t, species, ranked) for t in meta.get("targets", "").split("|")]
        else:
            found = []
        for name in dict.fromkeys(found):
            if name:
                scores[name] = scores.get(name, 0.0) + 1 / (_RRF_K + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)  # stable: ties keep retrieval order


def _name_notes(collection, species: dict, features: str) -> list[str]:
    """Which taxon each common name in the message stands for, and whether the book describes it.

    Without this the model answers "kantarell" with the species the search found
    instead (Hygrophoropsis), although the book has no Cantharellus.
    """
    notes = []
    for said, taxon in common_names(features):
        if " " in taxon:
            described = any(n.startswith(taxon + " ") or n == taxon for n in species)
        else:
            described = bool(collection.get(where={"genus": taxon}, limit=1)["ids"])
        notes.append(f"'{said}' is {taxon}" + ("" if described else ", which this book does not describe"))
    return notes


_characters_cache = {}  # species -> characters from its description and key leads


def _species_characters(collection, name: str, text: str, meta: dict) -> dict:
    """Characters from the description, completed from the genus-key leads on the way to the
    species ("Cap moist, sticky or slimy", "Gills adnate to decurrent").

    Leads high in a key cover many species ("Frb bright red, bright orange or yellow, but
    cap in a few species dark brown"), so a character comes from the description when it
    gives one, else from the lead nearest the species. Gill attachment and spacing and the
    cap surface may come last from the genus introduction ("gills strongly decurrent");
    its colours and habitats span the whole genus and would agree with almost any report.
    """
    if name not in _characters_cache:
        leads = [re.sub(r"^[^:]*:\s*", "", s).split(" → ")[0] for s in key_path(collection, meta)
                 if not s.startswith("Key to genera")]
        found = description_characters(text)
        for lead in reversed(leads):
            for key, values in description_characters(lead).items():
                found.setdefault(key, values)
        for intro in _genus_intro(collection, meta.get("genus", "")):
            for key, values in description_characters(intro).items():
                if key[1] in _GENUS_WIDE:
                    found.setdefault(key, values)
        _characters_cache[name] = found
    return _characters_cache[name]


_FREQUENCY = re.compile(r";\s*(very common|very rare|rather common|fairly common|locally common|uncommon|common|rare)\b")  # "Summer to autumn; very common; DK"; not "absent or rare"
_FREQUENCY_LEVEL = {"very common": 2, "common": 1, "rather common": 1, "fairly common": 1, "locally common": 1,
                    "uncommon": -1, "rare": -1, "very rare": -2}


def _frequency(text: str) -> int:
    """How common the book says the species is: +2 "very common" ... -2 "very rare", 0 if not said."""
    m = _FREQUENCY.search(text)
    return _FREQUENCY_LEVEL[m.group(1)] if m else 0


def _by_characters(collection, species: dict, names: list[str], features: str) -> list[str]:
    """Every species in the book, ordered by search place, by character rank, by how well
    its description matches the reported characters and by how common it is."""
    user = user_characters(features)
    if not any(user):
        return names
    chars = {n: character_score(user, _species_characters(collection, n, *species[n])) for n in species}
    # character rank: the middle place of the species sharing a score
    counts = {}
    for c in chars.values():
        counts[c] = counts.get(c, 0) + 1
    rank, above = {}, 0
    for c in sorted(counts, reverse=True):
        rank[c] = above + (counts[c] + 1) / 2
        above += counts[c]
    place = {n: i for i, n in enumerate(names)}
    genera = list(dict.fromkeys(species[n][1]["genus"] for n in names))[:_CHAR_GENERA]
    place.update({n: len(names) for n, (_, m) in species.items() if m["genus"] in genera and n not in place})
    def score(n):
        c = chars[n]
        search = 1 / (_RRF_K + place[n] + 1) if n in place else 0.0
        by_rank = _CHAR_RANK_WEIGHT / (_RRF_K + rank[c]) if c > 0 else 0.0
        return search + by_rank + _CHAR_WEIGHT * c + _FREQ_WEIGHT * _frequency(species[n][0])
    order = sorted(species, key=score, reverse=True)
    # the last candidate place goes to the species the reported characters fit best (the
    # commoner of equals) when the search missed it: it can outrank no searched species
    # by its character rank alone, whatever the weights
    last = _MAX_CANDIDATES - 1
    best = max((n for n in species if n not in order[:last]),
               key=lambda n: (chars[n], _frequency(species[n][0]), score(n)))
    return order[:last] + [best] + [n for n in order[last:] if n != best]


def _lead(step: str) -> str:
    """The chosen lead of a key-path step, without the couplet and the target."""
    return re.sub(r"^[^:]*:\s*", "", step).split(" → ")[0]


def _deciding_steps(paths: list[tuple[str, list[str]]], rivals: int = 2) -> list[str]:
    """For the first candidate and each of the next ones: the couplet where their key paths
    part, with the lead each takes ("Cap dry" vs "Cap moist, sticky or slimy")."""
    if not paths:
        return []
    top, top_steps = paths[0]
    out = []
    for name, steps in paths[1:1 + rivals]:
        same = 0
        while same < min(len(steps), len(top_steps)) and steps[same] == top_steps[same]:
            same += 1
        if same == len(steps) or same == len(top_steps):
            continue  # one path runs on where the other ends: no shared couplet
        where = top_steps[same].split(":")[0]
        out.append(f"{where}: {top.split('  ')[0]}: {_lead(top_steps[same])} | "
                   f"{name.split('  ')[0]}: {_lead(steps[same])}")
    return out


def _first_species(text: str, species: dict) -> list[str]:
    """The species an earlier answer names first ("... is Lepista nuda (Bull.: Fr.) Cooke")."""
    found = {}
    for name in species:
        binomial = " ".join(name.split()[:2])
        at = text.find(binomial)
        if at >= 0 and " " in binomial:
            found.setdefault(binomial, (at, name))
    return [min(found.values())[1]] if found else []


def identification_context(features: str, n_results: int = _N_RESULTS, earlier_answer: str = "") -> list[str]:
    """Retrieved chunks plus, for each top species candidate, its description and key path.

    Candidates whose key path contradicts a reported spore deposit colour are left
    out and named as ruled out, and the next candidates take their place.
    `earlier_answer` is the answer a follow-up question asks about: the species it
    names first stays a candidate.
    """
    ranked = query_chunks(features, n_results=max(n_results, _POOL))
    docs = [text for text, _ in ranked[:n_results]]
    collection = get_collection()
    species = species_index(collection)
    allowed = _deposit_keys(features)
    user = user_characters(features)
    genera = set()  # genera whose introduction is already included
    shown = {}  # key-path step -> candidate whose path first showed it
    kept, ruled_out, paths = 0, [], []
    # scored on the best chunks; the rest of the pool fills places the spore filter frees
    names = _candidates(ranked[:_SCORED], species, ranked) + _candidates(ranked, species)
    names = _by_characters(collection, species, list(dict.fromkeys(names)), features)
    # tubes under the cap (Key B of the Key to genera) or gills: never propose the other kind
    hymenium, tubes = _hymenium(features), _tube_genera(collection)
    if hymenium:
        keyed = _genus_sections(collection)
        fits = [n for n in names if (species[n][1]["genus"] in tubes) == (hymenium == "tubes")
                or (hymenium == "gills" and species[n][1]["genus"] in keyed)]
        names = fits or names
    # a species the user names ("blodhätta") is a candidate whatever the search found
    named = [n for _, taxon in common_names(features) if " " in taxon
             for n in species if n == taxon or n.startswith(taxon + " ")]
    # a follow-up ("how do I tell it apart from ...") asks about the species just proposed
    names = list(dict.fromkeys(named[:1] + _first_species(earlier_answer, species) + names))
    for name in names:
        if kept == _MAX_CANDIDATES:
            break
        text, meta = species[name]
        steps = key_path(collection, meta)
        sections = _genus_sections(collection).get(meta["genus"]) or _genera_key(steps)
        if allowed and sections and not set(sections) & set(allowed):
            ruled_out.append(f"{name} (Key to genera, Key {'/'.join(sections)})")
            continue
        kept += 1
        paths.append((name, steps))
        if meta["genus"] not in genera:
            docs.extend(t for t in _genus_intro(collection, meta["genus"]) if t not in docs)
        genera.add(meta["genus"])
        if text not in docs:
            docs.append(text)
        match = compare(user, _species_characters(collection, name, text, meta)) if any(user) else ""
        if match:
            docs.append(f"User's characters against {name} (description and key leads): {match}")
        # paths share their start (the Key to genera, a genus key): show each step once
        same = 0
        while same < len(steps) and steps[same] in shown:
            same += 1
        header = f"Key path to {name}"
        if same:
            header += f" (first {same} steps as in the key path to {shown[steps[same - 1]]})"
        for step in steps:
            shown.setdefault(step, name)
        if steps[same:]:
            docs.append(f"{header}:\n" + "\n".join(f"- {s}" for s in steps[same:]))
    deciding = _deciding_steps(paths)
    if deciding:
        docs.append("Key couplets deciding between the top candidates (the character to ask "
                    "about if the user has not described it):\n" + "\n".join(f"- {d}" for d in deciding))
    notes = _name_notes(collection, species, features)
    if notes:
        docs.insert(0, "Names in the user's message:\n" + "\n".join(f"- {n}" for n in notes))
    if ruled_out:
        docs.append("Ruled out by the reported spore deposit colour (allowed: Key to genera "
                    + ", ".join(f"Key {k}" for k in allowed) + "):\n"
                    + "\n".join(f"- {r}" for r in ruled_out))
    return docs


def identify_mushroom(features: str, n_results: int = _N_RESULTS, model: str = "", history=(),
                      retrieval_query: str | None = None, earlier_answer: str = "") -> str:
    """`history` holds earlier chat turns; `retrieval_query` defaults to `features`."""
    docs = identification_context(retrieval_query or features, n_results, earlier_answer)
    return cleaned(llm_identify(features, docs, model=model, history=history), docs, features)


def identify_mushroom_stream(features: str, n_results: int = _N_RESULTS, model: str = "", history=(),
                             retrieval_query: str | None = None, earlier_answer: str = ""):
    docs = identification_context(retrieval_query or features, n_results, earlier_answer)
    yield from checked(llm_identify_stream(features, docs, model=model, history=history), docs, features)
