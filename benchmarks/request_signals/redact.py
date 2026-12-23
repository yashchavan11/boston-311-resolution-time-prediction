"""Remove identifiers from what a resident wrote, before anything is kept or analysed.

A description is free text typed by a member of the public. It can hold a
phone number, a name, a licence plate or a street address. None of those
is needed to ask whether the *kind of problem* changes how long a case
takes, so they are replaced by placeholders in memory, and only the
redacted text ever reaches a disk.

What is replaced
----------------
``[email]``    e-mail addresses
``[url]``      web addresses
``[phone]``    telephone numbers in the usual North American spellings
``[plate]``    a registration after a cue word ("plate", "tag", "reg",
               "license"), and any stand-alone token that mixes letters
               and at least two digits the way a plate does
``[address]``  a house number followed by a street name
``[street]``   a street name without a number ("on Centre St", "corner of
               Adams and Park Streets")
``[unit]``     apartment, unit, suite and floor numbers
``[name]``     a name after a cue ("my name is", "Mr.", "contact", "ask
               for", a signature dash at the end)
``[number]``   any remaining run of five or more digits

Small counts are kept ("3 cars", "2 weeks"): they describe the problem.

What this does not do
---------------------
It is a set of patterns, not a guarantee. A name written without any cue
("tell Maria") stays, and so does a street written without its "St" or
"Ave". Two further protections therefore apply to every analysis in this
study: models only see words that occur in many requests (a vocabulary
floor fitted on training folds, which drops rare tokens such as names),
and no description, redacted or not, is printed, logged, committed or
sent anywhere. The tests use invented text only.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Patterns that do not need context
# ---------------------------------------------------------------------------

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+\s?@\s?[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE = re.compile(r"(?<![\w\[])(?:\+?1[\s.\-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.\-]?)\d{3}[\s.\-]?\d{4}(?!\d)")
PHONE_SHORT = re.compile(r"(?<![\w\[\-])\d{3}[\s.\-]\d{4}(?![\d\-])")
PLATE_CUE = re.compile(r"\b(plates?|tags?|reg(?:istration)?|licen[sc]e(?:\s+plates?)?|lic)\b(\s*(?:number|no\.?|num)?\s*[:#\-]?\s*)"
                       r"((?:[A-Za-z0-9]{1,8}(?:[ \-]|\b)){1,4})", re.IGNORECASE)
_STATES = frozenset("ma mass massachusetts nh ri ct ny me vt nj fl pa".split())
_UNIT_WORDS = r"(?:st|nd|rd|th|ft|lbs?|hrs?|hours?|days?|weeks?|wks?|mins?|minutes?|months?|mos?|yrs?|years?|am|pm|x|in|inch|inches|feet|foot|yds?|yards?|mph|gal|gallons?|bags?|cars?|k|m)"
PLATE_TOKEN = re.compile(r"(?<![\w\[])(?=[A-Za-z0-9]{5,8}(?![\w\]]))(?=[A-Za-z0-9]*[A-Za-z])(?=(?:[A-Za-z]*\d){2})(?!\d+" + _UNIT_WORDS + r"(?![A-Za-z0-9]))[A-Za-z0-9]+",
                         re.IGNORECASE)
UNIT = re.compile(r"\b(?:apt|apartment|unit|suite|ste|floor|rm|room)\.?\s*#?\s*[A-Za-z]?\d{1,4}[A-Za-z]?\b|(?<!\w)#\s?\d{1,4}[A-Za-z]?\b", re.IGNORECASE)
_NAME_WORD = r"[A-Z][A-Za-z'’\-]+"
NAME_CUE = re.compile(
    r"\b((?i:my name is|name is|this is|i am|i'm|contact|ask for|call|text|speak (?:to|with)|spoke (?:to|with)|thanks,?|thank you,?|regards,?|sincerely,?"
    r"|signed,?|mr\.?|mrs\.?|ms\.?|miss|dr\.?|officer|neighbor|neighbour|landlord|tenant|owner))(\s+)(" + _NAME_WORD + r"(?:\s+" + _NAME_WORD + r"){0,2})")
SIGNATURE = re.compile(r"[\-–—~]\s*(" + _NAME_WORD + r"(?:\s+" + _NAME_WORD + r"){0,2})\s*\.?\s*$")
LONG_NUMBER = re.compile(r"(?<![\w\[])\d{5,}(?!\w)")

# Words that are ordinary language, not part of a name. Used to decide where a street name starts
# ("blocking the driveway on Centre St": only "Centre St" goes) and what follows a name cue without
# being a name ("call the city").
COMMON = frozenset("""
a an the this that these those my our your their his her its some any no all both each every one two three four five six seven eight nine ten
and or but if so because while when where which what who how than then also too very just only not never always still again already ever
in on at by of to from for with without near next into onto off over under across along around between behind beside through up down out
is are was were be been being am has have had do does did will would can could should may might must
i you he she it we they me him them us
car cars truck trucks vehicle vehicles van vans bus buses bike bikes bicycle scooter motorcycle trailer suv taxi uber lyft
park parked parking double blocked blocking block blocks obstructing obstructed illegally illegal
street streets road roads sidewalk sidewalks driveway driveways crosswalk hydrant ramp curb corner intersection lane lanes side way walk path alley bridge
trash garbage litter debris bags bag barrel barrels furniture mattress couch needles needle glass leaves branches tree trees
house home building apartment apartments store school church lot yard front back rear entrance exit door gate fence wall pole light lights sign signs
day days week weeks month months year years hour hours minute minutes today yesterday tomorrow morning afternoon evening night daily weekly
resident residents neighbor neighbors people person someone anyone everyone nobody kids children elderly disabled handicap handicapped wheelchair
please thanks thank help need needs needed request requesting report reporting reported issue problem complaint
there here now since before after during until about more less many much few several whole entire same other another
main public private city boston police fire dead end bike bus travel turn left right wrong long big large small huge
""".split())

STREET_SUFFIXES = frozenset("""
street st avenue ave av road rd boulevard blvd square sq place pl court ct terrace ter terr way parkway pkwy drive dr lane ln highway hwy
circle cir row wharf alley aly path plaza plz extension ext park crescent cres walk bridge turnpike tpke streets avenues roads
""".split())
# A lower-case word before one of these is a street name. Before the others ("way", "park", "lane", "walk") it usually is not.
UNAMBIGUOUS_SUFFIXES = frozenset("street st avenue ave road rd boulevard blvd terrace ter parkway pkwy highway hwy streets avenues roads".split())

# Major Boston streets that people write without "St" or "Ave". Neighborhood names are deliberately not here: a
# neighborhood is the level of place this project works at. Only replaced after a word that announces a place.
CORRIDORS = ("Broadway", "Jamaicaway", "Riverway", "Arborway", "Tremont", "Washington", "Boylston", "Beacon", "Commonwealth", "Comm", "Huntington",
             "Massachusetts", "Mass", "Columbus", "Harrison", "Albany", "Newbury", "Marlborough", "Causeway", "Storrow", "Melnea Cass", "Cummins",
             "American Legion", "Centre", "Adams", "Bowdoin", "Geneva", "Talbot", "Morton", "Gallivan", "Neponset", "Bennington", "Meridian",
             "Saratoga", "Hanover", "Salem", "Cambridge", "Blue Hill", "Seaver", "Warren", "Dudley", "Humboldt", "Walnut", "Columbia", "Dot",
             "Dorchester Ave", "Summer", "Congress", "Atlantic", "State", "Charles", "River", "Border", "Chelsea", "Hyde Park Ave")
_CORRIDOR = re.compile(r"((?i:\b(?:on|at|near|off|along|of|and|corner|between|by|to|from)\s+(?:the\s+)?|[&/@]\s*)(?:(?:[NSEW]|North|South|East|West)\.?\s+)?)"
                       r"(?:" + "|".join(re.escape(c) for c in sorted(CORRIDORS, key=len, reverse=True)) + r")\b(?!\s*\])")

_TOKEN = re.compile(r"\[[a-z]+\]|[A-Za-z][A-Za-z'’]*|\d+[A-Za-z]*|\s+|.", re.DOTALL)
_HOUSE_NUMBER = re.compile(r"^\d{1,5}[A-Za-z]?$")
_ORDINAL = re.compile(r"^\d{1,3}(?:st|nd|rd|th)$", re.IGNORECASE)


def _is_space(token: str) -> bool:
    return token.isspace()


def _name_like(token: str, suffix: str, sentence_start: bool = False, first: bool = False) -> bool:
    lower = token.lower().strip("'’")
    if _ORDINAL.match(token):                       # "5th St"
        return True
    if not token[:1].isalpha():
        return False
    if lower in COMMON or lower in STREET_SUFFIXES:
        # "Park St", "Main Street", "Court St": an ordinary word used as a name. Only when it is written with a capital
        # in the middle of a sentence, sits right before the suffix, and the suffix can only be a street.
        return first and token.istitle() and not sentence_start and suffix in UNAMBIGUOUS_SUFFIXES
    if token[:1].isupper():
        return True
    return suffix in UNAMBIGUOUS_SUFFIXES            # "on centre st", typed without capitals


def _starts_sentence(tokens: List[str], k: int) -> bool:
    j = k - 1
    while j >= 0 and tokens[j].isspace():
        j -= 1
    return j < 0 or tokens[j] in ".!?\n" or "\n" in tokens[j]


def _redact_streets(text: str) -> Tuple[str, int, int]:
    """Replace street names and house addresses. Returns the text and how many of each were replaced."""
    tokens: List[str] = _TOKEN.findall(text)
    keep = [True] * len(tokens)
    replace_at: Dict[int, str] = {}
    streets = addresses = 0
    i = 0
    while i < len(tokens):
        token = tokens[i]
        suffix = token.lower()
        if not (token[:1].isalpha() and suffix in STREET_SUFFIXES):
            i += 1
            continue
        # walk left over up to three name words separated by single spaces (and an optional full stop: "St. Botolph")
        j = i - 1
        names: List[int] = []
        while j >= 1 and len(names) < 3 and _is_space(tokens[j]) and "\n" not in tokens[j]:
            k = j - 1
            if tokens[k] == "." and k >= 1:
                k -= 1
            if not keep[k] or k in replace_at or not _name_like(tokens[k], suffix, _starts_sentence(tokens, k), first=not names):
                break
            names.append(k)
            j = k - 1
        if not names:
            i += 1
            continue
        first = names[-1]
        label = "[street]"
        # a house number just before the name makes it an address
        if first >= 2 and _is_space(tokens[first - 1]) and _HOUSE_NUMBER.match(tokens[first - 2]) and not _ORDINAL.match(tokens[first - 2]):
            first -= 2
            if first >= 2 and tokens[first - 1] in "-–" and _HOUSE_NUMBER.match(tokens[first - 2]):    # "12-14 Adams St"
                first -= 2
            label = "[address]"
            addresses += 1
        else:
            streets += 1
        end = i
        for k in range(first, end + 1):
            keep[k] = False
        replace_at[first] = label
        i = end + 1
    out = "".join(replace_at.get(k, "") if not keep[k] else tokens[k] for k in range(len(tokens)))
    # "corner of Adams and [street]", "[street] & Park": the other half of an intersection
    pair_before = re.compile(r"\b(" + _NAME_WORD + r")(\s*(?:and|&|/|@|at)\s*)(?=\[(?:street|address)\])")
    pair_after = re.compile(r"(\[(?:street|address)\]\s*(?:and|&|/|@)\s*)(" + _NAME_WORD + r")\b")

    def before(match: re.Match) -> str:
        nonlocal streets
        if match.group(1).lower() in COMMON:
            return match.group(0)
        streets += 1
        return f"[street]{match.group(2)}"

    def after(match: re.Match) -> str:
        nonlocal streets
        if match.group(2).lower() in COMMON:
            return match.group(0)
        streets += 1
        return f"{match.group(1)}[street]"

    out = pair_before.sub(before, out)
    out = pair_after.sub(after, out)

    def corridor(match: re.Match) -> str:
        nonlocal streets
        streets += 1
        return f"{match.group(1)}[street]"

    out = _CORRIDOR.sub(corridor, out)
    return out, streets, addresses


def redact(text: object) -> Tuple[str, Dict[str, int]]:
    """Return the text with identifiers replaced, and how many of each kind were replaced."""
    if text is None:
        return "", {}
    out = unicodedata.normalize("NFKC", str(text))
    out = "".join(ch if (ch in "\n\t" or unicodedata.category(ch)[0] != "C") else " " for ch in out)
    counts: Dict[str, int] = {}

    def apply(pattern: re.Pattern, replacement, label: str) -> None:
        nonlocal out
        marker = f"[{label}]"
        had = out.count(marker)
        out = pattern.sub(replacement, out)
        added = out.count(marker) - had
        if added > 0:
            counts[label] = counts.get(label, 0) + added

    def plate_cue(match: re.Match) -> str:
        # Take the pieces that look like a registration ("MA 8XY 451", "1ABC23") and leave the words after them alone.
        pieces = re.findall(r"[A-Za-z0-9]+|[ \-]+", match.group(3))
        taken, has_digit, groups = 0, False, 0
        for index, piece in enumerate(pieces):
            if not piece[0].isalnum():
                continue
            is_state = groups == 0 and piece.lower() in _STATES
            digits = any(ch.isdigit() for ch in piece)
            short_caps = piece.isalpha() and piece.isupper() and len(piece) <= 4
            if not (is_state or digits or short_caps) or groups >= 3 + int(is_state):
                break
            has_digit = has_digit or digits
            groups += 1
            taken = index + 1
        if not has_digit:                                              # "plate missing", "tag on the car": words, not a registration
            return match.group(0)
        rest = "".join(pieces[taken:])
        return f"{match.group(1)}{match.group(2)}[plate]{rest if rest.strip() else rest}"

    def name_cue(match: re.Match) -> str:
        if match.group(3).split()[0].lower().strip(".,'’") in COMMON:
            return match.group(0)
        return f"{match.group(1)}{match.group(2)}[name]"

    apply(EMAIL, "[email]", "email")
    apply(URL, "[url]", "url")
    apply(PHONE, "[phone]", "phone")
    apply(PHONE_SHORT, "[phone]", "phone")
    apply(PLATE_CUE, plate_cue, "plate")
    apply(UNIT, "[unit]", "unit")
    out, streets, addresses = _redact_streets(out)
    if streets:
        counts["street"] = streets
    if addresses:
        counts["address"] = addresses
    apply(NAME_CUE, name_cue, "name")
    apply(SIGNATURE, "- [name]", "name")
    apply(PLATE_TOKEN, "[plate]", "plate")
    apply(LONG_NUMBER, "[number]", "number")
    out = re.sub(r"[ \t]+", " ", out).strip()
    return out, counts


# ---------------------------------------------------------------------------
# Language, without a model: enough to say "English", "another language" or "cannot tell"
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "en": frozenset("the and is in on of to a for has been this that with are at it there was have from not my be by please they no an all over since "
                    "still again here needs need out up as or will can very their car street sidewalk trash parked front blocking".split()),
    "es": frozenset("el la de que y en los las un una por con para está esta no hay del al se calle basura carro favor muy mi es lo su acera frente "
                    "desde hace".split()),
    "pt": frozenset("o de que e em os as um uma por com para está não há do da no na rua lixo carro favor muito meu minha calçada frente desde".split()),
    "fr": frozenset("le la de que et en les un une pour avec est pas il du au rue des sur dans voiture trottoir depuis très mon ma".split()),
    "ht": frozenset("nan yon ki pou ak li yo mwen sa pa gen lari fatra machin tanpri depi devan se te".split()),
    "vi": frozenset("và của là có không được cho này đường xe rác trước nhà tôi đã đang một ở với".split()),
}
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_SCRIPTS = (("LATIN", "latin"), ("CJK", "cjk"), ("HIRAGANA", "cjk"), ("KATAKANA", "cjk"), ("HANGUL", "hangul"), ("CYRILLIC", "cyrillic"),
            ("ARABIC", "arabic"), ("HEBREW", "hebrew"), ("GREEK", "greek"), ("DEVANAGARI", "devanagari"), ("THAI", "thai"), ("ETHIOPIC", "ethiopic"))


def _script(ch: str) -> str:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "other"
    for prefix, label in _SCRIPTS:
        if name.startswith(prefix):
            return label
    return "other"


def language_guess(text: object) -> str:
    """'en', another language code, 'non_latin:<script>', 'unknown', 'too_short' or 'empty'.

    The guess counts very common words of six languages. It is for coverage
    tables ("how much of the text could an English-only method read?"), not
    for routing a request.
    """
    if text is None:
        return "empty"
    cleaned = re.sub(r"\[[a-z]+\]", " ", str(text))
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return "empty"
    scripts: Dict[str, int] = {}
    for ch in letters:
        s = _script(ch)
        scripts[s] = scripts.get(s, 0) + 1
    top = max(scripts, key=scripts.get)
    if top != "latin" and scripts[top] / len(letters) >= 0.5:
        return f"non_latin:{top}"
    words = [w.lower() for w in _WORD.findall(cleaned)]
    if len(words) < 3:
        return "too_short"
    hits = {lang: sum(1 for w in words if w in vocab) for lang, vocab in _STOPWORDS.items()}
    best = max(hits.values())
    if best == 0:
        return "too_short" if len(words) < 6 else "unknown"
    if hits["en"] == best:                                    # ties go to English, the majority language of the feed
        return "en"
    return max(hits, key=hits.get)


def text_stats(text: object) -> Dict[str, float]:
    """Sizes of a description. Computed before redaction and safe to keep: they say nothing about who wrote it."""
    raw = "" if text is None else str(text)
    stripped = raw.strip()
    words = _WORD.findall(stripped)
    letters = sum(ch.isalpha() for ch in stripped)
    return {
        "n_chars": float(len(stripped)),
        "n_words": float(len(words)),
        "n_digits": float(sum(ch.isdigit() for ch in stripped)),
        "share_upper": float(sum(ch.isupper() for ch in stripped) / letters) if letters else 0.0,
        "n_exclaim": float(stripped.count("!")),
        "n_lines": float(stripped.count("\n") + 1 if stripped else 0),
    }
