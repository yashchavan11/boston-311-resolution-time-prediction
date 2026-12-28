"""Bounded text normalization used by the frozen model. No retrieval or retention.

The human-written public works vocabulary preserves terms in all caps.
These rules reduce identifiers but cannot guarantee anonymity. The portable
demonstration processes only the fixed fictional scenarios.
"""
import re
import unicodedata

from .ensemble import check


WORDS = tuple(sorted(set("""
hole holes pothole potholes crater craters dip dips bump bumps raised sunken broken cracked crack cracks uneven loose ruts buckled sidewalk
sidewalks curb curbs ramp ramps concrete asphalt cobblestone brick bricks paving pavers pavement paved roadway road roads street streets parking
lane lanes bike bikes bicycle bicycles tire tires wheel wheels hubcap vehicle vehicles truck trucks driver drivers car cars bus buses parked flat
damaged damage damaging patch patches cover covers plate plates manhole sewer iron grate grates drain drains drainage trench utility hydrant
pipe pipes leaking leak water flooding flooded pond puddle rain snow ice icy slush salt sinkhole subsidence sinking slope drop gap edge surface
driveway driveways garage median island roadway crossing crosswalk intersection corner middle center both side sides left right front back behind
between beside along next bottom top outside inside directly opposite entrance exit near across adjacent toward around upstairs downstairs
intersection intersections sidewalk walk walking walkway path trail path pedestrian pedestrians wheelchair stroller access accessible inaccessible
blocked blocking obstruction obstructing obstructed obstruct block passage impassable unable pass impossible avoid swerve swerving trip tripping
tripped fall fell fallen injury injuries injured hurt child children kids student students seniors elderly disabled handicapped disability
hazard hazardous hazards risk dangerous danger safety unsafe safe urgent emergency fix fixed please need needs reported reporting report prior
previous already still again repeatedly repeat multiple many several ongoing persistent continually constant always another every each never
today tonight yesterday morning afternoon evening night daily weekly weekend weekends weeks month months year years hour hours days day long
ago recent recently previous continuing last back since came left failed issue issues problem problems worse worst getting bad terrible really very
small tiny few patchy medium big large larger largest huge massive giant deep severe major wide high considerable much heavy entire whole full
inch inches feet foot ft tall length half couple single double three one two four five ten first second
trash garbage waste debris bag bags rubbish litter littering dumped dumping dump pickup collection picked collected household yard residential
commercial business restaurant park playground bench benches grass field area public private property vacant lot alley path cut fence school gate
locked unlocked narrow tight limited reach wall building apartment house residential walk stairs open closed entry equipment access cleaning
container containers barrel barrels bin bins dumpster dumpsters overflowing overflow full overloaded empty overflowing spilled spill torn ripped
plastic paper boxes cardboard bottle bottles glass beer cans cup cups cigarette cigarettes food clothes clothing ground scattered mess dirty
furniture couch mattress mattresses appliance appliances metal wood wooden construction pile piles loose scraps material materials discarded items
dog animal animals rats rat rodents rodent mice odor smells smell flies attract attracting needles needle standing weeds leaves leaf cut brush
tree trees branch branches limb limbs storm wind stormwater dead dying stump stumps trunk roots root crack bark split snapped hanging fell
falling overhanging overgrown sagging blocking broken uprooted leaning remove removal trim trimming trimmed pruning prune maintained maintenance
utility cable wire wires line lines power electrical live down fallen risk leaning pole poles light lights streetlight streetlights lighting lamp
lamps bulb bulbs flicker flickering intermittent dim dark darkness flashing working works out outage outages off on burnt night nighttime lit
led signal signals traffic sign signs visibility view blocking lighting missing fixture knocked fallen hit pedestrian curve school students rear
equipment construction temporary repair repairs repaired repairman worker workers crew department called unresolved response responded service request
tried clear cleared along entrance section intersection street trees cars safely travel driving path frequent hazard someone area near broken cover
not no left there this same now needs time times continues water basin catch wet icy line meter cover dangerous location trench
basura calle luz hoyo bache arbol acera escombros
""".split())))
WORDS = tuple(w for w in WORDS if w not in {"fixed","closed","responded","crew","department","worker","workers","repaired"})
STOP = re.compile(r"(?i)\b(?:case\s+(?:closed|resolved|noted|transferred|referred|reopened)|closure\s+(?:date|reason|comment)|"
                 r"close\s+(?:date|reason)|work\s*order\s+(?:complete|number|closed)|resolved\s*[:\-]|"
                 r"assigned\s+(?:to|department)|status\s*[:=]|completion\s+(?:date|note)|inspection\s+result|"
                 r"closed\s+by|last\s+updated|department\s+response|resolution\s*[:=]|employee\s+note|case\s+number)")
PRIVATE = re.compile(r"(?i)https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+|@[a-z0-9._-]+|"
                    r"\b[a-z0-9-]*\d[a-z0-9-]*\b|(?:\+?\d[\s().+-]*){7,}")

EXCLUDE = re.compile(r'(?i)unknown|^other$|homeless|unhoused|suicide|sexual|domestic violence|needle|overdose|medical|mental health|child abuse|assault|victim|addiction|firearm|suicid|death investigation|homicide|elderly|welfare|personal information|drug activity|human waste|emergency shelter|patient|disability|missing person')

EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\S*://\S+|www\.\S+|@\S+|\b[a-z0-9_.-]+\.(?:com|org|gov|edu|us|net|info|io)\b")

NUMBER = re.compile(r'\b[\w-]*\d[\w.-]*\b')

IDENT = re.compile(r"(?i)\b(?:license\s*(?:plate)?|plate|registration|reg(?:istration)?\s*(?:no|number)|caller(?:'s)?\s*(?:name|info)|contact|address|tel(?:ephone)?|e-?mail|name|resident(?:'s)?\s*(?:name|phone)|apartment|apt|unit|suite|my name is|call me|i am|this is)\s*(?:is|[:#=.-])?\s*(?:\S+\s*){1,3}")

STREET = re.compile(r"(?i)(?:\b[\w'-]+\s+){1,3}(?:street|st|ave|avenue|blvd|boulevard|rd|road|parkway|pkwy|pl|place|sq|square|drive|dr|court|ct|lane|ln|way|terrace|ter|circle|cir)\b")

ADMIN = re.compile(r"(?i)\b(?:closed\s+(?:at|on|as|by|for)|case\s+(?:note|status|open|update|complete|duplicate|inspected)|duplicate\s+of|work\s*order\b|updated?\s+(?:at|on|by)|submitted\s+by|assigned\s+to|internal\s+note|request\s+(?:closed|resolved|completed|transferred|assigned|updated)|staff\s+response|resolution\b|resolved\b|completed\s+by|referred\s+to|transferred\s+to|inspection\s+(?:result|status)|after\s+photo|before\s+photo\s*:|employee\s+id)\b")

HINT = re.compile(r"(?i)\b(?:ssn|suicid\w*|overdose|sexual assault|domestic violence|medical emergency|social security|credit card|bank account|unconscious|personal identification)\b")

PUBLIC_WORKS = frozenset(WORDS)

DROP = re.compile(r'(?i)^(?:closed|repaired|resolved|assigned|completed|transferred|staff|inspected|resolving|employee|department|verified|responded|workorder|duplicate|submitted|deleted|redirected|reopened|referred|cancelled|canceled|pending|name|telephone|caller|constituent)$')


def reduce_text(text):
    """Bound, reduce identifiers, truncate administrative suffixes and remove boilerplate.
    This minimizes exposure. It cannot certify anonymization or historical immutability.
    """
    if not isinstance(text, str) or not text.strip(): return ''
    s = unicodedata.normalize('NFKC', text[:1800])
    s = STOP.split(s, maxsplit=1)[0]
    s = ADMIN.split(s, maxsplit=1)[0]
    if HINT.search(s): return ''
    def mask_location(match):
        # Preserve generic condition words, without retaining a house number or name.
        return ' '+' '.join(w for w in match.group().lower().split() if w in PUBLIC_WORKS)+' '
    s = STREET.sub(mask_location, s)
    for pat in (EMAIL, IDENT, PRIVATE, NUMBER):
        s = pat.sub(' ', s)
    terms = []
    for item in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", s, flags=re.UNICODE)[:230]:
        t = item.lower()
        if len(t)>27 or DROP.fullmatch(t): continue
        if t not in PUBLIC_WORKS and (item.isupper() or (item[0].isupper() and len(terms)>0)): continue
        terms.append(t)
    phrase = ' '.join(terms)[:1500].strip()
    check(not re.search(r'[\d@:/\\]', phrase))
    return phrase


MEDIA_WORDS = re.compile(r'(?i)\b(?:pic|pics|photo|photos|photograph|photographs|image|images|pictured|picture|pictures|attachment|attachments|attached|screenshot|screenshots|upload|uploaded|video|videos)\b')


def clean(value):
    x = reduce_text(value)
    return ' '.join(MEDIA_WORDS.sub(' ',x).split())[:1500]
