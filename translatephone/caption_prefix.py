"""Choose provisional German translation units from successive Whisper hypotheses."""

_PUNCT = '.,!?;:…„“”"()'
_COORDINATORS = set("und aber sondern denn doch deshalb deswegen daher".split())
_MODALS = set("""
    kann kannst können könnt konnte konnten könnte könnten muss musst müssen müsst musste mussten
    darf darfst dürfen dürft durfte soll sollst sollen sollt sollte sollten will willst wollen wollt
    wollte möchte möchten mag mögen würde würden werde wirst wird werden werdet
""".split())
_HABEN = set("habe hast hat haben habt hatte hatten hätte hätten".split())
_SUBORDINATORS = set("dass damit weil wenn bevor sobald falls nachdem obwohl während solange".split())
_DETERMINERS = set("""
    der die das den dem des ein eine einen einem einer eines im am zum zur dieser diesen diesem
    ihr ihre ihren ihrem ihrer ihres unser unsere unseren unserer mein meine meinen meinem meiner
""".split())
_OPEN_END = _MODALS | _HABEN | _COORDINATORS | set("""
    am an auf aus außer bei bis das dass dem den der des die durch ein eine einem einen einer eines
    als falls für gegen im in indem ins ist sind mit nach noch nur ob ohne per schon seit um unter
    vom von vor weil wenn wie zu zum zur über nicht kein keine keinem keinen keiner keines leider
    dieser diese dieses diesen diesem ihr ihre ihren ihrem ihrer ihres unser unsere unseren unserer
    unsrem einig einige etwas sehr sowohl weder oder dann
""".split())
_NON_VERBS = _OPEN_END | set("morgen gestern ihnen selbst drinnen draußen inzwischen jetzt erst".split())
_GREETINGS = {("guten", "tag"), ("guten", "morgen"), ("guten", "abend"), ("vielen", "dank")}


def _word(token):
    return token.strip(_PUNCT).casefold()


def clause_break(words, index):
    """A clause separates this prefix from the following words in the new decode."""
    if not 0 < index < len(words):
        return False
    last = words[index - 1].rstrip('“”"')
    # A German ordinal ('am 18. Mai') is not a sentence boundary.
    return (last.endswith((',', ';', ':', '!', '?')) or
            (last.endswith('.') and not last[:-1].isdigit()) or
            _word(words[index]) in _COORDINATORS)


def _verb_ending(token, endings):
    bare = token.strip(_PUNCT)
    return bare.islower() and bare not in _NON_VERBS and bare.endswith(endings)


def _predicate_at_end(words, endings):
    # Adjective endings in "den kommenden [Monat]" resemble an infinitive.
    return (len(words) > 1 and _word(words[-2]) not in _DETERMINERS
            and _verb_ending(words[-1], endings))


def _ready(words, *, confirmed):
    terms = tuple(map(_word, words))
    if len(terms) < 3:
        return terms in _GREETINGS
    # Some prepositions also complete a separable verb ("wir rufen ... an").
    closes_verb = terms[-1] == 'an' and any(w in {'rufe', 'rufst', 'ruft', 'rufen'} for w in terms[:-1])
    modal = any(w in _MODALS for w in terms)
    infinitive = ('en', 'eln', 'ern', 'tun')
    modal_at_end = terms[-1] in _MODALS and _predicate_at_end(words[:-1], infinitive)
    if not terms[-1] or (terms[-1] in _OPEN_END and not (closes_verb or modal_at_end)):
        return False
    if modal:
        # In German the action (and often its negation) comes after the objects.
        return confirmed and (modal_at_end or _predicate_at_end(words, infinitive))
    if terms[0] in _SUBORDINATORS or any(w in _HABEN for w in terms):
        # "Wir haben Ihren Antrag ..." alone gives no decision about the request.
        return _predicate_at_end(words, ('en', 't'))
    return True


def compatible_prefix(source, current):
    """Match complete words across punctuation edits and retract newly negated drafts."""
    old, new = source.split(), current.split()
    if not old or len(new) < len(old) or any(_word(a) != _word(b) for a, b in zip(old, new)):
        return False
    for i in range(len(old), len(new)):
        if clause_break(new, i):
            break
        term = _word(new[i])
        if term == 'nicht' or term in {'kein', 'keine', 'keinen', 'keiner', 'keinem', 'keines'}:
            return False
    return True


def stable_phrase(previous: str, current: str, *, early_pause=False) -> str:
    """Return a useful prefix. An interior clause boundary can precede the next decode."""
    words = current.split()
    matched = 0
    for old, new in zip(previous.split(), words):
        if _word(old) != _word(new):
            break
        matched += 1
    limit = len(words) if early_pause else matched
    if (len(words) >= 3 and matched >= len(words) - 1 and
            _verb_ending(words[-1], ('t', 'en')) and words[-1].endswith(('.', '!', '?'))):
        # Two decodes already agree on the lead-in. The new last verb closes it.
        limit = len(words)
    start = best = 0
    for i in range(1, len(words) + 1):
        boundary = clause_break(words, i)
        if (boundary or i == limit) and _ready(words[start:i], confirmed=boundary or i <= matched):
            best = i
            if boundary:
                start = i
    result = ' '.join(words[:best])
    return result if compatible_prefix(result, current) else ''
