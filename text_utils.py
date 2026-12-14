"""Text cleaning shared by the sentiment notebook and Streamlit app.

The pipeline lowercases text, strips links and HTML, expands contractions,
removes stop-words, lemmatises and fuses negations ("not good" becomes
"not_good") so that a bag-of-words model can tell them apart.
"""
import re

import simplemma

_STOP_WORD_TEXT = """
i me my myself we our ours ourselves you your yours yourself yourselves he
him his himself she her hers herself it its itself they them their theirs
themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or
because as until while of at by for with about between into through during
before after above below to from up down in out on off over under again
further then once here there when where why how all any both each few more
most other some such own same so than too very s t can will just should now
would could also get got one even really
"""

NEGATIONS = frozenset({
    "not", "no", "nor", "never", "none", "nothing", "nobody", "nowhere",
    "neither", "cannot", "without", "hardly",
})
STOP_WORDS = frozenset(_STOP_WORD_TEXT.split()) - NEGATIONS

# Negations that are joined to the word that follows them.
_FUSIBLE = frozenset(
    {"not", "no", "never", "without", "hardly", "neither", "nor"}
)

# Applied in order: special cases must come before the generic "n't" rule.
_REPLACEMENTS = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"(https?://\S+|www\.\S+)", " "),  # links
        (r"<[^>]+>", " "),                  # HTML tags
        (r"\*", " "),                       # masked words such as "**"
        (r"\bwon't\b", "will not"),
        (r"\bcan't\b", "can not"),
        (r"\bcannot\b", "can not"),
        (r"\bain't\b", "is not"),
        (r"n't\b", " not"),
        (r"'re\b", " are"),
        (r"'ll\b", " will"),
        (r"'ve\b", " have"),
        (r"'m\b", " am"),
        (r"'d\b", " would"),
        (r"'s\b", " "),                     # possessives
        (r"[^a-z\s]", " "),                 # digits, punctuation, emojis
    )
)


def _normalise(text: str) -> str:
    """Lowercase the text and apply every regex replacement."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    for pattern, replacement in _REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return text


def _is_meaningful(word: str) -> bool:
    """Return True for negations and for longer non-stop-words."""
    return word in NEGATIONS or (len(word) > 1 and word not in STOP_WORDS)


def _fuse_negations(tokens: list[str]) -> list[str]:
    """Join each negation to the next token, unless that is a negation."""
    fused = []
    remaining = iter(enumerate(tokens))
    for index, word in remaining:
        following = tokens[index + 1:index + 2]
        if word in _FUSIBLE and following and following[0] not in NEGATIONS:
            fused.append(f"{word}_{following[0]}")
            next(remaining)  # the following token has been consumed
        else:
            fused.append(word)
    return fused


def clean_text(text: str, lemmatize: bool = True) -> str:
    """Return a cleaned, space-separated version of a review.

    Args:
        text: Raw review. Anything that is not a string yields "".
        lemmatize: Whether to reduce words to their dictionary form.
    """
    if not isinstance(text, str):
        return ""
    tokens = [w for w in _normalise(text).split() if _is_meaningful(w)]
    if lemmatize:
        lemmas = (simplemma.lemmatize(w, lang="en") for w in tokens)
        tokens = [w for w in lemmas if w not in STOP_WORDS]
    return " ".join(_fuse_negations(tokens))
