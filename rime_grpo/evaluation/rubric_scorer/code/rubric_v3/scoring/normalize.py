"""Text helpers: description cut, word normalisation, content words."""
import re
import unicodedata

from configs import rubric_config as RC

# \w plus Indic combining signs (Devanagari..Sinhala blocks), so vowel signs stay inside words
_WORD = re.compile(r"[\w\u0900-\u0dff'\-]+", re.UNICODE)


def nfc(s):
    return unicodedata.normalize("NFC", s or "")


def words(s):
    return _WORD.findall(nfc(s).lower())


def cut_description(text, max_words=None):
    """Keep the first N words (default DESCRIPTION_MAX_WORDS) with original spacing."""
    max_words = max_words or RC.DESCRIPTION_MAX_WORDS
    text = nfc(text)
    count = 0
    for m in re.finditer(r"\S+", text):
        count += 1
        if count == max_words:
            return text[: m.end()]
    return text


def content_words(s):
    stop = set(RC.STOPWORDS)
    return [w for w in words(s) if w not in stop and not w.isdigit() and len(w) > 1]


def norm_text(s):
    s = nfc(s).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def in_first_words(quote, text, max_words=None):
    """True when the quote (normalised) occurs inside the first N words of text."""
    if not quote:
        return False
    return norm_text(quote) in norm_text(cut_description(text, max_words))
