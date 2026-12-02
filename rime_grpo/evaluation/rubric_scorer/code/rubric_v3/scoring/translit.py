"""Script-independent consonant skeletons so a romanised quote ("arre", "bhool")
can be compared with a native-script transcript (Devanagari or Tamil) deterministically.
Coarse classes on purpose (aspiration, retroflex/dental, voicing are merged): the
transcript check must avoid false alarms, so it only says "absent" when even the
coarse skeleton is missing."""
import re
import unicodedata

NUKTA = "\u093c"
CLASSES = {}
for chars, cls in [
    ("कखगघङ", "K"), ("चछजझ", "C"), ("ञ", "N"), ("टठडढतथदध", "T"), ("णन", "N"),
    ("पफबभ", "P"), ("म", "M"), ("य", "Y"), ("रऱलळऴ", "R"), ("व", "V"), ("शषस", "S"), ("ह", "H"),
    # Tamil
    ("க", "K"), ("சஜ", "C"), ("ஞணநன", "N"), ("டத", "T"), ("ப", "P"), ("ம", "M"), ("ய", "Y"),
    ("ரறலளழ", "R"), ("வ", "V"), ("ஶஷஸ", "S"), ("ஹ", "H"),
]:
    for ch in chars:
        CLASSES[ch] = cls
CLASSES["\u0902"] = "N"   # anusvara
CLASSES["\u0901"] = "N"   # candrabindu
# consonant + nukta (Devanagari)
NUKTA_CLASSES = {"क": "K", "ख": "K", "ग": "K", "ज": "S", "ड": "R", "ढ": "R", "फ": "P", "य": "Y"}
PRECOMPOSED = {"\u0958": "K", "\u0959": "K", "\u095a": "K", "\u095b": "S", "\u095c": "R",
               "\u095d": "R", "\u095e": "P", "\u095f": "Y"}

LATIN = [("ndr", "NR"), ("chh", "C"), ("ch", "C"), ("sh", "S"), ("zh", "R"), ("th", "T"), ("dh", "T"),
         ("kh", "K"), ("gh", "K"), ("ph", "P"), ("bh", "P"), ("jh", "C"),
         ("k", "K"), ("g", "K"), ("q", "K"), ("c", "C"), ("j", "C"), ("t", "T"), ("d", "T"),
         ("p", "P"), ("b", "P"), ("f", "P"), ("m", "M"), ("n", "N"), ("r", "R"), ("l", "R"),
         ("y", "Y"), ("v", "V"), ("w", "V"), ("s", "S"), ("z", "S"), ("x", "KS"), ("h", "H")]


def _collapse(s):
    s = s.replace("H", "")  # aspiration / h is too unstable across romanisations
    return re.sub(r"(.)\1+", r"\1", s)


def skeleton(word):
    word = unicodedata.normalize("NFC", word or "").lower()
    if not re.search(r"[a-z]", word):
        word = unicodedata.normalize("NFD", word)  # split precomposed nukta letters
    if re.search(r"[a-z]", word):
        out, i = [], 0
        while i < len(word):
            for pat, cls in LATIN:
                if word.startswith(pat, i):
                    out.append(cls)
                    i += len(pat)
                    break
            else:
                i += 1
        return _collapse("".join(out))
    out = []
    for i, ch in enumerate(word):
        if ch == NUKTA:
            continue
        if i + 1 < len(word) and word[i + 1] == NUKTA and ch in NUKTA_CLASSES:
            out.append(NUKTA_CLASSES[ch])
        else:
            out.append(PRECOMPOSED.get(ch, CLASSES.get(ch, "")))
    return _collapse("".join(out))


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
