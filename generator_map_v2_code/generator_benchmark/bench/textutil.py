"""Small text helpers shared by the adapters."""
import hashlib
import re


_FEM = re.compile(r"\b(woman|women|female|girl|lady|she|her)\b", re.I)
_MAL = re.compile(r"\b(man|men|male|boy|gentleman|he|his)\b", re.I)


def guess_gender(description: str) -> str:
    """'female' or 'male' from the first mention in the description (default female)."""
    head = description[:600]
    f, m = _FEM.search(head), _MAL.search(head)
    if f and m:
        return "female" if f.start() < m.start() else "male"
    return "male" if m else "female"


def seed_for(model: str, item_id: str, k: int, base: int = 0) -> int:
    """A reproducible 31-bit seed for one (model, item, sample)."""
    return int(hashlib.sha256(f"{base}|{model}|{item_id}|{k}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def pick(options: list, k: int, item_id: str):
    """Deterministic choice that varies with the sample index k (so the K samples of one item use different voices)."""
    start = int(hashlib.sha256(item_id.encode()).hexdigest()[:6], 16)
    return options[(start + k) % len(options)]
