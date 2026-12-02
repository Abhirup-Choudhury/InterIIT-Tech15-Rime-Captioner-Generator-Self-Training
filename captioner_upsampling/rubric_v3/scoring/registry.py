"""Read-only access to the claims-schema registry (schema/atoms_v3.json).
The registry is the single source of truth for atoms, values, units, groups, filled_by."""
import json
from functools import lru_cache

from configs import paths


@lru_cache(maxsize=None)
def load():
    with open(paths.ATOMS_FILE, encoding="utf-8") as f:
        return json.load(f)


def version():
    return load()["schema_version"]


def api_schema_version():
    return load().get("api_schema_version")


def atoms():
    return load()["atoms"]


def atom(name):
    return atoms().get(name)


def values(name):
    a = atom(name)
    return list(a["values"]) if a else []


def unit(name):
    a = atom(name)
    return a.get("unit") if a else None


def group_of(name):
    a = atom(name)
    return a["group"] if a else None


def groups():
    return list(load()["groups"])


def group_atoms(group):
    return [n for n, a in atoms().items() if a["group"] == group]


def filled_by(name):
    a = atom(name)
    return a.get("filled_by") if a else None


def atoms_filled_by(kind):
    return [n for n, a in atoms().items() if a.get("filled_by") == kind]


def code_atomics():
    """CODE_ATOMICS derived from the registry (never hard-coded)."""
    return atoms_filled_by("code")


def claim_fields():
    return list(load()["claim_fields"])


def hedge_words():
    return list(load().get("hedge_words", []))
