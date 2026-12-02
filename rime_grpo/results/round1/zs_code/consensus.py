"""Five runs -> one consensus (majority vote) and a stability number per ground-truth atom."""
import collections, difflib, statistics
from common2 import TIME_TOL


def norm_label(s): return " ".join(str(s or "").lower().replace("-", " ").split())


def tol(unit, v):
    u = (unit or "").lower(); v = abs(v or 0)
    if u == "hz": return max(10.0, 0.12 * v)
    if u in ("st", "semitones"): return 2.0
    if u == "db": return 6.0
    if u == "ms": return max(150.0, 0.25 * v)
    if u in ("s", "sec"): return max(0.25, 0.2 * v)
    if u == "syll_per_s": return 1.0
    if u in ("pct", "%"): return 15.0
    return max(0.15 * v, 0.5)


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def consensus_atoms(runs, registry):
    n = len(runs); need = n // 2 + 1; by = collections.defaultdict(list)
    for ri, atoms in enumerate(runs):
        for a in atoms: by[a["id"]].append((ri, a))
    out = []
    for aid, items in by.items():
        timed = sum(a["start"] is not None for _, a in items) > len(items) / 2
        groups = []
        if timed:
            items = sorted([x for x in items if x[1]["start"] is not None], key=lambda x: x[1]["start"])
            cur = []
            for x in items:
                if cur and x[1]["start"] - cur[-1][1]["start"] > 0.5: groups.append(cur); cur = []
                cur.append(x)
            if cur: groups.append(cur)
        else:
            seen, g = set(), []
            for ri, a in items:
                if ri not in seen: seen.add(ri); g.append((ri, a))
            groups = [g]
        for g in groups:
            if len({ri for ri, _ in g}) < need: continue
            atoms = [a for _, a in g]
            lab = collections.Counter(norm_label(a["label"]) for a in atoms if a["label"]).most_common(1)
            if lab: lab = [(next(a["label"] for a in atoms if norm_label(a["label"]) == lab[0][0]), lab[0][1])]
            out.append({"item": registry.get(aid, {}).get("item") or atoms[0]["item"], "id": aid,
                        "label": lab[0][0] if lab else "", "value": _med([a["value"] for a in atoms]),
                        "unit": next((a["unit"] for a in atoms if a["unit"]), None),
                        "start": _med([a["start"] for a in atoms]), "end": _med([a["end"] for a in atoms]), "src": None})
            if out[-1]["start"] is not None and out[-1]["end"] is not None and out[-1]["end"] < out[-1]["start"]:
                out[-1]["end"] = out[-1]["start"]
    return out


def medoid_description(descs):
    descs = [d for d in descs if d and d.strip()]
    if not descs: return ""
    if len(descs) < 3: return descs[0]
    sc = [sum(difflib.SequenceMatcher(None, a, b).ratio() for b in descs if b is not a) for a in descs]
    return descs[max(range(len(descs)), key=lambda i: sc[i])]


def stability(g, runs):
    """How much do the runs agree about this ground-truth atom? 1 = identical every time (or absent every time)."""
    n = len(runs); present = []
    for atoms in runs:
        c = [a for a in atoms if a["id"] == g["id"]]
        if not c: continue
        if g["start"] is not None and any(a["start"] is not None for a in c):
            c = sorted([a for a in c if a["start"] is not None], key=lambda a: abs(a["start"] - g["start"]))
        present.append(c[0])
    absent = (n - len(present)) / n
    if not present: return 1.0
    if g["start"] is not None:
        m = _med([a["start"] for a in present if a["start"] is not None])
        agree = sum(a["start"] is not None and abs(a["start"] - m) <= TIME_TOL for a in present)
    elif g["value"] is not None and any(a["value"] is not None for a in present):
        m = _med([a["value"] for a in present]); t = tol(g["unit"], m)
        agree = sum(a["value"] is not None and abs(a["value"] - m) <= t for a in present)
    else:
        agree = collections.Counter(norm_label(a["label"]) for a in present).most_common(1)[0][1]
    return round(max(agree / n, absent), 3)
