"""Compare one captioner run (flat atoms + description) with the ground-truth atoms, atom by atom."""
import collections
import numpy as np
from scipy.optimize import linear_sum_assignment
from common2 import WEIGHT, AXIS, HEDGE, TIME_TOL
from consensus import tol, norm_label


def atom_text(a):
    t = a["id"].replace("_", " ") + ": " + (a["label"] or "")
    if a["value"] is not None: t += f" ({a['value']:g} {a['unit'] or ''})".replace(" )", ")")
    if a["start"] is not None: t += f" from {a['start']:.2f}s to {(a['end'] if a['end'] is not None else a['start']):.2f}s"
    return t.strip()


class Judges:
    """Qwen is the primary verdict, DeBERTa the second opinion; agreement of the two is the 'judge trust'."""
    def __init__(self, qwen=None, nli=None): self.q, self.n, self.cache = qwen, nli, {}

    def ask(self, field, gt_t, cap_t):
        k = (gt_t, cap_t)
        if k not in self.cache:
            q = self.q.verdict(field, gt_t, cap_t) if self.q else None
            n = self.n.verdict(field, gt_t, cap_t) if self.n else None
            prim = q or n or "not_mentioned"
            trust = 1.0 if (q and n and q == n) else 0.5 if (q and n) else 0.75
            self.cache[k] = (prim, q, n, trust)
        return self.cache[k]


def _pair(gts, runs):
    """index of gt atom -> run atom or None. Same atomic_id only; Hungarian on time / value when several."""
    by = collections.defaultdict(list)
    for r in runs: by[r["id"]].append(r)
    gid = collections.defaultdict(list)
    for i, g in enumerate(gts): gid[g["id"]].append(i)
    res = {i: None for i in range(len(gts))}
    for aid, idx in gid.items():
        c = by.get(aid, [])
        if not c: continue
        if len(idx) == 1 and len(c) == 1 and gts[idx[0]]["start"] is None:
            res[idx[0]] = c[0]; continue
        cost = np.zeros((len(idx), len(c)))
        for a, i in enumerate(idx):
            for b, r in enumerate(c):
                g = gts[i]
                if g["start"] is not None and r["start"] is not None:
                    cost[a, b] = abs(g["start"] - r["start"]) + abs((g["end"] or g["start"]) - (r["end"] or r["start"]))
                elif g["value"] is not None and r["value"] is not None:
                    cost[a, b] = abs(g["value"] - r["value"]) / max(tol(g["unit"], g["value"]), 1e-6)
                else: cost[a, b] = 1.0 if g["start"] is not None else 0.0
        for a, b in zip(*linear_sum_assignment(cost)): res[idx[a]] = c[b]
    return res


def compare(gts, runs, desc, J, desc_fallback=True):
    words = (desc or "").split(); d300 = " ".join(words[:300])        # PS: only the first 300 words are read
    pairs = _pair(gts, runs); recs = []; ridx = {id(x): j for j, x in enumerate(runs)}
    for i, g in enumerate(gts):
        r = pairs[i]; gt_t = atom_text(g)
        rec = {"i": i, "id": g["id"], "item": g["item"], "axis": AXIS.get(g["item"], "sound"), "w": WEIGHT.get(g["item"], 1.0),
               "gt": gt_t, "got": atom_text(r) if r else None, "status": "missed", "trust": 1.0, "via": "json", "qwen": None, "nli": None, "ri": ridx.get(id(r)) if r else None}
        timed = g["start"] is not None
        if r is None:
            if desc_fallback and d300 and not timed:                  # fact may be stated in the prose only
                prim, q, n, tr = J.ask(g["id"], gt_t, d300)
                ok = prim == "entails" and (n in (None, "entails") or q is None)
                if ok: rec.update(status="stated", via="description")
                elif prim == "contradicts" and n != "entails": rec.update(status="contradicted", via="description")
                rec.update(qwen=q, nli=n, trust=tr)
        elif HEDGE.search(r["label"] or "") or HEDGE.search(str(r.get("src") or "")):
            rec["status"] = "hedged"
        elif timed:
            if r["start"] is None: rec["status"] = "mistimed"
            else:
                ds, de = abs(g["start"] - r["start"]), abs((g["end"] if g["end"] is not None else g["start"]) - (r["end"] if r["end"] is not None else r["start"]))
                if ds > TIME_TOL or de > TIME_TOL: rec["status"] = "mistimed"
                elif g["value"] is not None and r["value"] is not None:
                    rec["status"] = "stated" if abs(g["value"] - r["value"]) <= tol(g["unit"], g["value"]) else "contradicted"
                else: rec["status"] = "stated"
        elif g["value"] is not None and r["value"] is not None:
            rec["status"] = "stated" if abs(g["value"] - r["value"]) <= tol(g["unit"], g["value"]) else "contradicted"
        else:                                                         # label atoms: judged
            if norm_label(g["label"]) == norm_label(r["label"]) and g["label"]: rec["status"] = "stated"
            else:
                prim, q, n, tr = J.ask(g["id"], gt_t, atom_text(r))
                rec.update(status={"entails": "stated", "contradicts": "contradicted"}.get(prim, "missed"), qwen=q, nli=n, trust=tr)
        recs.append(rec)
    return recs, len(words)
