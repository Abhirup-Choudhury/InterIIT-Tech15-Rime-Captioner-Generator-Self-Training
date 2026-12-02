"""Stage A report: every variant against the raw base_v2 samples on the same items (main venv).

Per variant: paired bootstrap of relevance / diversity / intelligibility / total (ft.compare.paired), the DSP-checked
relevance by item type, CER and broken audio, the fixed natural-speech checks (artefacts, timing, one voice), the
naturalness proxy round vs round (proxy_v1: raw vs rendered on the same descriptions), and what the renderer did
(claims failing, edits kept / reverted, capped). Plus a blind A/B listening sheet (raw vs one variant)."""
import collections
import csv
import json
import random
import shutil

import numpy as np

from . import paths  # noqa: F401
from .paths import REPORTS
from .targets import GROUP_OF


def _h01(s: str) -> float:
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def subset_metrics(res, items: set) -> dict:
    from scoring import store
    S = [s for s in store.read_table(res, "samples") if s["clip_id"] in items and not s["rejected"]]
    C = [c for c in store.read_table(res, "checks") if c["clip_id"] in items]
    cer = [s["cer"] for s in S if s["cer"] is not None]
    out = {"cer": float(np.mean(cer)) if cer else None, "broken": float(np.mean([bool(s["broken"]) for s in S])) if S else None}
    for name in ("no_artefacts", "natural_timing", "one_voice"):
        v = [c["met"] for c in C if c["atomic_id"] == name and c["route"] == "fixed" and c["met"] is not None]
        out[f"fixed_{name}"] = float(np.mean(v)) if v else None
    by = collections.defaultdict(list)
    for c in C:
        if c["route"] == "dsp" and c["met"] is not None:
            by[GROUP_OF.get(c["atomic_id"], "other")].append(bool(c["met"]))
    out["dsp_met"] = {g: float(np.mean(v)) for g, v in sorted(by.items())}
    return out


def render_stats(log_file) -> dict:
    st = collections.defaultdict(lambda: collections.Counter())
    before, after = collections.Counter(), collections.Counter()
    for l in open(log_file, encoding="utf-8"):
        r = json.loads(l)
        for g, v in r["before"].items():
            before[g] += v[0]
            after[g] += r["after"][g][0]
        for g, e in r["actions"].items():
            c = st[g]
            c["samples"] += 1
            c["failing"] += e.get("failing", 0)
            if e.get("failing"):
                c["with_failing"] += 1
                c["kept"] += int("net" in e and not e.get("reverted"))
                c["reverted"] += int(bool(e.get("reverted")))
                c["no_edit"] += int("net" not in e)
                c["capped"] += int(e.get("capped") or 0)
                c["errors"] += int("error" in e)
    return {"actions": {g: dict(c) for g, c in st.items()}, "dsp_met_before": dict(before), "dsp_met_after": dict(after)}


def listening(base_dir, var_dir, items: list[str], name: str, n_per_lang: int = 10) -> str:
    from scoring import store
    meta = {i["clip_id"]: i for i in store.read_table(var_dir / "results", "items")}
    out = REPORTS / f"{name}_listening"
    shutil.rmtree(out, ignore_errors=True)
    pick = []
    for lang in ("hindi", "tamil"):
        ids = sorted((c for c in items if meta.get(c, {}).get("language") == lang), key=lambda c: _h01("listen|" + c))
        pick += ids[:n_per_lang]
    rng, key, rows = random.Random(0), {}, []
    for n, c in enumerate(pick, 1):
        dsp_a = rng.random() < 0.5
        d = out / f"{n:02d}"
        d.mkdir(parents=True)
        shutil.copy(var_dir / c / "0.wav" if dsp_a else base_dir / c / "0.wav", d / "A.wav")
        shutil.copy(base_dir / c / "0.wav" if dsp_a else var_dir / c / "0.wav", d / "B.wav")
        key[f"{n:02d}"] = {"clip_id": c, "dsp": "A" if dsp_a else "B"}
        rows.append({"n": f"{n:02d}", "language": meta[c]["language"], "description": meta[c]["description"],
                     "more natural (A/B/same)": "", "fits the description better (A/B/same)": "",
                     "artefact heard? (A/B/none)": ""})
    if rows:
        with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "key.json").write_text(json.dumps(key, indent=1))
    return str(out)


def build(cfg: dict, base_dir, run_root, items: list[str]) -> str:
    from ft.compare import paired
    from scoring import report as ev_report
    itemset = set(items)
    base_res = base_dir / "results"
    base_m = subset_metrics(base_res, itemset)
    rows, res = [], {"items": len(items), "k": cfg["k"], "base": base_m, "variants": {}}
    for name in cfg["variants"]:
        vd = run_root / name
        if not (vd / "results" / "run_report.json").exists():
            continue
        v = {"overall": paired(base_res, vd / "results"), "hindi": paired(base_res, vd / "results", "hindi"),
             "tamil": paired(base_res, vd / "results", "tamil"), "metrics": subset_metrics(vd / "results", itemset),
             "proxy": (ev_report.compare(base_dir, vd).get("round_vs_round") or {})}
        if (vd / "render_log.jsonl").exists():
            v["render"] = render_stats(vd / "render_log.jsonl")
        res["variants"][name] = v
    name = cfg["run"]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    d = lambda v, m: (f"{v[m]['delta']:+.3f} [{v[m]['lo']:+.3f}, {v[m]['hi']:+.3f}]" if m in v else "-")
    L = [f"# Stage A: DSP rendering on the raw base_v2 samples ({name})\n",
         f"{len(items)} eval_500 items x K={cfg['k']}, profile `{cfg['profile']}`. Every variant is the SAME Parler samples "
         "as base_v2, rendered; difference = rendered - raw, 95% paired bootstrap over items.\n",
         "| variant | total | relevance | intelligibility | diversity | proxy p(rendered beats raw) |", "|---|---|---|---|---|---|"]
    for n_, v in res["variants"].items():
        o = v["overall"]
        L.append(f"| {n_} | {d(o, 'total')} | {d(o, 'relevance')} | {d(o, 'intelligibility')} | {d(o, 'diversity')} | "
                 f"{f3(v['proxy'].get('p_b_beats_a'))} |")
    groups = sorted({g for v in res["variants"].values() for g in v["metrics"]["dsp_met"]} | set(base_m["dsp_met"]))
    L += ["", "DSP-checked claims met (share of decided checks), and the natural-speech checks:", "",
          "| variant | " + " | ".join(groups) + " | CER | broken | no artefacts | natural timing | one voice |",
          "|---|" + "---|" * (len(groups) + 5)]
    for n_, m in [("raw", base_m)] + [(k, v["metrics"]) for k, v in res["variants"].items()]:
        L.append(f"| {n_} | " + " | ".join(f3(m["dsp_met"].get(g)) for g in groups) +
                 f" | {f3(m['cer'])} | {f3(m['broken'])} | {f3(m['fixed_no_artefacts'])} | {f3(m['fixed_natural_timing'])} | "
                 f"{f3(m['fixed_one_voice'])} |")
    L += ["", "What the renderer did (samples with failing claims in the group; an edit is kept only if the sample then "
              "meets more DSP claims in total):", "",
          "| variant | group | samples with failing claims | edits kept | reverted (no net gain) | no edit possible | capped | errors |",
          "|---|---|---|---|---|---|---|---|"]
    for n_, v in res["variants"].items():
        for g, c in (v.get("render") or {}).get("actions", {}).items():
            if c.get("with_failing"):
                L.append(f"| {n_} | {g} | {c.get('with_failing', 0)} | {c.get('kept', 0)} | {c.get('reverted', 0)} | "
                         f"{c.get('no_edit', 0)} | {c.get('capped', 0)} | {c.get('errors', 0)} |")
    if cfg.get("listen_variant") in res["variants"]:
        lst = listening(base_dir, run_root / cfg["listen_variant"], items, name)
        L += ["", f"Blind listening sheet (raw vs `{cfg['listen_variant']}`, sample 0): `{lst}`. Fill sheet.csv before "
                  "opening key.json: our relevance checks use the same DSP as the renderer, so only listeners can say "
                  "whether it sounds natural and really matches the description."]
    (REPORTS / f"{name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return "\n".join(L)
