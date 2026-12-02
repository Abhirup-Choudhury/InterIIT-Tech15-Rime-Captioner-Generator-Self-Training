"""reports/<name>.md / .json of the rule parser v3: development set (train_25k), held-out wordings (eval_500 rewrites),
the test-set yield, and the end-to-end points (DSP render with each converter's claims, scored vs the original)."""
import json
from pathlib import Path

from methods.common import load_json, save_json


def _r(x):
    return "-" if x is None else f"{x:.3f}"


def build(cfg: dict, run: Path, reports: Path, styles: list[str]) -> str:
    out = {}
    L = [f"# Rule parser v3 ({cfg['name']}): cp3 vs v2 (cp)", ""]
    dev = load_json(run / "dev.json") if (run / "dev.json").exists() else None
    if dev:
        out["dev"] = dev
        L += [f"## Development set: {dev['descriptions']} train_25k descriptions (v3 was written on these)", "",
              "| converter | wording | recall | precision | channel | loudness | noise | onset | pitch | room | timeline |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in dev["results"].items():
            c, w = k.split("|")
            s, g = v["summary"]["overall"], v["summary"]["by_group"]
            L.append(f"| {c} | {w} | {s['recall']} | {s['precision']} | " +
                     " | ".join(str(g.get(x, {}).get("recall", "-")) for x in ("channel", "loudness", "noise", "onset", "pitch", "room", "timeline")) + " |")
        L.append("")
    if (run / "compare.json").exists():
        cmp_ = load_json(run / "compare.json")
        out["heldout"] = cmp_
        L += ["## Held-out wordings: eval_500 descriptions and their LLM rewrites (never used to write v3)", "",
              "Gold = the scorer's claims of the ORIGINAL description. 'testlike' = rewritten in the style of the "
              "test-set descriptions our team wrote.", "",
              "| wording | descriptions | v2 recall | v3 recall | v2 precision | v3 precision |", "|---|---|---|---|---|---|"]
        a, b = cmp_["converters"].get("cp", {}), cmp_["converters"].get("cp3", {})
        for st in styles:
            if st in a or st in b:
                L.append(f"| {st} | {(b.get(st) or a.get(st))['descriptions']} | {a.get(st, {}).get('overall', {}).get('recall', '-')} | "
                         f"{b.get(st, {}).get('overall', {}).get('recall', '-')} | {a.get(st, {}).get('overall', {}).get('precision', '-')} | "
                         f"{b.get(st, {}).get('overall', {}).get('precision', '-')} |")
        L += ["", "DSP claims per description (no gold exists for the test-set descriptions; more is not always better):", "",
              "| converter | our eval descriptions | test-set descriptions | test-set per group |", "|---|---|---|---|"]
        for c in cmp_["test_set_yield"]:
            L.append(f"| {c} | {cmp_['eval_yield'][c]['dsp_claims_per_description']} | "
                     f"{cmp_['test_set_yield'][c]['dsp_claims_per_description']} | {cmp_['test_set_yield'][c]['per_group']} |")
        L.append("")
    e2e = run / "e2e"
    if (e2e / "cp" / "original" / "results" / "run_report.json").exists():
        from ft.compare import paired
        E = cfg["endtoend"]
        L += ["## End to end: points with each converter's claims", "",
              f"The base model's stored samples ({E['n']} items x {E['k']}) through the DSP stage, scored against the "
              "ORIGINAL description. 'v3 - v2' = paired difference on the same wording (95% bootstrap); 'vs original' = "
              "the points the wording costs that converter.", "",
              "| wording | v2 total | v3 total | v3 - v2 | v2 vs original | v3 vs original |", "|---|---|---|---|---|---|"]
        rows = {}
        for st in styles:
            r2, r3 = e2e / "cp" / st / "results", e2e / "cp3" / st / "results"
            if not ((r2 / "run_report.json").exists() and (r3 / "run_report.json").exists()):
                continue
            tot = {}
            for c, r in (("cp", r2), ("cp3", r3)):
                p = json.loads((r / "run_report.json").read_text())["points"]
                tot[c] = sum(v for v in p.values() if v is not None)
            d = paired(r2, r3).get("total")
            v2o = paired(e2e / "cp" / "original" / "results", r2).get("total") if st != "original" else None
            v3o = paired(e2e / "cp3" / "original" / "results", r3).get("total") if st != "original" else None
            f = lambda x: "-" if not x else f"{x['delta']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
            rows[st] = {"cp": tot["cp"], "cp3": tot["cp3"], "v3_minus_v2": d, "cp_vs_original": v2o, "cp3_vs_original": v3o}
            L.append(f"| {st} | {tot['cp']:.3f} | {tot['cp3']:.3f} | {f(d)} | {f(v2o)} | {f(v3o)} |")
        out["e2e"] = rows
        L.append("")
    md = "\n".join(L) + "\n"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"{cfg['name']}.md").write_text(md, encoding="utf-8")
    save_json(reports / f"{cfg['name']}.json", out)
    return md
