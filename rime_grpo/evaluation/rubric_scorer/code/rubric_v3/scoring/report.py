"""Markdown report (prompt section 10) from a results dict."""
from configs import rubric_config as RC

OPEN_ITEMS = [
    "1. `purpose` value list is provisional; mismatch scores 0 and no near pairs (NEAR_PAIRS['purpose'] = []).",
    "2. RESOLVED from the real schema 3.2 registry: `emphasis` = B_voice atom without values (axis morphology) -> morphology; `relaxed` = voice_quality value (source).",
    "3. Age range straddling two buckets -> bucket with the larger share, ties take the lower (AGE_STRADDLE_RULE).",
    "4. Teacher consistency / second audio model: single run -> c = 1 and marked unverified.",
    "5. `event_tag` verifier: no offline backend configured -> inconclusive (no penalty), logged.",
    "6. Converter prompt version read from CONVERTER['prompt_version'] (currently %s)." % RC.CONVERTER["prompt_version"],
]


def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def render(results):
    s = results["stamps"]
    L = ["# Captioner benchmark report - rubric v%s" % s["rubric_version"], "",
         "| stamp | value |", "|---|---|"]
    for k, v in s.items():
        L.append(f"| {k} | `{v}` |")
    pol = RC.TRUTH["default_policy"]
    L += ["", "## Scores (out of 10, 95% bootstrap CI over clips)", "",
          "| model | score | CI | strict variant | truth: strict | truth: lenient | clips |",
          "|---|---|---|---|---|---|---|"]
    for m, r in results["models"].items():
        if r.get("status") != "ok":
            L.append(f"| {m} | not run | {r['status']} | | | | |")
            continue
        p = r["policies"]
        d = p[pol]
        L.append(f"| {m} | {_f(d['score'])} | [{_f(d['ci'][0])}, {_f(d['ci'][1])}] | "
                 f"{_f(p.get(pol + '_strict', {}).get('score'))} | {_f(p.get('strict', {}).get('score'))} | "
                 f"{_f(p.get('lenient', {}).get('score'))} | {d['n_clips']} |")
    L += ["", "## Controls", ""]
    m = results["models"]

    def sc(n):
        r = m.get(n, {})
        return r["policies"][pol]["score"] if r.get("status") == "ok" else None
    checks = [
        ("control:empty == 0.00", sc("control:empty") is not None and round(sc("control:empty"), 2) == 0.0),
        ("control:generic == 0.00", sc("control:generic") is not None and round(sc("control:generic"), 2) == 0.0),
        ("control:golden >= %.1f" % RC.CONTROLS["golden"]["min_ok"],
         sc("control:golden") is not None and sc("control:golden") >= RC.CONTROLS["golden"]["min_ok"]),
    ]
    if sc("control:golden_converted") is not None and sc("control:golden") is not None:
        checks.append(("|golden_converted - golden| <= %.1f" % RC.CONTROLS["golden_converted_max_gap"],
                       abs(sc("control:golden_converted") - sc("control:golden")) <= RC.CONTROLS["golden_converted_max_gap"]))
    else:
        checks.append(("golden_converted within 0.5 of golden", None))
    for name, ok in checks:
        L.append(f"- {'PASS' if ok else ('NOT RUN' if ok is None else 'FAIL')}: {name}")
    if sc("control:golden") is not None and sc("control:golden") < RC.CONTROLS["golden"]["min_ok"]:
        L.append("- **RUN INVALID: golden below %.1f**" % RC.CONTROLS["golden"]["min_ok"])

    L += ["", "## Per-type scores (default truth policy; 'not exercised' = fewer than %d clips)" % RC.MIN_CLIPS_PER_TYPE, ""]
    types = list(RC.TYPE_WEIGHTS)
    L.append("| model | " + " | ".join(f"{t} ({RC.TYPE_WEIGHTS[t]})" for t in types) + " |")
    L.append("|---" * (len(types) + 1) + "|")
    for name, r in m.items():
        if r.get("status") != "ok":
            continue
        pt = r["policies"][pol]["per_type"]
        L.append(f"| {name} | " + " | ".join(_f(pt[t]["score"]) if pt[t]["score"] is not None else "n/e"
                                            for t in types) + " |")

    L += ["", "## Diagnostics per captioner (default policy)", "",
          "| model | invalid-claim rate | other rate | confirmed-false other | unverified rate | unplaced rate | hedged rate | penalties |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in m.items():
        if r.get("status") != "ok":
            continue
        d = r["policies"][pol]["diag"]
        L.append(f"| {name} | {_f(d['invalid_claim_rate'], 3)} | {_f(d['other_rate'], 3)} | {d['confirmed_false_other']} | "
                 f"{_f(d['unverified_rate'], 3)} | {_f(d['unplaced_rate'], 3)} | {_f(d['hedged_rate'], 3)} | {d['penalties']} |")

    c = results["comparisons"]
    L += ["", "## Ranking stability across truth-resolution policies", ""]
    for p_, order in c["rankings"].items():
        L.append(f"- {p_}: {' > '.join(order) if order else '(no captioners)'}")
    if c["rank_changes"]:
        L.append("- **Ranking changes:** " + "; ".join(f"{x['policy']} (tau={x['kendall_tau']:.2f})" for x in c["rank_changes"]))
    else:
        L.append("- No ranking change across policies.")
    if c["wilcoxon_holm"]:
        L += ["", "### Paired Wilcoxon + Holm (default policy)", "", "| pair | p | p (Holm) | significant |", "|---|---|---|---|"]
        for k, v in c["wilcoxon_holm"].items():
            L.append(f"| {k} | {v['p']:.4f} | {v['p_holm']:.4f} | {v['significant']} |")

    t = results.get("truth", {})
    L += ["", "## Truth diagnostics", "",
          f"- overrides by rule id: {t.get('rules', {})}",
          f"- items dropped (c = 0) by policy: {t.get('dropped', {})}",
          f"- items halved (c = 0.5) by policy: {t.get('halved', {})}",
          f"- truth `other` rate: {_f(t.get('other_rate'), 3)} (target <= {RC.OTHER['rate_target']})",
          f"- `other` facts dropped by the quality gate: {t.get('other_dropped_gate', 0)}",
          f"- unmapped truth claims ignored (no type in note): {t.get('unmapped_ignored', 0)}",
          f"- hedged teacher facts skipped: {t.get('skipped_hedged', 0)}; unverified heard facts: {t.get('unverified', 0)}",
          f"- frequent `other` notes (promotion candidates): {t.get('top_notes', [])}",
          "", "## Notes", "",
          "- Weight shift: `phrase_ending` now scores under morphology (3) instead of pitch (2).",
          "- Judge backend `%s`; with `lexical` the `other` scores are a deterministic proxy, not the model judge (configs/judge_config.py)." % s["judge_backend"],
          f"- Prediction claims dropped as invalid or unknown: {results.get('dropped_claims', 0)} (see scripts.check_preds).",
          ]
    if results.get("converter_unavailable"):
        L.append(f"- Converter unavailable: {results['converter_unavailable']}")
    L += ["", "## Open items (defaults implemented behind flags)", ""] + [f"- {x}" for x in OPEN_ITEMS]
    return "\n".join(L) + "\n"
