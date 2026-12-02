"""reports/<name>.md + .json (main venv): every system on the same eval items, raw and through the DSP stage.

Rows: the unchanged model, RAFT-A, DPO-C (existing raw eval runs, and the same samples rendered = what DSP adds with no
new training), then the models trained for the system (RAFT / DPO on post-DSP rewards), raw and rendered.
Columns: paired difference vs the unchanged model's raw samples (base_v2) on the same items (95% bootstrap), the total
vs the unchanged model + DSP (does the training add anything on top of DSP alone?), the naturalness proxy p(system
beats the unchanged raw samples), CER, broken audio, distinct voices, and generator_raft's pre-registered verdict
(raft.report.verdict) against the unchanged raw model. Then the system probes, what selection kept, the converter's
grounding counts."""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from . import paths


def _proxy(args) -> dict:
    """Naturalness proxy round vs round (generator_eval): p(b beats a)."""
    from scoring import report as ev_report
    a, b = args
    return ev_report.compare(Path(a), Path(b)).get("round_vs_round") or {}


def build(p) -> str:
    from ft.compare import paired
    from raft.report import metrics, verdict
    from scoring import store
    base_raw = paths.BENCH / "runs" / "ft_eval500_base_v2" / "indic-parler-tts"
    rows = []
    for label, rel in p.cfg.get("baselines", {}).items():
        rows.append((f"{label} (raw)", paths.BENCH / "runs" / rel, "existing model"))
        rows.append((f"{label} + DSP", p.runs / f"baseline_{label}", "existing model"))
    trained = list(p.cfg["arms"]) + (["C"] if p.cfg.get("dpo") else [])
    for a in trained:
        model = "indic-parler-tts-ft"
        nm = "RAFT" if a != "C" else "DPO"
        rows.append((f"{nm}-{a} for the system (raw)", paths.BENCH / "runs" / f"{p.name}_eval_{a}" / model, "trained for DSP"))
        rows.append((f"{nm}-{a} for the system + DSP", p.runs / f"eval_{a}", "trained for DSP"))
    base_dsp = p.runs / "baseline_base" / "results"
    out = {"systems": {}}
    todo = [(label, folder, kind) for label, folder, kind in rows
            if (folder / "results" / "run_report.json").exists() and folder != base_raw]   # base_raw is the reference
    # the paired bootstraps are separate processes (scoring.bootstrap) and the proxy comparisons are independent:
    # all of them run in parallel (one GPU-free bootstrap per thread, proxies in worker processes)
    jobs = {}
    for label, folder, _ in todo:
        res = folder / "results"
        for lang in (None, "hindi", "tamil"):
            jobs[(label, lang or "overall")] = (base_raw / "results", res, lang)
        if (base_dsp / "run_report.json").exists() and folder != base_dsp.parent:
            jobs[(label, "vs_base_dsp")] = (base_dsp, res, None)
    with ThreadPoolExecutor(max(1, min(48, len(jobs)))) as ex:
        fut = {k: ex.submit(paired, *a) for k, a in jobs.items()}
        P = {k: f.result() for k, f in fut.items()}
    with ProcessPoolExecutor(max(1, min(8, len(todo)))) as ex:
        prox = dict(zip([t[0] for t in todo], ex.map(_proxy, [(str(base_raw), str(t[1])) for t in todo])))
    for label, folder, kind in todo:
        res = folder / "results"
        ids = {i["clip_id"] for i in store.read_table(res, "items") if i.get("n_samples")}
        v = {"overall": P[(label, "overall")], "hindi": P[(label, "hindi")], "tamil": P[(label, "tamil")],
             "metrics": metrics(res, ids), "base_metrics": metrics(base_raw / "results", ids), "kind": kind,
             "vs_base_dsp": P.get((label, "vs_base_dsp"), {}), "proxy": prox[label]}
        v["verdict"], v["flags"] = verdict(v) if v["overall"] else ("-", [])
        out["systems"][label] = v
    out["probes"] = [json.loads(l) for l in open(p.runs / "probes.jsonl")] if (p.runs / "probes.jsonl").exists() else []
    sel = p.data / "select_stats.json"
    out["select"] = json.loads(sel.read_text()) if sel.exists() else None
    for f in ("claims_grounding.json", "render_train.json"):
        out[f[:-5]] = json.loads((p.runs / f).read_text()) if (p.runs / f).exists() else None
    out["state"] = p.state
    paths.REPORTS.mkdir(exist_ok=True)
    (paths.REPORTS / f"{p.name}.json").write_text(json.dumps(out, indent=1, default=str))

    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    ci = lambda v: f"{v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" if v else "-"
    e = p.cfg["eval"]
    L = [f"# RAFT / DPO for the system (Parler -> DSP) ({p.name})\n",
         f"Converter **{p.cfg['converter']}**, DSP groups **{p.cfg['dsp_groups']}**. Final eval: {e['set']} ({e['n']} items), "
         f"K={e['k']}, profile {e['profile']}. Differences vs the unchanged model's raw samples (base_v2) on the same items, "
         "95% paired bootstrap; 'vs unchanged + DSP' = the same against the unchanged model's samples rendered.\n",
         "| system | items | total | relevance | intelligibility | diversity | total vs unchanged + DSP | proxy p | CER hi / ta | broken | voices | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    first = next(iter(out["systems"].values()), None)
    if first:
        o, bm = first["overall"], first["base_metrics"]
        L.append(f"| unchanged raw (base_v2) | {o['total']['n_items']} | {o['total']['a']:.3f} | {o['relevance']['a']:.3f} | "
                 f"{o['intelligibility']['a']:.3f} | {o['diversity']['a']:.3f} | - | - | {f3(bm.get('cer_hindi'))} / "
                 f"{f3(bm.get('cer_tamil'))} | {f3(bm.get('broken'))} | {f3(bm.get('voices_single'))} | - |")
    for label, v in out["systems"].items():
        o, m = v["overall"], v["metrics"]
        L.append(f"| {label} | {o['total']['n_items']} | {ci(o['total'])} | {ci(o['relevance'])} | {ci(o['intelligibility'])} | "
                 f"{ci(o['diversity'])} | {ci(v['vs_base_dsp'].get('total'))} | {f3(v['proxy'].get('p_b_beats_a'))} | "
                 f"{f3(m.get('cer_hindi'))} / {f3(m.get('cer_tamil'))} | {f3(m.get('broken'))} | {f3(m.get('voices_single'))} | "
                 f"{v['verdict']} |")
    L += ["", "Verdict = generator_raft's rule fixed before the verdict run, against the unchanged raw model. The proxy is "
              "below 0.5 when the system sounds less natural than the raw samples: read it with the listening sheets, "
              "the DSP-checked relevance is measured by the code the renderer uses.",
          "", "## System probes (val_400; points = relevance + intelligibility, after the DSP stage)", "",
          "| tag | arm | step | strength | points | relevance | intel | CER | broken | voices | proxy p |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["probes"]:
        L.append(f"| {r['tag']} | {r['arm']} | {r['step']} | {r['scale']} | {r['points']:.3f} | {r['relevance']:.3f} | "
                 f"{r['intelligibility']:.3f} | {f3(r.get('cer'))} | {f3(r.get('broken'))} | {f3(r.get('voices_single'))} | "
                 f"{f3(r.get('proxy_p_beats_base'))} |")
    for a, st in p.state.get("arms", {}).items():
        if st.get("chosen"):
            L.append(f"\nPick {a}: {st['chosen'].get('tag')} ({st['chosen'].get('why', '')})")
    if out["select"]:
        L += ["", "## Selection on the post-DSP rewards", "", "```", json.dumps(out["select"], indent=1), "```"]
    L += ["", f"Claims: {out.get('claims_grounding')}; training renders: {out.get('render_train')}"]
    md = "\n".join(L) + "\n"
    (paths.REPORTS / f"{p.name}.md").write_text(md, encoding="utf-8")
    return md
