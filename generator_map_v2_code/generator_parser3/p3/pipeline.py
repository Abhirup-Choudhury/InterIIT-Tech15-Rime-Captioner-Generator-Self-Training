"""The rule parser v3's stages (run by generator_methods/run.py as method "parser3", main venv).

  selftest   p3.selftest: one regression case per phrasing v2 missed (CPU, < 1 s); any failure stops the method
  dev        v2 (cp) and v3 (cp3) on train_25k descriptions with their gold claims: our own wording and the rule-made
             "units" rewrite (p3.variants). This is the set v3 was developed on (CPU, ~1 min)
  inputs     the held-out set: the stress test's eval_500 descriptions and their 4 LLM rewrites (attribute, narrative,
             units, qualitative), copied from generator_parser_stress/runs/<heldout.from>; v3 was never tuned on them
  testlike   one more held-out wording: the same descriptions rewritten by the local LLM in the style of the 60
             test-set descriptions our team wrote (free prose; two of them are the style examples). GPU, ~10 min
  convert    cp and cp3 claims of every version (originals, rewrites, the test-set descriptions) (CPU)
  compare    claim accuracy per converter and wording vs the gold claims of the original (pstress.analyse); DSP
             claims per description on the test-set descriptions (no gold exists for them)
  endtoend   the base model's stored samples (n items x k) through the DSP stage with each converter's claims of
             each version, scored by generator_eval against the ORIGINAL description. cp's renders of the 5 stress_v1
             versions are reused from that run (endtoend.reuse_cp_from; same items, samples and claims); every
             other (converter, version) pair is rendered here
  report     reports/<name>.md / .json"""
import json
import shutil

from methods.common import jsonl, load_json, log, save_json, write_jsonl


def stages(ctx):
    cfg, run = ctx.cfg, ctx.run_dir

    def _versions():
        inp = {r["id"]: r for r in jsonl(run / "inputs.jsonl")}
        out = [{"id": f"{r['id']}|original", "item": r["id"], "style": "original", "description": r["description"],
                "text": r["text"], "language": r["language"], "source": r["source"]} for r in inp.values()]
        for w in jsonl(run / "rewrites.jsonl"):
            if w["ok"] and w["id"] in inp:
                r = inp[w["id"]]
                out.append({"id": f"{w['id']}|{w['style']}", "item": w["id"], "style": w["style"],
                            "description": w["description"], "text": r["text"], "language": r["language"], "source": "eval"})
        return out

    def styles():
        return ["original"] + list(cfg["heldout"]["styles"]) + (["testlike"] if cfg.get("testlike") else [])

    def selftest():
        from p3.selftest import run as st
        fails = st()
        if fails:
            raise SystemExit("p3 selftest failed:\n" + "\n".join(fails))
        return {"failures": 0}

    def dev():
        from p3.dev import evaluate, gold_of, train_rows
        from p3.parser import parse as p3parse
        from conv.rules import parse as v2parse
        from p3.variants import VARIANTS
        D = cfg["dev"]
        rows = train_rows(D["n"])
        gold = gold_of([r["id"] for r in rows])
        out = {}
        for v in ["original"] + list(D["variants"]):
            rr = rows if v == "original" else [dict(r, description=VARIANTS[v](r["description"])) for r in rows]
            for name, fn in (("cp", v2parse), ("cp3", p3parse)):
                ev = evaluate(rr, fn, gold)
                out[f"{name}|{v}"] = {"summary": ev["summary"], "by_type": {k: {kk: vv for kk, vv in b.items() if kk != "examples"}
                                                                          for k, b in ev["by_type"].items()}}
                s = ev["summary"]["overall"]
                log(f"dev {name} {v}: recall {s['recall']} precision {s['precision']} ({len(rr)} descriptions)")
        save_json(run / "dev.json", {"descriptions": len(rows), "results": out})
        return {k: v["summary"]["overall"]["recall"] for k, v in out.items()}

    def inputs():
        H = cfg["heldout"]
        src = (ctx.dir / H["from"]).resolve()
        run.mkdir(parents=True, exist_ok=True)
        rows = jsonl(src / "inputs.jsonl")
        ev = [r for r in rows if r["source"] == "eval"][: H.get("n_items") or None]
        test = [r for r in rows if r["source"] == "test"][: H.get("n_test") or None]
        keep = {r["id"] for r in ev}
        write_jsonl(run / "inputs.jsonl", ev + test)
        rw = [w for w in jsonl(src / "rewrites.jsonl") if w["id"] in keep and w["style"] in H["styles"]]
        if not (run / "rewrites.jsonl").exists():
            write_jsonl(run / "rewrites.jsonl", rw)
        return {"eval": len(ev), "test": len(test), "rewrites_copied": len(rw), "from": str(src)}

    def testlike():
        T = cfg.get("testlike")
        if not T:
            return {"skipped": "no testlike block in the config"}
        import csv
        from methods import paths as MP
        ex = {}
        for f in sorted((MP.REPO / "test_set_data_csv").glob("*_descriptions.csv")):
            with open(f, encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    ex[r["description_id"]] = r["description"]
        style = T["instruction"] + "\n\nExamples of the style (other recordings; copy their manner, not their facts):\n" + \
            "\n\n".join(f"Example {i + 1}: {ex[k]}" for i, k in enumerate(T["examples"]))
        pcfg = {"name": str(run), "paraphrase": T["paraphrase"], "styles": {"testlike": style}}
        save_json(run / "testlike_config.json", pcfg)
        ctx.sh(["-m", "pstress.paraphrase", "--config", run / "testlike_config.json"], "testlike",
               cwd=MP.REPO / "generator_parser_stress")
        w = [r for r in jsonl(run / "rewrites.jsonl") if r["style"] == "testlike"]
        return {"rewrites": sum(r["ok"] for r in w), "failures": sum(not r["ok"] for r in w), "examples": T["examples"]}

    def convert():
        from methods import paths as MP
        vs = _versions()
        inp = run / "convert_input.jsonl"
        write_jsonl(inp, [{"id": v["id"], "language": v["language"], "description": v["description"], "text": v["text"]} for v in vs])
        for c in cfg["converters"]:
            ctx.sh(["-m", "conv.convert", "--config", (MP.REPO / cfg["claims_config"]).resolve(), "--converter", c,
                    "--input", inp, "--out", run / f"claims_{c}.jsonl"], "convert", cwd=MP.CLAIMS)
        return {c: len(jsonl(run / f"claims_{c}.jsonl")) for c in cfg["converters"]}

    def compare():
        from core import data
        from conv.schema import flatten
        from pstress.analyse import score_version, summarise, yield_counts
        vs = _versions()
        con = data.connect()
        items = sorted({v["item"] for v in vs if v["source"] == "eval"})
        gold = {i: flatten(data.load_item(con, i)["claims_json"]) for i in items}
        out = {"converters": {}, "test_set_yield": {}, "eval_yield": {}}
        for c in cfg["converters"]:
            cl = {r["id"]: r["claims_json"] for r in jsonl(run / f"claims_{c}.jsonl")}
            out["converters"][c] = {}
            for st in styles():
                res = [score_version(gold[v["item"]], flatten(cl[v["id"]]), v["description"])
                       for v in vs if v["style"] == st and v["source"] == "eval" and v["id"] in cl]
                if res:
                    out["converters"][c][st] = {**summarise(res), "descriptions": len(res)}
                    o = out["converters"][c][st]
                    log(f"compare {c} {st}: recall {o['overall']['recall']} precision {o['overall']['precision']} ({len(res)})")
            out["test_set_yield"][c] = yield_counts({v["id"]: cl[v["id"]] for v in vs if v["source"] == "test" and v["id"] in cl})
            out["eval_yield"][c] = yield_counts({v["id"]: cl[v["id"]] for v in vs if v["source"] == "eval"
                                                 and v["style"] == "original" and v["id"] in cl})
        save_json(run / "compare.json", out)
        return {c: {st: v["overall"]["recall"] for st, v in d.items()} for c, d in out["converters"].items()}

    def endtoend():
        from conv.dsp_io import VARIANTS, atomics_for_render, caps, evaluate_dir, render_dir
        from pstress import paths as PP
        E = cfg["endtoend"]
        vs = _versions()
        desc = {v["id"]: v["description"] for v in vs}
        items = [r["id"] for r in jsonl(run / "inputs.jsonl") if r["source"] == "eval"][: E["n"]]
        texts = {r["id"]: r["text"] for r in jsonl(run / "inputs.jsonl")}
        reuse = (ctx.dir / E["reuse_cp_from"]).resolve() if E.get("reuse_cp_from") else None
        done = {}
        for c in cfg["converters"]:
            cl = {r["id"]: r["claims_json"] for r in jsonl(run / f"claims_{c}.jsonl")}
            for st in styles():
                dst = run / "e2e" / c / st
                if c == "cp" and reuse and (reuse / st / "results" / "run_report.json").exists():
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.symlink_to(reuse / st, target_is_directory=True)
                    done[f"{c}|{st}"] = {"reused": str(reuse / st)}
                    continue
                have = [i for i in items if f"{i}|{st}" in cl]
                atoms, removed = {}, 0
                for i in have:
                    atoms[i], rm = atomics_for_render(cl[f"{i}|{st}"], desc[f"{i}|{st}"], True)
                    removed += rm
                render_dir(PP.BASE_V2, dst, [(i, k) for i in have for k in range(E["k"])], atoms, texts,
                           VARIANTS[E["dsp_groups"]], caps(E["caps"]), E["cpu_workers"], f"e2e_{c}_{st}")
                evaluate_dir(dst, have, E["profile"], f"p3:{cfg['name']}:{c}:{st}", ctx.logs / f"e2e_{ctx.name}.log")
                done[f"{c}|{st}"] = {"items": len(have), "removed_by_grounding": removed}
                log(f"endtoend {c} {st}: {len(have)} items rendered and scored")
        save_json(run / "e2e.json", done)
        return done

    def report():
        from p3.report import build
        md = build(cfg, run, ctx.dir / "reports", styles())
        print(md)

    return [("selftest", selftest), ("dev", dev), ("inputs", inputs), ("testlike", testlike), ("convert", convert),
            ("compare", compare), ("endtoend", endtoend), ("report", report)]
