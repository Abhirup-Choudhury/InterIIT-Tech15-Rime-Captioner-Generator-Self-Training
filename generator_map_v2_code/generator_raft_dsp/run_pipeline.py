"""RAFT + DSP and DPO + DSP: fine-tune Parler for the SYSTEM it runs in (Parler -> DSP render driven by the chosen
converter's claims). Resumable: run the same command again and finished steps are skipped.

    venv/bin/python generator_raft_dsp/run_pipeline.py --smoke            # every stage on tiny data
    venv/bin/python generator_raft_dsp/run_pipeline.py                    # configs/raft_dsp.json
    venv/bin/python generator_raft_dsp/run_pipeline.py --stages report --force report

The two lines to set after the converter evaluation (configs/raft_dsp.json): "converter" (cp / c3 / c7) and
"dsp_groups" (all / safe).

The samples are the verdict run's own (generator_raft/data/<source_data>: 8 per prompt from the unchanged model, exact
token grids kept); nothing is sampled again. What changes is WHAT IS SCORED: every sample is first rendered by the DSP
stage with its description's converted claims, and the reward, the selection, the DPO pairs, the probes and the final
eval all see the rendered audio, the way the system's output will be judged. The training targets stay Parler's own
tokens (on-policy), so the model learns to produce the samples that come out best AFTER the DSP stage.

Stages (logs in generator_raft_dsp/logs/):
  prepare       generator_raft/data/<name>: the source run's prompts / samples rows / speakers, its code grids hard-linked
  claims        the converter on every description needed (training prompts, probe items, eval items), cached
  render_train  every training sample rendered -> generator_raft/data/<name>/samples/<pid>/<k>.wav       (CPU processes)
  score         raft.score on the rendered samples (judge off)                                          (GPU)
  select        raft.select: RAFT arms + the DPO pairs, on the post-DSP rewards
  probe_base    the unchanged model's probe samples (reused when they exist), rendered and scored
  baselines     existing raw eval runs (unchanged model, RAFT-A, DPO-C) rendered and scored on the eval items:
                what the DSP stage adds without any new training
  arms          RAFT arms: train in segments, probe the SYSTEM after each (stop rule on broken audio), strength
                probes, pick, merge, final eval (raw and through the DSP stage)
  dpo_arm       DPO on the post-DSP pairs, same probe / pick / eval through the DSP stage
  report        reports/<name>.md: every system on the same eval items, raw and with DSP"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rdsp import paths                                                       # noqa: E402
from rdsp import system as S                                                 # noqa: E402
from conv.common import jsonl, load_cfg, log, write_jsonl                    # noqa: E402

ORDER = ["prepare", "claims", "render_train", "score", "select", "probe_base", "baselines", "arms", "dpo_arm", "report"]


def run(cmd, logfile: Path, env=None, cwd=None) -> int:
    logfile.parent.mkdir(exist_ok=True)
    cmd = [str(c) for c in cmd]
    with open(logfile, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=str(cwd or HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        try:
            for line in p.stdout:
                fh.write(line)
                fh.flush()
                if line.startswith("[") or "ERROR" in line or "Traceback" in line:
                    sys.stdout.write("    " + line)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            p.terminate()
            raise
    return p.wait()


class Pipeline:
    def __init__(self, cfg_path: Path):
        self.cfg_path, self.cfg = cfg_path, load_cfg(cfg_path)
        c = self.cfg
        self.name = c["name"]
        self.state_f = HERE / f"state_{self.name}.json"
        self.state = json.loads(self.state_f.read_text()) if self.state_f.exists() else {"stages": {}, "arms": {}}
        self.claims_cfg = (HERE / c["claims_config"]).resolve()
        from conv.dsp_io import VARIANTS, caps
        self.groups = VARIANTS[c["dsp_groups"]]
        self.cap = caps(c.get("caps", "default"))
        self.runs = paths.RUNS / self.name
        self.data = paths.RAFT_DATA / self.name
        self.src = paths.RAFT_DATA / c["source_data"]
        self.raft_cfg = HERE / "configs" / f"generated_raft_{self.name}.json"
        self.dpo_cfg = HERE / "configs" / f"generated_dpo_{self.name}.json"
        self.write_generated_configs()

    # ---------------------------------------------------------------- helpers
    def save(self):
        self.state_f.write_text(json.dumps(self.state, indent=1))

    def sh(self, stage, cmd, env=None, cwd=None):
        lf = paths.LOGS / f"{stage}_{self.name}.log"
        if run(cmd, lf, env, cwd) != 0:
            raise SystemExit(f"stage {stage} failed; see {lf}. Re-run the same command to resume.")

    def write_generated_configs(self):
        """The configs the reused modules read: generator_raft's (select / train settings from base_raft_config, this
        run's name and arms, its DPO pairs) and generator_dpo's (DPO training settings)."""
        c = self.cfg
        base = load_cfg((HERE / c["base_raft_config"]).resolve())
        rc = {k: base[k] for k in ("prompts", "sampling", "select", "train")}
        rc["name"] = self.name
        rc["select"] = {**rc["select"], **c.get("select_overrides", {})}
        rc["train"] = {**rc["train"], **c.get("train_overrides", {})}
        rc["arms"] = {a: base["arms"][a] for a in c["arms"]}
        dtrain = {**base["dpo_arm"]["train"], **c.get("dpo_train_overrides", {})}
        if c.get("dpo"):
            rc["dpo_arm"] = {"name": f"{self.name}_dpo", "data_name": f"{self.name}_pairs",
                             "eval_run_name": f"{self.name}_eval_C", "train": dtrain}
        p, e = c["probe"], c["eval"]
        rc["probe"] = {**{k: p[k] for k in ("set", "n", "k", "profile", "every_steps", "strengths", "stop_broken_factor",
                                            "stop_broken_abs")}, "run_prefix": f"{self.name}_probe"}
        rc["eval"] = {**{k: e[k] for k in ("set", "n", "k", "profile")}, "run_prefix": f"{self.name}_eval", "arms": c["arms"]}
        (HERE / "configs").mkdir(exist_ok=True)
        self.raft_cfg.write_text(json.dumps(rc, indent=1))
        dc = {"name": f"{self.name}_dpo", "data": {"name": f"{self.name}_pairs"}, "codec_batch_seconds": 240,
              "train": dtrain, "probe": rc["probe"], "eval": {**rc["eval"], "base_run_name": "ft_eval500_base_v2",
                                                             "ft_run_name": f"{self.name}_eval_C"}}
        self.dpo_cfg.write_text(json.dumps(dc, indent=1))

    def eval_env(self):
        from bench.evaluate import eval_env
        return eval_env()

    def prompts(self) -> list[dict]:
        return jsonl(self.data / "prompts.jsonl")

    def bench(self, which: str) -> list[dict]:
        b = self.cfg[which]
        return S.bench_rows(b["set"], b["n"])

    def claims(self, rows: list[dict]) -> dict:
        cl = S.claims_for(rows, self.cfg["converter"], self.claims_cfg, f"claims_{self.name}.log")
        at, _ = S.atomics(rows, cl, self.cfg.get("ground_numbers", True))
        return at

    def probes(self) -> dict:
        return {r["tag"]: r for r in jsonl(self.runs / "probes.jsonl")}

    def broken_rule(self, row) -> str | None:
        p, base = self.cfg["probe"], self.probes()["base"]
        limit = max(p["stop_broken_factor"] * base["broken"], base["broken"] + p["stop_broken_abs"])
        return f"broken {100 * row['broken']:.1f}% > limit {100 * limit:.1f}%" if row["broken"] > limit else None

    def system_probe(self, tag: str, model_dir: Path | None, raw_run: str, arm: str, step: int, scale: float) -> dict:
        """Probe of the SYSTEM: Parler samples (generated, not raw-scored) -> DSP render -> scored."""
        if tag in self.probes():
            return self.probes()[tag]
        p = self.cfg["probe"]
        raw = S.generate(raw_run, p["set"], p["n"], p["k"], p["profile"], model_dir, "generate", f"probe_{self.name}.log")
        rows = self.bench("probe")
        items = S.run_items(raw)
        at = self.claims(rows)
        texts = {r["id"]: r["text"] for r in rows}
        dst = S.render_eval(raw, self.runs / "probes" / tag, items, p["k"], at, texts, self.groups, self.cap,
                            self.cfg["cpu_workers"], p["profile"], f"probe_eval_{self.name}.log")
        base = None if tag == "base" else self.runs / "probes" / "base" / "results"
        row = {"tag": tag, "arm": arm, "step": step, "scale": scale, "raw_run": raw_run,
               **S.summary(dst / "results", base)}
        f = self.runs / "probes.jsonl"
        write_jsonl(f, [r for r in jsonl(f) if r["tag"] != tag] + [row])
        log(f"probe {tag} (system): points {row['points']:.3f} (rel {row['relevance']:.3f} + intel {row['intelligibility']:.3f}), "
            f"CER {row['cer']:.3f}, broken {100 * row['broken']:.1f}%, voices {row.get('voices_single')}"
            + (f", proxy p {row['proxy_p_beats_base']:.3f}" if row.get("proxy_p_beats_base") is not None else ""))
        return row

    def final_eval(self, label: str, model_dir: Path):
        """Final eval of a picked model: raw samples scored (training effect without DSP) + the system's score."""
        e = self.cfg["eval"]
        raw = S.generate(f"{self.name}_eval_{label}", e["set"], e["n"], e["k"], e["profile"], model_dir, "both",
                         f"eval_{label}_{self.name}.log")
        rows = self.bench("eval")
        at, texts = self.claims(rows), {r["id"]: r["text"] for r in rows}
        S.render_eval(raw, self.runs / f"eval_{label}", S.run_items(raw), e["k"], at, texts, self.groups, self.cap,
                      self.cfg["cpu_workers"], e["profile"], f"eval_{label}_{self.name}.log")

    def pick(self, arm: str, merge_probe) -> dict:
        """Strength probes around the best full-strength checkpoint, then the most probe points among probes that
        pass the broken-audio rule."""
        P = self.probes()
        full = [r for r in P.values() if r["arm"] == arm and r["scale"] == 1.0]
        ok = [r for r in full if not self.broken_rule(r)]
        best = max(ok or full, key=lambda r: r["points"])
        for s in self.cfg["probe"]["strengths"]:
            merge_probe(best["step"], s)
        cands = [r for r in self.probes().values() if r["arm"] == arm and not self.broken_rule(r)]
        c = max(cands or [best], key=lambda r: r["points"])
        return {"tag": c["tag"], "step": c["step"], "scale": c["scale"], "points": c["points"],
                "base_points": self.probes()["base"]["points"],
                "why": f"most system-probe points among {len(cands)} probes passing the broken-audio rule"}

    # ---------------------------------------------------------------- stages
    def prepare(self):
        """The source run's prompts, sample rows and speakers; code grids hard-linked (same files, no copy)."""
        src_prompts = jsonl(self.src / "prompts.jsonl")
        n = self.cfg.get("n_prompts")
        if n:                                                  # smoke: a few prompts, both splits, both languages
            val = [p for p in src_prompts if p["split"] == "val"][: max(1, n // 3)]
            tr = [p for p in src_prompts if p["split"] == "train"]
            tr = [p for p in tr if p["lang"] == "hindi"][: (n - len(val)) // 2] + \
                 [p for p in tr if p["lang"] == "tamil"][: n - len(val) - (n - len(val)) // 2]
            src_prompts = tr + val
        pids = {p["pid"] for p in src_prompts}
        samples = [r for r in jsonl(self.src / "samples.jsonl") if r["pid"] in pids]
        K = sum(c["n"] for c in load_cfg(self.raft_cfg)["sampling"]["conditions"])
        per = {}
        for r in samples:
            per.setdefault(r["pid"], set()).add(r["k"])
        incomplete = [p for p in pids if len(per.get(p, ())) != K]
        if incomplete:
            raise SystemExit(f"{len(incomplete)} prompts of {self.src.name} do not have all {K} samples")
        (self.data / "codes").mkdir(parents=True, exist_ok=True)
        write_jsonl(self.data / "prompts.jsonl", src_prompts)
        write_jsonl(self.data / "samples.jsonl", samples)
        shutil.copy(self.src / "speakers.json", self.data / "speakers.json")
        linked = 0
        for r in samples:
            a, b = self.src / "codes" / f"{r['sample_id']}.npy", self.data / "codes" / f"{r['sample_id']}.npy"
            if not b.exists():
                try:
                    os.link(a, b)
                except OSError:
                    shutil.copy2(a, b)
                linked += 1
        log(f"prepare: {len(src_prompts)} prompts, {len(samples)} samples of {self.src.name}; {linked} code grids linked")

    def claims_stage(self):
        from conv.inputs import from_prompts
        all_rows = from_prompts(self.prompts()) + self.bench("probe") + self.bench("eval")
        cl = S.claims_for(all_rows, self.cfg["converter"], self.claims_cfg, f"claims_{self.name}.log")
        _, gr = S.atomics(all_rows, cl, self.cfg.get("ground_numbers", True))
        S.save_json(self.runs / "claims_grounding.json", {"converter": self.cfg["converter"], **gr})
        log(f"claims: {len(all_rows)} descriptions with {self.cfg['converter']}; grounding removed "
            f"{gr['removed_by_grounding']} DSP claims")

    def render_train(self):
        from conv.dsp_io import render_dir
        from conv.inputs import from_prompts
        rows = from_prompts(self.prompts())
        at = self.claims(rows)
        texts = {r["id"]: r["text"] for r in rows}
        jobs = [(r["pid"], r["k"]) for r in jsonl(self.data / "samples.jsonl")]
        st = render_dir(self.src / "samples", self.data / "samples", jobs, at, texts, self.groups, self.cap,
                        self.cfg["cpu_workers"], "train samples")
        S.save_json(self.runs / "render_train.json", st)
        if st.get("missing_source"):
            raise SystemExit(f"{st['missing_source']} training samples are missing in {self.src / 'samples'}")

    def score(self):
        self.sh("score", [paths.MAIN_PY, "-m", "raft.score", "--config", self.raft_cfg], env=self.eval_env(), cwd=paths.RAFT)

    def select(self):
        self.sh("select", [paths.MAIN_PY, "-m", "raft.select", "--config", self.raft_cfg], cwd=paths.RAFT)

    def probe_base(self):
        self.system_probe("base", None, self.cfg["probe"].get("base_raw_run") or f"{self.name}_probe_base", "base", 0, 0.0)

    def baselines(self):
        e = self.cfg["eval"]
        rows = self.bench("eval")
        ids = [r["id"] for r in rows]
        at, texts = self.claims(rows), {r["id"]: r["text"] for r in rows}
        for label, rel in self.cfg.get("baselines", {}).items():
            raw = paths.BENCH / "runs" / rel
            if not (raw / "results" / "run_report.json").exists():
                log(f"baseline {label}: {raw} has no finished raw eval, skipped (re-run this stage when it exists)")
                continue
            have = set(S.run_items(raw))
            items = [i for i in ids if i in have]
            if len(items) < len(ids):
                log(f"baseline {label}: {len(ids) - len(items)} of the {len(ids)} eval items are not in {raw.parent.name}")
            S.render_eval(raw, self.runs / f"baseline_{label}", items, e["k"], at, texts, self.groups, self.cap,
                          self.cfg["cpu_workers"], e["profile"], f"baselines_{self.name}.log")

    def arm(self, arm: str):
        st = self.state["arms"].setdefault(arm, {})
        out = paths.RAFT_CKPT / self.name / arm
        voices = bool(load_cfg(self.raft_cfg)["arms"][arm].get("train", {}).get("voice_tokens"))

        def merge_probe(step, scale):
            tag = f"{arm}_s{step}_x{scale}"
            if tag in self.probes():
                return self.probes()[tag]
            tmp = out / "probe_merged"
            self.sh(f"train_{arm}", [paths.PY, "-m", "raft.merge", "--adapter", out / f"step_{step:06d}", "--scale", scale,
                                     "--out", tmp], cwd=paths.RAFT)
            return self.system_probe(tag, tmp, f"{self.name}_probe_{tag}", arm, step, scale)
        if not st.get("trained"):
            self.sh(f"train_{arm}", [paths.PY, "-m", "raft.train", "--config", self.raft_cfg, "--arm", arm, "--plan"], cwd=paths.RAFT)
            total = json.loads((out / "plan.json").read_text())["total_steps"]
            every = self.cfg["probe"]["every_steps"]
            for step in sorted(set(list(range(every, total, every)) + [total])):
                if str(step) in st.get("segments", {}):
                    continue
                self.sh(f"train_{arm}", [paths.PY, "-m", "raft.train", "--config", self.raft_cfg, "--arm", arm,
                                         "--until-step", step], cwd=paths.RAFT)
                row = merge_probe(step, 1.0)
                why = self.broken_rule(row)
                st.setdefault("segments", {})[str(step)] = {"points": row["points"], "stop": why}
                self.save()
                log(f"arm {arm} after step {step}: system points {row['points']:.3f} (base {self.probes()['base']['points']:.3f})"
                    + (f" -> STOP: {why}" if why else ""))
                if why:
                    break
            st["trained"] = True
            self.save()
        if not st.get("chosen"):
            st["chosen"] = self.pick(arm, merge_probe)
            (out / "chosen.json").write_text(json.dumps(st["chosen"], indent=1))
            self.save()
            log(f"arm {arm} pick: {st['chosen']}")
        if not st.get("evaluated"):
            ch = st["chosen"]
            self.sh(f"eval_{arm}", [paths.PY, "-m", "raft.merge", "--adapter", out / f"step_{ch['step']:06d}", "--scale",
                                    ch["scale"], "--out", out / "merged"], cwd=paths.RAFT)
            if voices:
                raise SystemExit("voice-token arms need the indic-parler-tts-voices adapter in final_eval; not wired here")
            self.final_eval(arm, out / "merged")
            st["evaluated"] = True
            self.save()

    def arms(self):
        for a in self.cfg["arms"]:
            log(f"-- RAFT arm {a} on post-DSP rewards")
            self.arm(a)

    def dpo_arm(self):
        if not self.cfg.get("dpo"):
            log("dpo_arm: off in the config")
            return
        st = self.state["arms"].setdefault("C", {})
        dname = f"{self.name}_dpo"
        ck = paths.DPO_CKPT / dname
        c = ["--config", self.dpo_cfg]

        def merge_probe(step, scale):
            tag = f"C_s{step}_x{scale}"
            if tag in self.probes():
                return self.probes()[tag]
            self.sh("dpo_arm", [paths.PY, "-m", "dpo.merge", "--adapter", ck / f"step_{step:06d}", "--scale", scale,
                                "--out", ck / "probe_merged"], cwd=paths.DPO)
            return self.system_probe(tag, ck / "probe_merged", f"{self.name}_probe_{tag}", "C", step, scale)
        if not st.get("reference"):
            self.sh("dpo_arm", [paths.PY, "-m", "dpo.reference", *c], cwd=paths.DPO)
            st["reference"] = True
            self.save()
        if not st.get("trained"):
            self.sh("dpo_arm", [paths.PY, "-m", "dpo.train", *c, "--plan"], cwd=paths.DPO)
            total = json.loads((ck / "plan.json").read_text())["total_steps"]
            every = self.cfg["probe"]["every_steps"]
            for step in sorted(set(list(range(every, total, every)) + [total])):
                if str(step) in st.get("segments", {}):
                    continue
                self.sh("dpo_arm", [paths.PY, "-m", "dpo.train", *c, "--until-step", step], cwd=paths.DPO)
                row = merge_probe(step, 1.0)
                why = self.broken_rule(row)
                st.setdefault("segments", {})[str(step)] = {"points": row["points"], "stop": why}
                self.save()
                log(f"DPO after step {step}: system points {row['points']:.3f} (base {self.probes()['base']['points']:.3f})"
                    + (f" -> STOP: {why}" if why else ""))
                if why:
                    break
            st["trained"] = True
            self.save()
        if not st.get("chosen"):
            st["chosen"] = self.pick("C", merge_probe)
            (ck / "chosen.json").write_text(json.dumps(st["chosen"], indent=1))
            self.save()
            log(f"DPO pick: {st['chosen']}")
        if not st.get("evaluated"):
            ch = st["chosen"]
            self.sh("dpo_arm", [paths.PY, "-m", "dpo.merge", "--adapter", ck / f"step_{ch['step']:06d}", "--scale",
                                ch["scale"], "--out", ck / "merged"], cwd=paths.DPO)
            self.final_eval("C", ck / "merged")
            st["evaluated"] = True
            self.save()

    def report(self):
        from rdsp.report import build
        print(build(self))

    def go(self, stages, force):
        for st in ORDER:
            if st not in stages:
                continue
            if st in force:
                self.state["stages"].pop(st, None)
            if self.state["stages"].get(st):
                log(f"== {st}: done earlier ({self.state['stages'][st]['finished']}), skipped")
                continue
            log(f"== {st}")
            t0 = time.time()
            getattr(self, "claims_stage" if st == "claims" else st)()
            self.state["stages"][st] = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0)}
            self.save()
            log(f"== {st} done in {(time.time() - t0) / 60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--stages", nargs="*", choices=ORDER)
    ap.add_argument("--force", nargs="*", default=[], choices=ORDER)
    a = ap.parse_args()
    cfg_path = Path(a.config or HERE / "configs" / ("smoke.json" if a.smoke else "raft_dsp.json")).resolve()
    p = Pipeline(cfg_path)
    log(f"RAFT/DPO + DSP '{p.name}': converter {p.cfg['converter']}, DSP groups {p.cfg['dsp_groups']} ({p.groups}); "
        f"samples of {p.cfg['source_data']}; state {p.state_f.name}")
    p.go(a.stages or ORDER, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
