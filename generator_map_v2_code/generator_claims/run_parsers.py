"""How good are the three description -> claims converters, alone and in front of the DSP stage? Resumable: finished
steps are skipped.

    venv/bin/python generator_claims/run_parsers.py --smoke          # 2 items x 2 samples, variant safe (~15-20 min)
    venv/bin/python generator_claims/run_parsers.py                  # configs/parsers.json (~2 h)
    venv/bin/python generator_claims/run_parsers.py --stages report

Stages (logs in generator_claims/logs/):
  inputs    the Stage A items (100 eval_500 items) as converter inputs {id, language, description, text}
  download  models not on disk yet (Qwen2.5-3B-Instruct)                                  (internet, no GPU)
  convert   each converter on every description, one process each (cp, then c3, then c7)  (GPU for c3 / c7)
  compare   claim accuracy vs the gold claims                                              (CPU)
  render    base_v2 samples rendered with each converter's claims, variants all / safe, plus the gold-claims renders
            that do not exist yet (Stage A already has gold 'all')                         (CPU processes)
  eval      every render scored by generator_eval, profile dev                             (GPU, ~10 min per 1,000 samples)
  report    reports/<run>.md"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from conv import paths                                                 # noqa: E402
from conv.common import jsonl, load_cfg, log, write_jsonl             # noqa: E402

ORDER = ["inputs", "download", "convert", "compare", "render", "eval", "report"]


def sh(cmd, log_name: str, env=None) -> None:
    paths.LOGS.mkdir(exist_ok=True)
    lf = paths.LOGS / log_name
    cmd = [str(c) for c in cmd]
    with open(lf, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            fh.write(line)
            fh.flush()
            if line.startswith("[") or "Error" in line or "Traceback" in line:
                sys.stdout.write("    " + line)
                sys.stdout.flush()
    if p.wait() != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}; see {lf}. Re-run the same command to resume.")


class Run:
    def __init__(self, cfg_path: Path):
        self.cfg_path, self.cfg = cfg_path, load_cfg(cfg_path)
        self.dir = paths.RUNS / self.cfg["run"]
        self.dir.mkdir(parents=True, exist_ok=True)
        paths.eval_env_defaults()
        ids = [l.strip() for l in open(paths.STAGE_A / "items.txt") if l.strip()]
        n = self.cfg["items"].get("n")
        if n:                                                         # smoke: n items, half Hindi half Tamil
            hi, ta = [i for i in ids if i.startswith("hi_")], [i for i in ids if i.startswith("ta_")]
            ids = sorted(hi[: n - n // 2] + ta[: n // 2])
        self.items = ids
        self.k = self.cfg["k"]

    def renders(self) -> dict:
        """name -> folder of every render this run scores (converter variants + gold references)."""
        out = {}
        for v in self.cfg["variants"]:
            g = self.cfg["gold_variants"].get(v)
            out[f"gold_{v}"] = (paths.ROOT / g).resolve() if g else self.dir / f"gold_{v}"
            for c in self.cfg["converters"]:
                out[f"{c}_{v}"] = self.dir / f"{c}_{v}"
        return out

    # ---------------------------------------------------------------- stages
    def inputs(self):
        from conv.inputs import cut, from_set
        rows = from_set("eval_500", ids=self.items)
        rows, n_cut = cut(rows, self.cfg.get("max_words"))
        if len(rows) != len(self.items):
            raise SystemExit(f"{len(self.items) - len(rows)} Stage A items are missing from eval_500's manifest")
        write_jsonl(self.dir / "inputs.jsonl", rows)
        log(f"inputs: {len(rows)} descriptions ({sum(len(r['description'].split()) > 300 for r in rows)} longer than 300 "
            f"words; cut by max_words={self.cfg.get('max_words')}: {n_cut})")

    def download(self):
        import os
        env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
        sh([paths.MAIN_PY, "-m", "conv.download", "--config", self.cfg_path], "download.log", env=env)

    def convert(self):
        for c in self.cfg["converters"]:
            sh([paths.MAIN_PY, "-m", "conv.convert", "--config", self.cfg_path, "--converter", c,
                "--input", self.dir / "inputs.jsonl", "--out", self.dir / f"claims_{c}.jsonl"], f"convert_{self.cfg['run']}_{c}.log")

    def gold(self) -> dict:
        from core import data
        con = data.connect()
        return {cid: data.load_item(con, cid)["claims_json"] for cid in self.items}

    def compare(self):
        from conv.compare import compare_item, summarize
        from conv.schema import flatten
        gold = {cid: flatten(cj) for cid, cj in self.gold().items()}
        out = {}
        for c in self.cfg["converters"]:
            rows = {r["id"]: r for r in jsonl(self.dir / f"claims_{c}.jsonl")}
            missing = [i for i in self.items if i not in rows]
            if missing:
                raise SystemExit(f"converter {c}: {len(missing)} items have no claims; run the convert stage")
            out[c] = summarize([compare_item(gold[i], flatten(rows[i]["claims_json"])) for i in self.items])
            o = out[c]["overall"]
            log(f"compare {c}: recall {o['recall']}, precision {o['precision']} ({o['correct']} correct, {o['wrong']} wrong, "
                f"{o['missed']} missed, {o['extra']} extra of {o['gold']} gold)")
        (self.dir / "compare.json").write_text(json.dumps(out, indent=1))

    def render(self):
        from conv.dsp_io import VARIANTS, atomics_for_render, caps, render_dir
        from conv.schema import flatten
        inputs = {r["id"]: r for r in jsonl(self.dir / "inputs.jsonl")}
        texts = {i: inputs[i]["text"] for i in self.items}
        jobs = [(i, k) for i in self.items for k in range(self.k)]
        cap = caps(self.cfg.get("caps", "default"))
        grounding = {}
        for c in self.cfg["converters"]:
            rows = {r["id"]: r for r in jsonl(self.dir / f"claims_{c}.jsonl")}
            at, removed, n_dsp = {}, 0, 0
            for i in self.items:
                at[i], rm = atomics_for_render(rows[i]["claims_json"], inputs[i]["description"], self.cfg.get("ground_numbers", True))
                removed += rm
            from conv.schema import dsp_ids
            D = dsp_ids()
            n_dsp = sum(a["atomic_id"] in D for i in self.items for a in flatten(rows[i]["claims_json"]))
            grounding[c] = {"dsp_atomics": n_dsp, "removed": removed}
            for v in self.cfg["variants"]:
                render_dir(paths.BASE_V2, self.dir / f"{c}_{v}", jobs, at, texts, VARIANTS[v], cap,
                           self.cfg["cpu_workers"], f"{c}_{v}")
        (self.dir / "grounding.json").write_text(json.dumps(grounding, indent=1))
        gold = {i: flatten(cj) for i, cj in self.gold().items()}
        for v in self.cfg["variants"]:
            if not self.cfg["gold_variants"].get(v):                 # gold renders that do not exist yet
                render_dir(paths.BASE_V2, self.dir / f"gold_{v}", jobs, gold, texts, VARIANTS[v], cap,
                           self.cfg["cpu_workers"], f"gold_{v}")

    def eval(self):
        from conv.dsp_io import evaluate_dir
        for name, vd in self.renders().items():
            if not vd.exists():
                raise SystemExit(f"render {name} ({vd}) is missing; run the render stage")
            evaluate_dir(vd, self.items, self.cfg["profile"], f"parsers:{self.cfg['run']}:{name}",
                         paths.LOGS / f"eval_{self.cfg['run']}_{name}.log")

    def report(self):
        from conv.report import build
        print(build(self.cfg, self.dir, self.items, self.renders()))

    def go(self, stages):
        state_f = self.dir / "state.json"
        state = json.loads(state_f.read_text()) if state_f.exists() else {}
        for st in ORDER:
            if st not in stages:
                continue
            log(f"== {st}")
            t0 = time.time()
            getattr(self, st)()
            state[st] = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0)}
            state_f.write_text(json.dumps(state, indent=1))
            log(f"== {st} done in {(time.time() - t0) / 60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--stages", nargs="*", choices=ORDER)
    a = ap.parse_args()
    cfg_path = Path(a.config or HERE / "configs" / ("smoke.json" if a.smoke else "parsers.json")).resolve()
    r = Run(cfg_path)
    log(f"converters '{r.cfg['run']}': {len(r.items)} items x {r.k} samples; converters {list(r.cfg['converters'])}; "
        f"variants {r.cfg['variants']}")
    r.go(a.stages or ORDER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
