"""Stand-ins for dry runs without GPUs (python run_v2.py --mock)."""
import difflib, json, random
from common2 import flatten, unflatten


class MockMoss:
    """Perturbs the ground truth with planted weaknesses: noisy numbers, mistimed pauses, wrong addressee/purpose, dropped fields."""
    def __init__(self, gts): self.by = {g["clip_id"]: g for g in gts}
    def caption(self, wav_path, prompt, n=5, **kw):
        from pathlib import Path
        g = self.by[Path(wav_path).stem]; outs = []
        for k in range(n):
            r = random.Random(f"{g['clip_id']}-{k}-{random.random() if k == 99 else 0}"); atoms = []
            for a in flatten(g["claims"]):
                a = dict(a)
                if a["id"] in ("individual_addressee", "speech_purpose") and r.random() < .7: a["label"] = r.choice(["a friend", "nobody", "an audience", "self talk"])
                if a["id"] == "noise_floor" and a["value"] is not None: a["value"] += r.gauss(10, 8)
                if a["id"] == "median_f0" and a["value"] is not None: a["value"] *= 2 ** (r.gauss(0, 1) / 12)
                if a["start"] is not None: a["start"] += r.choice([0, 0.05, 0.6]); a["end"] = (a["end"] or a["start"]) + r.choice([0, 0.05, 0.6])
                if a["id"] in ("breath_group", "pitch_fall") and r.random() < .5: continue
                if r.random() < .08: continue
                atoms.append(a)
            outs.append(json.dumps({"claims": unflatten(atoms), "description": g["description"] if r.random() < .6 else "A person speaks in a quiet room."}, ensure_ascii=False))
        return outs


class MockJudge:
    def __init__(self, noise=0.0, seed=0): self.noise, self.r = noise, random.Random(seed)
    def verdict(self, field, gt_text, cap_text):
        if not cap_text: return "not_mentioned"
        s = difflib.SequenceMatcher(None, gt_text.lower(), cap_text.lower()).ratio()
        v = "entails" if s > .6 else "not_mentioned" if s > .3 else "contradicts"
        if self.r.random() < self.noise: v = self.r.choice(["entails", "contradicts", "not_mentioned"])
        return v


class MockLLM:
    def chat(self, system, user, max_new_tokens=400): return user.split("DRAFT:", 1)[-1].strip()
