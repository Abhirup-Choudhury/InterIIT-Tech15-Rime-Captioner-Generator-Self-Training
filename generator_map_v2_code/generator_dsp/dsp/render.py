"""Render one generated sample: measure, then for each action group in signal order fix only the claims the sample
fails, re-measuring after every edit (the scorer's own measurement and checks).

    voice: timeline -> pitch -> onset -> loudness    recording: room -> noise -> channel

An edit is kept only if the sample then meets MORE DSP claims in total (an edit that fixes one claim by breaking
another, or fixes nothing, only costs naturalness): otherwise it is reverted and logged as such.
The log of a sample: DSP claims met before / after per group, and per action how many claims failed, how many the edit
fixed, the net change over all claims, what it did, and what it could not do (capped / impossible)."""
import numpy as np

from . import channel, envelope, noise, pitch, room, timeline
from .audio import load, measure, save
from .targets import ORDER, failing, tally
from relevance.checks import is_negative, lab


def met_total(atomics, m) -> int:
    return sum(v[0] for v in tally(atomics, m).values())


ACTIONS = {"timeline": timeline.apply, "pitch": pitch.apply, "onset": envelope.onset, "loudness": envelope.loudness,
           "room": room.apply, "noise": noise.apply, "channel": channel.apply}


def clip_asked(atomics: list[dict]) -> bool:
    return any(a["atomic_id"] == "clipping" and not is_negative(lab(a)) for a in atomics)


def step(g: str, y: np.ndarray, sr: int, m: dict, atomics: list[dict], text: str, caps: dict, rng, clipping: bool,
         edit=None):
    """One action group: fix the claims of group g the sample fails, keep the edit only if more DSP claims are met.
    `edit(y, sr, m, fails) -> (y2, info)` replaces the group's own action (generator_flow's pitch engine); None = the
    action of ACTIONS. Returns (y, m, log entry)."""
    fails = failing(atomics, m, g)
    if not fails:
        return y, m, {"failing": 0}
    try:
        y2, info = ACTIONS[g](y, sr, m, fails, atomics, caps, rng) if edit is None else edit(y, sr, m, fails)
    except Exception as e:                           # one bad edit must not stop the run: logged, sample kept as is
        y2, info = None, {"error": f"{type(e).__name__}: {e}"}
    entry = {"failing": len(fails), **info}
    if y2 is not None and len(y2) and np.all(np.isfinite(y2)):
        peak = float(np.max(np.abs(y2)))
        if peak > 0.98 and not clipping:
            y2 = y2 * (0.95 / peak)
        m2 = measure(y2, sr, text)
        entry["fixed"] = len(fails) - len(failing(atomics, m2, g))
        gain = met_total(atomics, m2) - met_total(atomics, m)
        entry["net"] = gain
        if gain > 0:                                 # keep an edit only if the sample now meets more DSP claims in all
            y, m = y2, m2
        else:
            entry["reverted"] = True
    return y, m, entry


def render(y: np.ndarray, sr: int, atomics: list[dict], text: str, groups: list[str], caps: dict, seed: int):
    rng = np.random.default_rng(seed)
    m = measure(y, sr, text)
    before, log = tally(atomics, m), {}
    clipping = clip_asked(atomics)
    for g in ORDER:
        if g not in groups:
            continue
        y, m, log[g] = step(g, y, sr, m, atomics, text, caps, rng, clipping)
    return y, {"before": before, "after": tally(atomics, m), "actions": log}


def job(args: tuple) -> dict:
    """Worker: (src wav, dst wav, atomics, text, groups, caps, seed, key) -> log (the rendered wav is written)."""
    src, dst, atomics, text, groups, caps, seed, key = args
    y, sr = load(src)
    out, lg = render(y, sr, atomics, text, groups, caps, seed)
    save(dst, out, sr)
    return {"key": key, **lg}
