"""Download the candidate TTS generators into generator_benchmark/models/<name>/ (plain files, no ~/.cache copy) and
record exactly what was downloaded, for the freeze (freeze.txt needs the commit and the SHA-256 of every checkpoint).

    python generator_benchmark/fetch_models.py --list              # what would be fetched, sizes, licence, access; downloads nothing
    python generator_benchmark/fetch_models.py                     # download + hash the default models
    python generator_benchmark/fetch_models.py --only svara maya2  # some of them
    python generator_benchmark/fetch_models.py --verify            # re-hash the files on disk against the lock (bit-rot / tampering)
    python generator_benchmark/fetch_models.py --update --only svara   # re-pin to the newest commit (otherwise the lock's commit is reused)

What it writes (all under generator_benchmark/models/):
    <name>/...                  the repository files at the pinned commit
    models.lock.json            per model: repo, full commit sha, licence, download time, every file's size and SHA-256,
                                and one tree hash over all files; `verified_against_hub` says the local SHA-256 equals the
                                SHA-256 that Hugging Face stores for each large file (so the download is not corrupt)
    FREEZE_SNIPPET.txt          one line per model, ready to paste into freeze.txt
Re-running keeps the pinned commit and skips files that are already complete, so it is safe to resume. Use the lock file as the
source of truth for "which checkpoint did the benchmark use"."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

HERE = Path(__file__).resolve().parent
JUNK = ["*.mp4", "*.png", "*.jpg", "*.gif", "__pycache__/*", "*/__pycache__/*", ".git*"]     # demo media, caches

# name -> repo and notes. `default` False = only downloaded when named with --only or pulled in by `needs`.
MODELS = {
    "indic-parler-tts": dict(repo="ai4bharat/indic-parler-tts", default=True, needs=["flan-t5-tokenizer"],
                             note="description-controlled TTS, 21 languages; gated (accept the terms on the model page)"),
    "maya2": dict(repo="maya-research/maya2-native", default=True, needs=["mimi", "ecapa-voxceleb"],
                  note="Maya 2 Native, 2.5B, 12 languages, 24 kHz, zero-shot cloning"),
    "qwen3-tts": dict(repo="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", default=True,
                      note="the round-0 generator the problem statement suggests; needs the `qwen-tts` package to run"),
    "svara": dict(repo="kenpath/svara-tts-v1", default=True, needs=["snac-24khz"],
                  note="svara-TTS v1 (Orpheus-style, Llama-3.2-3B base), 19 languages, emotion tags"),
    "indic-speak": dict(repo="bodhan-ai/indic-speak", default=True, needs=["snac-24khz"],
                        note="IndicSpeak (Bodhan AI / AI4Bharat); gated, needs the licence accepted on the model page (done for this account)"),
    "voxcpm2": dict(repo="openbmb/VoxCPM2", default=True,
                    note="VoxCPM2, 2B, 30 languages, 48 kHz output"),
    "qwen2.5-omni-3b": dict(repo="Qwen/Qwen2.5-Omni-3B", default=True,
                            note="Qwen2.5-Omni-3B, used as a TTS through its talker (the Qwen2.5 baseline)"),
    # small weights that the models above would otherwise download from the hub at run time (so they are local and hashed too)
    "snac-24khz": dict(repo="hubertsiuzdak/snac_24khz", default=False, note="SNAC audio codec used by svara and indic-speak"),
    "flan-t5-tokenizer": dict(repo="google/flan-t5-large", default=False, allow=["*.json", "spiece.model"],
                              note="tokenizer of the description encoder of indic-parler-tts (weights not needed)"),
    "mimi": dict(repo="kyutai/mimi", default=False, note="Mimi audio codec used by maya2"),
    "ecapa-voxceleb": dict(repo="speechbrain/spkrec-ecapa-voxceleb", default=False, note="speaker encoder used by maya2"),
    # same family as qwen3-tts, but the voice comes from a free-text description (closest to this task)
    "qwen3-tts-voicedesign": dict(repo="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", default=True,
                                  note="Qwen3-TTS VoiceDesign: voice from a text description"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(files: dict) -> str:
    """One hash over the whole checkpoint: SHA-256 of the sorted lines 'path<TAB>sha256'."""
    return hashlib.sha256("".join(f"{p}\t{v['sha256']}\n" for p, v in sorted(files.items())).encode()).hexdigest()


def local_files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".cache" not in p.relative_to(root).parts:      # snapshot_download keeps its bookkeeping in .cache/
            yield p


def load_lock(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"models": {}}


def save_lock(models_dir: Path, lock: dict) -> None:
    (models_dir / "models.lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    lines = [f"{n}\t{m['repo']}\t{m['commit']}\ttree_sha256={m['tree_sha256']}" for n, m in sorted(lock["models"].items())]
    (models_dir / "FREEZE_SNIPPET.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def access(api: HfApi, repo: str) -> str:
    try:
        api.auth_check(repo)
        return "ok"
    except GatedRepoError:
        return "GATED (accept the terms on huggingface.co/" + repo + ")"
    except RepositoryNotFoundError:
        return "NOT FOUND"
    except HfHubHTTPError as e:
        return f"error {e.response.status_code if e.response is not None else ''}"


def hub_listing(api: HfApi, repo: str, revision: str | None, allow: list[str] | None = None):
    info = api.model_info(repo, revision=revision, files_metadata=True)
    import fnmatch
    allow = allow or ["*"]
    keep = [s for s in info.siblings if not any(fnmatch.fnmatch(s.rfilename, pat) for pat in JUNK)
            and any(fnmatch.fnmatch(s.rfilename, pat) for pat in allow)]
    return info, keep


def fetch(name: str, spec: dict, models_dir: Path, lock: dict, api: HfApi, update: bool) -> bool:
    repo = spec["repo"]
    if not repo:
        print(f"[{name}] SKIPPED: {spec['note']}")
        return False
    acc = access(api, repo)
    if acc != "ok":
        print(f"[{name}] SKIPPED: {repo}: {acc}")
        return False
    pinned = lock["models"].get(name, {})
    revision = pinned.get("commit") if pinned.get("repo") == repo and not update else None
    info, files = hub_listing(api, repo, revision, spec.get("allow"))
    commit = info.sha
    total = sum(s.size or 0 for s in files)
    free = shutil.disk_usage(models_dir).free
    if free < 1.2 * total:
        print(f"[{name}] SKIPPED: needs about {total / 1e9:.1f} GB, only {free / 1e9:.1f} GB free")
        return False
    print(f"[{name}] {repo}@{commit[:12]}  {len(files)} files, {total / 1e9:.2f} GB -> {models_dir / name}", flush=True)
    out = models_dir / name
    snapshot_download(repo, revision=commit, local_dir=out, ignore_patterns=JUNK, allow_patterns=spec.get("allow"), max_workers=8)
    hub_sha = {s.rfilename: s.lfs.sha256 for s in files if getattr(s, "lfs", None) and s.lfs.sha256}
    t0, rec, mismatched = time.time(), {}, []
    expected = {s.rfilename for s in files}
    for p in local_files(out):
        rel = p.relative_to(out).as_posix()
        if rel not in expected:
            continue                                    # a stale file of an older commit in the same folder
        digest = sha256_file(p)
        rec[rel] = {"size": p.stat().st_size, "sha256": digest}
        if rel in hub_sha and hub_sha[rel] != digest:
            mismatched.append(rel)
    missing = sorted(expected - set(rec))
    if mismatched or missing:
        print(f"[{name}] FAILED: hash mismatch {mismatched}, missing {missing}. Delete those files and re-run.")
        return False
    lock["models"][name] = {
        "repo": repo, "commit": commit, "license": (info.card_data.get("license") if info.card_data else None),
        "gated": bool(info.gated), "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_bytes": sum(v["size"] for v in rec.values()), "n_files": len(rec),
        "verified_against_hub": f"{len(hub_sha)} large files match Hugging Face's SHA-256; small files hashed locally only",
        "tree_sha256": tree_hash(rec), "files": rec}
    save_lock(models_dir, lock)
    print(f"[{name}] OK  tree_sha256={lock['models'][name]['tree_sha256'][:16]}...  ({len(hub_sha)} large files verified against the hub, "
          f"hashing took {time.time() - t0:.0f} s)")
    return True


def verify(models_dir: Path, lock: dict, names: list[str]) -> bool:
    ok = True
    for name in names:
        m = lock["models"].get(name)
        if not m:
            print(f"[{name}] not in the lock file")
            ok = False
            continue
        root, bad = models_dir / name, []
        for rel, v in m["files"].items():
            p = root / rel
            if not p.is_file() or p.stat().st_size != v["size"] or sha256_file(p) != v["sha256"]:
                bad.append(rel)
        extra = [p.relative_to(root).as_posix() for p in local_files(root) if p.relative_to(root).as_posix() not in m["files"]]
        print(f"[{name}] {'OK' if not bad else 'CHANGED/MISSING: ' + str(bad)}" + (f"  (extra files not in the lock: {extra})" if extra else ""))
        ok &= not bad
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(MODELS), help="just these models (also how the optional ones are fetched)")
    p.add_argument("--repo", action="append", default=[], metavar="NAME=OWNER/REPO", help="set or override a model's repo, e.g. svara=owner/name")
    p.add_argument("--list", action="store_true", help="show repos, sizes, licences and whether you have access; download nothing")
    p.add_argument("--verify", action="store_true", help="re-hash the local files against models.lock.json")
    p.add_argument("--update", action="store_true", help="re-pin the selected models to the newest commit")
    p.add_argument("--models-dir", default=str(HERE / "models"))
    args = p.parse_args()
    for item in args.repo:
        k, _, v = item.partition("=")
        if k not in MODELS or not v:
            sys.exit(f"--repo expects NAME=OWNER/REPO with NAME one of {list(MODELS)}")
        MODELS[k]["repo"] = v
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    names = args.only or [n for n, s in MODELS.items() if s["default"]]
    for n in list(names):                               # add the base weights a model needs
        names += [d for d in MODELS[n].get("needs", []) if d not in names]
    api, lock = HfApi(), load_lock(models_dir / "models.lock.json")
    if args.verify:
        sys.exit(0 if verify(models_dir, lock, [n for n in names if n in lock["models"]] or list(lock["models"])) else 1)
    if args.list:
        total = 0
        for n in names:
            s = MODELS[n]
            if not s["repo"]:
                print(f"{n:24} (repo not set)  {s['note']}")
                continue
            acc = access(api, s["repo"])
            try:
                info, files = hub_listing(api, s["repo"], lock["models"].get(n, {}).get("commit"), s.get("allow"))
                size = sum(f.size or 0 for f in files)
                total += size
                print(f"{n:24} {s['repo']:42} {size / 1e9:6.2f} GB  {str(info.card_data.get('license') if info.card_data else '?'):10} access: {acc}"
                      f"{'  [downloaded]' if n in lock['models'] else ''}")
            except Exception as e:
                print(f"{n:24} {s['repo']:42} access: {acc} ({type(e).__name__})")
        print(f"\ntotal about {total / 1e9:.1f} GB; free on this disk: {shutil.disk_usage(models_dir).free / 1e9:.0f} GB")
        return
    results = {n: fetch(n, MODELS[n], models_dir, lock, api, args.update) for n in names}
    print("\nsummary:", ", ".join(f"{n}: {'ok' if ok else 'NOT fetched'}" for n, ok in results.items()))
    print(f"lock file: {models_dir / 'models.lock.json'}   |   for freeze.txt: {models_dir / 'FREEZE_SNIPPET.txt'}")
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
