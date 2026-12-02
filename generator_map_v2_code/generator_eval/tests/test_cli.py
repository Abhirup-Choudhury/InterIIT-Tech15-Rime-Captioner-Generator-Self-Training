import json
from types import SimpleNamespace

import numpy as np
import pytest

import cli
from metrics import naturalness
from proxy import model as proxy_model
from scripts import build_reference
from tests.conftest import ROWS
from tests.test_report import D, EMB, env  # noqa: F401  (env is a fixture)


def test_selfcheck_and_reference(env, monkeypatch, tmp_cache, capsys):
    cli.main(["selfcheck", "--language", "hindi", "--n", "20", "--skip-b"])
    assert (tmp_cache / "selfcheck" / "selfcheck_atomic.csv").is_file()
    monkeypatch.setattr(build_reference.data, "load_gt_audio", lambda item: (np.zeros(16000, np.float32), 16000))
    cli.main(["reference", "--language", "tamil", "--n", "20"])
    ref = naturalness.load_reference(tmp_cache / "reference_tamil.npz")
    assert len(ref["clip_ids"]) == sum(r["language"] == "tamil" for r in ROWS)


def test_estimate_run_rescore_compare(env, tmp_path, capsys):
    items = env.items[:3]
    r1, r2 = env.make_run("r1", items, k=2), env.make_run("r2", items, k=2)
    capsys.readouterr()
    cli.main(["estimate", "--run-dir", str(r1), "--profile", "dev"])
    est = json.loads(capsys.readouterr().out)
    assert est["items"] == 3 and est["k"] == 2 and est["judge_calls"] == 6 and est["convert_calls"] == 0
    assert "LLM_COST_GUESS_USD" in est["cost_source"] and env.calls == []           # spends nothing
    cli.main(["run", "--run-dir", str(r1), "--mode", "eval", "--profile", "dev", "--ckpt-hash", "c1"])
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "complete" and len(env.calls) == 6
    cli.main(["estimate", "--run-dir", str(r1), "--profile", "dev"])
    assert "cached judge calls" in json.loads(capsys.readouterr().out)["cost_source"]
    cli.main(["run", "--run-dir", str(r2), "--mode", "eval", "--profile", "dev", "--budget", "0.003"])
    assert json.loads(capsys.readouterr().out)["status"] == "incomplete"
    cli.main(["rescore", "--run", str(r1)])
    assert json.loads(capsys.readouterr().out)["points"] == first["points"]
    d = D + EMB
    m = SimpleNamespace(kind="linear", mu=np.zeros(d, np.float32), sd=np.ones(d, np.float32), col_w=None,
                        pca=SimpleNamespace(mean_=np.zeros(d, np.float32), components_=np.eye(4, d, dtype=np.float32)),
                        coef=np.array([1, -1, 0.5, 0], np.float32), T=1.0)
    proxy_model.save_model(m, tmp_path / "tiny.npz", extras={"alpha": 0.47, "dsp_lo": np.full(D, -9.0),
                                                             "dsp_hi": np.full(D, 9.0)})
    cli.main(["compare", "--run", str(r2), "--against", str(r1), "--model", str(tmp_path / "tiny.npz")])
    cmp = json.loads(capsys.readouterr().out)
    assert cmp["run_a"] == "r1" and cmp["run_b"] == "r2" and any("incomplete" in w for w in cmp["warnings"])


def test_run_items_file_and_unknown_ids(env, tmp_path, capsys):
    items = env.items[:3]
    r1 = env.make_run("r1", items, k=2)
    ids = tmp_path / "eval_set.txt"
    ids.write_text("\n".join(i["clip_id"] for i in items[:2]) + "\n")
    cli.main(["estimate", "--run-dir", str(r1), "--profile", "full", "--items", str(ids)])
    assert json.loads(capsys.readouterr().out)["items"] == 2
    ids.write_text("not_a_clip\n")
    with pytest.raises(SystemExit, match="--jsonl"):
        cli.main(["estimate", "--run-dir", str(r1), "--profile", "full", "--items", str(ids)])


def test_limit_one_item_end_to_end(env, monkeypatch, capsys):
    monkeypatch.setattr(cli.settings, "ITEM_LIMIT", None)
    run_dir = env.make_run("one", env.items[:3], k=1)
    cli.main(["estimate", "--run-dir", str(run_dir), "--profile", "full", "--limit", "1"])
    assert json.loads(capsys.readouterr().out)["items"] == 1
    cli.main(["run", "--run-dir", str(run_dir), "--mode", "train", "--profile", "full", "--limit", "1"])
    res = json.loads(capsys.readouterr().out)
    assert res["status"] == "complete" and res["points"]["diversity"] is None    # K = 1: no diversity
    rep = json.loads((run_dir / "results" / "run_report.json").read_text())
    assert rep["n_items"] == 1 and rep["n_samples"] == 1 and len(env.calls) == 1
