import copy
import json
import sqlite3
from pathlib import Path

import pytest

from core import settings

# fixtures/rows.json holds 20 rows of the team's dataset (transcripts, reference descriptions, measurements), so it is
# not distributed with the code. Without it the tests that read those rows are not collected and `db` is skipped.
_ROWS_FILE = Path(__file__).parent / "fixtures" / "rows.json"
FIXTURE = json.loads(_ROWS_FILE.read_text()) if _ROWS_FILE.is_file() else None
ROWS = FIXTURE["rows"] if FIXTURE else []
NEEDS_ROWS = ["test_checks.py", "test_cli.py", "test_judge.py", "test_data.py", "test_claims.py", "test_naturalness.py",
              "test_report.py", "test_tags.py", "test_local_llm.py"]
collect_ignore = [] if FIXTURE else NEEDS_ROWS


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    """Every test gets its own CACHE_DIR, and its own copy of the settings the CLI changes (PROFILES, ITEM_LIMIT)."""
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(settings, "PROFILES", copy.deepcopy(settings.PROFILES))
    monkeypatch.setattr(settings, "ITEM_LIMIT", settings.ITEM_LIMIT)
    monkeypatch.setattr(settings, "LLM_BACKEND", "openrouter")    # the older tests mock describe_clip.call; test_local_llm.py uses "local"
    return tmp_path / "cache"


@pytest.fixture
def db(tmp_path):
    """Temp database with the 6 fixture rows plus one synthetic row that is not done."""
    if FIXTURE is None:
        pytest.skip("fixtures/rows.json (dataset rows) is not distributed with the code")
    path = tmp_path / "t.sqlite"
    cols = [c for c, _ in FIXTURE["columns"]]
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE training_clips ({', '.join(f'{c} {t}' for c, t in FIXTURE['columns'])})")
    pending = dict(ROWS[0], clip_id="ta_pending_0001", language="tamil", status="pending")
    for r in [*ROWS, pending]:
        con.execute(f"INSERT INTO training_clips VALUES ({', '.join('?' * len(cols))})", [r[c] for c in cols])
    con.commit()
    con.close()
    return path
