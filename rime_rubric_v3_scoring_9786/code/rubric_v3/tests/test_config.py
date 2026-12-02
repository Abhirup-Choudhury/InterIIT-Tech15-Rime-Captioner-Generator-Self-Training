"""Config integrity: every atom mapped, registry-derived lists, ATOMS.md current, hash coverage."""
from configs import paths
from configs import rubric_config as RC
from scoring import registry, typemap
from tests._harness import run


def test_every_atom_has_a_type():
    for name, a in registry.atoms().items():
        if name == "unmapped":
            continue
        for v in a["values"] or [None]:
            t, fam = typemap.type_and_family(name, v)
            assert t in RC.TYPE_WEIGHTS, (name, v)


def test_type_map_decisions():
    assert typemap.type_and_family("phrase_ending", "fall")[0] == "morphology"
    assert typemap.type_and_family("event", "any", "absent") == ("other_sounds", "event=any_absent")
    assert typemap.type_and_family("event", "laugh")[0] == "event"
    assert typemap.type_and_family("voice_quality", "other") == ("source", "source:other")
    assert typemap.type_and_family("unmapped", "other", note="Subtext: x")[0] == "subtext"
    assert typemap.type_and_family("unmapped", "other", note="the intent")[0] is None


def test_code_atomics_from_registry():
    assert set(registry.code_atomics()) == {n for n, a in registry.atoms().items() if a["filled_by"] == "code"}


def test_ordinals_use_registry_values():
    for atom, order in RC.ORDINALS.items():
        assert set(order) <= set(registry.values(atom)), atom


def test_hash_includes_registry_and_api_version():
    d = RC.as_dict()
    assert d["REGISTRY_VERSION"] == registry.version() and d["API_SCHEMA_VERSION"] == registry.api_schema_version()
    h = RC.config_hash()
    old = RC.TYPE_WEIGHTS["pitch"]
    RC.TYPE_WEIGHTS["pitch"] = 9
    try:
        assert RC.config_hash() != h
    finally:
        RC.TYPE_WEIGHTS["pitch"] = old
    assert RC.config_hash() == h


def test_atoms_md_is_current():
    from scripts.gen_atoms_md import render
    p = paths.REPO_ROOT / "ATOMS.md"
    assert p.exists() and p.read_text(encoding="utf-8") == render(), "run python -m scripts.gen_atoms_md"


if __name__ == "__main__":
    run(globals())
