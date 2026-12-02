"""Regenerate ATOMS.md from the registry and the rubric config (never edit ATOMS.md by hand).

    python -m scripts.gen_atoms_md
"""
from configs import paths
from configs import rubric_config as RC
from scoring import registry, typemap


def render():
    reg = registry.load()
    L = ["# ATOMS (generated - do not edit)", "",
         f"Registry `{paths.ATOMS_FILE.name}` schema {reg['schema_version']}, API schema {reg.get('api_schema_version')}, "
         f"rubric {RC.RUBRIC_VERSION}, config `{RC.config_hash()}`.", "",
         "Every enumerated atom also accepts `other` (+ `note`). `unmapped` = fits no atom; its type goes in `note`.", "",
         "| group | atom | values | unit | filled_by | parent type (weight) |", "|---|---|---|---|---|---|"]
    for g in reg["groups"] + ["*"]:
        for name in [n for n, a in reg["atoms"].items() if a["group"] == g]:
            a = reg["atoms"][name]
            if name == "unmapped":
                t = "type named in note"
            elif any(o["atom"] == name for o in RC.VALUE_TYPE_OVERRIDES) and name not in RC.ATOM_TYPE:
                t = "; ".join(f"{o['value']} -> {o['type']}" for o in RC.VALUE_TYPE_OVERRIDES if o["atom"] == name)
            else:
                t0 = typemap.type_and_family(name, (a["values"] or [None])[0])[0]
                t = f"{t0} ({RC.TYPE_WEIGHTS[t0]})"
                extra = [f"{o['value']} {o['polarity']} -> {o['type']}" for o in RC.VALUE_TYPE_OVERRIDES
                         if o["atom"] == name]
                if extra:
                    t += "; " + "; ".join(extra)
            L.append(f"| {g} | {name}{' (PROVISIONAL)' if a.get('provisional') else ''} | "
                     f"{', '.join(a['values']) or '-'} | {a.get('unit') or '-'} | {a.get('filled_by')} | {t} |")
    L += ["", "## Claim fields", "", ", ".join(f"`{f}`" for f in reg["claim_fields"]), "",
          "Cleaned claims omit defaults/nulls: missing `polarity` = present, missing `hedged` = false.", ""]
    return "\n".join(L)


def main():
    (paths.REPO_ROOT / "ATOMS.md").write_text(render(), encoding="utf-8")
    print("wrote ATOMS.md")


if __name__ == "__main__":
    main()
