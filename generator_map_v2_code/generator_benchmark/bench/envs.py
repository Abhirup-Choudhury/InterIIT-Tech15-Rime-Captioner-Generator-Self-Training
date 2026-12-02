"""Which python runs which model. Models whose packages conflict with the main environment get their own (setup_envs.py)."""
from .adapters import env_group
from .paths import ENVS, MAIN_PYTHON


def python_for(model: str) -> tuple[str, str]:
    """(path of the interpreter, a note). Falls back to the main python if the model's own environment does not exist yet."""
    group = env_group(model)
    if group == "main":
        return str(MAIN_PYTHON), "main environment"
    p = ENVS / group / "bin" / "python"
    if p.exists():
        return str(p), f"environment '{group}'"
    return str(MAIN_PYTHON), f"WARNING: environment '{group}' not found (run: python generator_benchmark/setup_envs.py {group}); using the main python"
