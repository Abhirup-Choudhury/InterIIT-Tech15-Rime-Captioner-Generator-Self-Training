"""Plain-text description -> validated v3 claims, using the team's CALIBRATED converter
(converter_api package, 5 group calls). This module does NOT re-implement the converter:
it only wires it, validates claim by claim and caches raw outputs so re-scores are
identical. The same converter is used for candidates, the golden control and teacher claims.

Cache key: prompt version, API schema version, model, group, cut description, transcript.

Backends (rubric_config.CONVERTER["backend"]):
  converter_api      call converter_api (see _call_converter_api for the expected entry point)
  hf_local           CONVERTER["model"] via transformers with the converter_api prompt files (Kaggle)
  cache_only         never call a model; missing cache entry = error (deterministic re-score)
  cache_or_fallback  cache, else converter_api if importable, else ConverterUnavailable
"""
import hashlib
import importlib
import json

from configs import paths
from configs import rubric_config as RC
from scoring import claims as CL
from scoring import normalize as N
from scoring import registry


class ConverterUnavailable(RuntimeError):
    pass


def _call_converter_api(group, description, transcript, prompt_version):
    """Expected entry point in the team package (adapt here if its name differs):
        converter_api.run.convert_group(description, transcript, group, prompt_version) -> dict
    returning {"schema_version": ..., "claims": [...]} (raw, before validation)."""
    for mod_name, fn_name in (("converter_api.run", "convert_group"), ("converter_api", "convert_group"),
                              ("converter_api.common.run", "convert_group")):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        fn = getattr(mod, fn_name, None)
        if fn:
            return fn(description, transcript, group, prompt_version)
    raise ConverterUnavailable("converter_api not found or has no convert_group(); see INTEGRATION.md step 4")


class Converter:
    def __init__(self, backend=None, prompt_version=None, model=None):
        self.backend = backend or RC.CONVERTER["backend"]
        self.prompt_version = prompt_version or RC.CONVERTER["prompt_version"]
        self.model = model or RC.CONVERTER["model"]
        self.dir = paths.CACHE_DIR / "converter"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._hf = None

    def key(self, group, description, transcript):
        blob = json.dumps([self.prompt_version, registry.api_schema_version(), self.model, group,
                           N.cut_description(description), transcript or ""], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _raw(self, group, description, transcript):
        p = self.dir / f"{self.key(group, description, transcript)}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        if self.backend == "cache_only":
            raise ConverterUnavailable(f"no cached converter output for group {group}")
        if self.backend == "hf_local":
            obj = self._hf_call(group, description, transcript)
        else:
            obj = _call_converter_api(group, N.cut_description(description), transcript, self.prompt_version)
        p.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        return obj

    def _hf_call(self, group, description, transcript):
        raise ConverterUnavailable(
            "hf_local: load the converter_api prompt for this group and run CONVERTER['model'] greedy "
            "(implement here only if converter_api has no local runner)")

    def convert(self, description, transcript=""):
        """-> (claims, stats). One bad claim does not drop the call."""
        claims, stats = [], {"invalid": 0, "groups_failed": 0, "n_raw": 0}
        for g in RC.CONVERTER["groups"]:
            try:
                obj = self._raw(g, description, transcript)
            except ConverterUnavailable:
                raise
            except Exception:
                stats["groups_failed"] += 1
                continue
            good, bad, err = CL.validate_claims(obj, g)
            if err:
                stats["groups_failed"] += 1
            stats["invalid"] += len(bad)
            stats["n_raw"] += len(good) + len(bad)
            claims += good
        return claims, stats
