"""Run settings. Captioners are listed here only for running them; the scorer never
branches on a model name (acceptance check: grep scoring/ for model names)."""
CAPTIONERS = [
    # {"name": "qwen3-omni-captioner", "weights": "/kaggle/input/..."},
]
CONTROL_NAMES = ["control:empty", "control:generic", "control:golden", "control:golden_converted"]
DECODING = {"do_sample": False, "temperature": 0.0, "num_beams": 1}
KAGGLE = {"gpus": "4x L4", "internet": False}
