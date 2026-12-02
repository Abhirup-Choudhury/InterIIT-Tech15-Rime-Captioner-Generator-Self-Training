"""Model wrappers. Each has a real class and (in mock_models.py) a stand-in for dry runs."""
import glob, inspect, json, os, re, sys
from pathlib import Path


def find_dir(pattern_list):
    for p in pattern_list:
        h = sorted(glob.glob(p, recursive=True), key=len)
        if h: return h[0]
    return None


def extract_json(text):
    """First balanced {...} object in text; tolerant of ```json fences and trailing commas."""
    if not text: return None
    t = re.sub(r"```(?:json)?", "", text)
    s = t.find("{")
    while s != -1:
        depth = 0
        for i in range(s, len(t)):
            depth += (t[i] == "{") - (t[i] == "}")
            if depth == 0:
                chunk = re.sub(r",\s*([}\]])", r"\1", t[s:i + 1])
                try: return json.loads(chunk)
                except Exception: break
        s = t.find("{", s + 1)
    return None


class MossCaptioner:
    """OpenMOSS-Team/MOSS-Audio-8B-Instruct via the repo's own classes, mirroring the repo's infer.py exactly."""
    def __init__(self, repo_dir, weights_dir, device="cuda:0"):
        import torch
        sys.path.insert(0, str(repo_dir))
        from src.audio_io import load_audio
        from src.modeling_moss_audio import MossAudioModel
        from src.processing_moss_audio import MossAudioProcessor
        self.torch, self.load_audio, self.repo_dir, self.sig = torch, load_audio, repo_dir, "proc(text=, audios=[], return_tensors='pt')"
        self.model = MossAudioModel.from_pretrained(str(weights_dir), trust_remote_code=True, dtype="auto", device_map=device).eval()
        self.proc = MossAudioProcessor.from_pretrained(str(weights_dir), trust_remote_code=True, enable_time_marker=True)
        self.sr = self.proc.config.mel_sr

    def caption(self, wav_path, prompt, n=5, temperature=0.8, top_p=0.95, top_k=50, max_new_tokens=1400):
        torch = self.torch
        raw = self.load_audio(str(wav_path), sample_rate=self.sr)
        outs = []
        for _ in range(n):
            inp = self.proc(text=prompt, audios=[raw], return_tensors="pt").to(self.model.device)
            if inp.get("audio_data") is not None:
                inp["audio_data"] = inp["audio_data"].to(self.model.dtype)
            inp["audio_input_mask"] = inp["input_ids"] == self.proc.audio_token_id
            with torch.no_grad():
                g = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=True, num_beams=1,
                                        temperature=temperature, top_p=top_p, top_k=top_k, use_cache=True)
            outs.append(self.proc.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs


class QwenLLM:
    """Qwen3-8B 4-bit AWQ, thinking off. Needs the autoawq wheel (installed from the fetched wheels folder)."""
    def __init__(self, path, device="cuda:1"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForCausalLM.from_pretrained(str(path), device_map=device, torch_dtype=torch.float16).eval()

    def chat(self, system, user, max_new_tokens=400):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(txt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            g = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def verdict(self, field, gt_text, cap_text):
        sys_p = ("You compare a ground-truth statement about an audio clip with a captioner's statement. "
                 'Answer JSON only: {"verdict": "entails|contradicts|not_mentioned"}. '
                 "entails = the captioner says the same thing; contradicts = it says something incompatible; "
                 "not_mentioned = it says nothing about it.")
        out = self.chat(sys_p, f"Field: {field}\nGround truth: {gt_text}\nCaptioner: {cap_text or '(nothing)'}", 40)
        j = extract_json(out) or {}
        v = str(j.get("verdict", "")).lower()
        return v if v in ("entails", "contradicts", "not_mentioned") else "not_mentioned"


class NLIJudge:
    """MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli: premise = captioner text, hypothesis = ground truth."""
    def __init__(self, path, device="cuda:2"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(device).eval()
        self.labels = {int(k): v.lower() for k, v in self.model.config.id2label.items()}

    def verdict(self, field, gt_text, cap_text):
        if not cap_text: return "not_mentioned"
        enc = self.tok(cap_text[:1500], gt_text, return_tensors="pt", truncation=True, max_length=512).to(self.model.device)
        with self.torch.no_grad():
            p = self.model(**enc).logits.softmax(-1)[0]
        lab = self.labels[int(p.argmax())]
        return {"entailment": "entails", "contradiction": "contradicts"}.get(lab, "not_mentioned")


class Embedder:
    """bge-small-en-v1.5: maps a free-text label to the nearest vocabulary label."""
    def __init__(self, path, device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(str(path), device=device)

    def nearest(self, text, options, min_sim=0.55):
        import numpy as np
        e = self.m.encode([text] + list(options), normalize_embeddings=True)
        sims = e[1:] @ e[0]; i = int(np.argmax(sims))
        return (options[i], float(sims[i])) if sims[i] >= min_sim else (None, float(sims[i]))
