"""Parler's own description encoder, reused unchanged: Flan-T5-large's encoder (24 layers, d_model 1024) with the
weights stored in Indic Parler-TTS's checkpoint (text_encoder.*), and the description tokenizer Parler's benchmark
adapter uses. Frozen, no gradient. F5 env.

The description is never cut: T5's relative position buckets take any length (Parler's adapter passes it whole too).
encode() returns (states (b, m, 1024), mask (b, m) bool) and pooled() the masked mean (the duration predictor's input)."""
import json

from . import paths


class DescEncoder:
    def __init__(self, device, dtype=None):
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer, T5Config, T5EncoderModel
        self.torch = torch
        self.device = device
        self.dtype = dtype or torch.bfloat16
        cfg = json.loads((paths.PARLER / "config.json").read_text())["text_encoder"]
        keep = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("architectures",)}
        self.model = T5EncoderModel(T5Config(**keep))
        sd = {}
        with safe_open(str(paths.PARLER / "model.safetensors"), "pt") as h:
            for k in h.keys():
                if k.startswith("text_encoder."):
                    sd[k[len("text_encoder."):]] = h.get_tensor(k)
        if "encoder.embed_tokens.weight" not in sd and "shared.weight" in sd:
            sd["encoder.embed_tokens.weight"] = sd["shared.weight"]
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        self.load_report = {"tensors": len(sd), "missing": list(missing), "unexpected": list(unexpected)}
        if missing or unexpected:
            raise RuntimeError(f"Parler's text encoder did not load cleanly: {self.load_report}")
        self.model = self.model.to(device=device, dtype=self.dtype).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        tok = paths.T5_TOK if paths.T5_TOK.is_dir() else cfg.get("_name_or_path", "google/flan-t5-large")
        self.tok = AutoTokenizer.from_pretrained(str(tok))
        self.dim = int(cfg["d_model"])

    def encode(self, texts: list[str], chunk: int = 16):
        """-> (states (b, m, d) in self.dtype, mask (b, m) bool); chunked, no grad; padded to the batch's longest."""
        torch = self.torch
        outs, masks = [], []
        for i in range(0, len(texts), chunk):
            t = self.tok(list(texts[i:i + chunk]), return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                h = self.model(input_ids=t.input_ids, attention_mask=t.attention_mask).last_hidden_state
            outs.append(h)
            masks.append(t.attention_mask.bool())
        m = max(x.shape[1] for x in outs)
        states = torch.cat([torch.nn.functional.pad(x, (0, 0, 0, m - x.shape[1])) for x in outs])
        mask = torch.cat([torch.nn.functional.pad(x, (0, m - x.shape[1]), value=False) for x in masks])
        return states, mask

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text).input_ids)

    @staticmethod
    def pooled(states, mask):
        w = mask.unsqueeze(-1).to(states.dtype)
        return (states * w).sum(1) / w.sum(1).clamp(min=1)
