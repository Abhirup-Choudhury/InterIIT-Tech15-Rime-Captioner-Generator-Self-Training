"""The map-v2 generator inside the loop: rendering (phase 1 and phase 2 rollouts) and the GROW-RL update (phase 2).

Rendering is infer.MapV2Generator's computation (generator_map_v2_code/infer.py): Flan-T5 states of the description,
the stated length or DurNet, the control map from the description (f5ctrl.maps.from_description, rule parser p3),
f5ctrl.sampler.sample (Euler, CFG w, the map kept in the unconditional branch, guidance rescale) and Vocos.
Samples are batched only when they share text and length (F5 is not padding-invariant).

The update is GROW-RL (generator_r2/r2/grow/train.py, arXiv 2608.03215): advantage-weighted flow matching on the
rollouts' own mels, w_k |v_theta - (x1 - x0)|^2 + beta |v_theta - v_ref|^2 on the conditional AND unconditional branch,
v_ref from the frozen starting model. Trainable: LoRA r on the DiT (generator_r2/r2/grow/lora.py), the cross-attention
+ null token and the map layers. The core DiT stays frozen.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "generator_map_v2_code"
for p in (GEN / "generator_f5", GEN / "generator_f5_ctrl", GEN / "generator_parser3"):
    if str(p) not in sys.path:
        sys.path.append(str(p))                       # appended: the rubric's packages keep precedence
CKPT = GEN / "generator_f5_ctrl" / "checkpoints" / "ctrl_v2" / "b" / "final"
DUR = GEN / "generator_f5" / "checkpoints" / "f5_v1" / "duration.pt"
LANG = {"hindi": "hi", "tamil": "ta", "hi": "hi", "ta": "ta"}


def _lora_module():
    spec = importlib.util.spec_from_file_location("grow_lora", GEN / "generator_r2" / "r2" / "grow" / "lora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Generator:
    def __init__(self, device, ckpt: Path = CKPT, nfe: int = 16, w: float = 2.0, uncond_map: bool = True,
                 rescale: float = 0.7, max_s: float = 30.0, lora_r: int = 32, lora_alpha: float = 32.0,
                 lr_lora: float = 2e-5, lr_new: float = 2e-6, train_xattn: bool = True, train_map: bool = True,
                 trainable: bool = True, compile_render: bool = False, tf32: bool = False):
        from f5desc import duration as Dur
        from f5desc import f5base
        from f5desc import sampler as S
        from f5desc.desc_encoder import DescEncoder
        from f5ctrl import maps
        from f5ctrl import sampler as CS
        from f5ctrl.model import load_trained
        self.B, self.S, self.CS, self.maps, self.Dur = f5base, S, CS, maps, Dur
        self.dev = device
        self.tf32 = tf32
        self.model, self.meta = load_trained(ckpt, device, "ema")
        self.ckpt = Path(ckpt)
        self.enc = DescEncoder(device)
        self.dur, _ = Dur.load(DUR, device)
        self.vmap, _ = f5base.vocab()
        self.voc = f5base.load_vocos(device)
        self.opts = dict(nfe=nfe, w=w, uncond_map=uncond_map, rescale=rescale)
        self.max_frames = int(max_s * f5base.FPS)
        self.ver = int(self.meta.get("map_version", 1))
        self.mopts = self.meta.get("map_opts")
        self.params, self.opt, self.ref = [], None, None
        if trainable:
            self.ref, _ = load_trained(ckpt, device, "ema")
            self.ref.eval()
            for p in self.ref.parameters():
                p.requires_grad_(False)
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.lora = _lora_module()
            torch.manual_seed(0)                       # identical LoRA initialisation on every GPU
            lp = self.lora.apply(self.model.m.dit, int(lora_r), float(lora_alpha))
            new = []
            if train_xattn:
                new += list(self.model.m.xattn.parameters()) + [self.model.m.null]
            if train_map:
                new += list(self.model.inp.parameters()) + list(self.model.film.parameters())
            for p in lp + new:
                p.requires_grad_(True)
            self.model.m.checkpointing = True
            self.params = lp + new
            self.opt = torch.optim.AdamW([{"params": lp, "lr": float(lr_lora)}, {"params": new, "lr": float(lr_new)}],
                                         betas=(0.9, 0.99), weight_decay=0.0)
            self.lrs = (float(lr_lora), float(lr_new))
        self.model.eval()
        self._compiled = None
        if compile_render:
            # torch.compile of the DiT and cross-attention blocks, used only while rendering (training keeps the plain
            # forwards). 14 % faster; mel differs by 0.12 % on average, the size of the TF32 difference.
            torch._dynamo.config.cache_size_limit = 64
            mods = list(self.model.m.dit.transformer_blocks) + list(self.model.m.xattn)
            self._compiled = [(m, m.forward, torch.compile(m.forward, dynamic=True)) for m in mods]

    @contextmanager
    def _fast(self):
        if self._compiled:
            for m, _plain, fast in self._compiled:
                m.forward = fast
        try:
            yield
        finally:
            if self._compiled:
                for m, plain, _fast in self._compiled:
                    m.forward = plain

    @contextmanager
    def _precision(self):
        """TF32 matmuls (if configured) only inside the generator; restored afterwards."""
        before = torch.backends.cuda.matmul.allow_tf32
        if self.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before

    # ---- placement (free the GPU for vLLM) -------------------------------------------------------------------------
    def to(self, device) -> None:
        for m in (self.model, self.ref, self.enc.model, self.dur, self.voc):
            if m is not None:
                m.to(device)
        if self.opt is not None:
            for st in self.opt.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(device)
        self.enc.device = device

    # ---- rendering ---------------------------------------------------------------------------------------------------
    def plan(self, text: str, description: str, lang: str) -> dict:
        """Characters, length (frames) and control map for one (text, description)."""
        lang = LANG[lang]
        ch = self.B.prep_text(text, lang)
        states, mask = self.enc.encode([description])
        pooled = self.enc.pooled(states, mask)
        sec, how = self.Dur.predict_seconds(self.dur, pooled, [{"n_chars": len(ch), "n_syll": self.Dur.syllables(text),
                                                                "lang": self.B.LANG[lang], "description": description}])[0]
        d = int(round(sec * self.B.FPS))
        d2 = int(min(max(d, len(ch) + 1), self.max_frames))
        m = self.maps.from_description(description, d2, self.ver, self.mopts)
        return {"ch": ch, "d": d2, "states": states, "mask": mask, "ctrl": torch.from_numpy(m), "how": how}

    @torch.no_grad()
    def render(self, jobs: list[dict], max_batch: int = 16, keep_mels: bool = False, on_ready=None,
               nfe: int | None = None) -> list[dict]:
        """jobs: {text, description, lang, seed}. -> per job {wav (24 kHz float32), plan, mel?}. Jobs sharing text and
        length are sampled together (up to max_batch). on_ready(job_index, wav) is called as soon as a batch is
        decoded, so the CPU stage runs while the GPU renders the next batch. nfe overrides the sampling steps."""
        plans = [self.plan(j["text"], j["description"], j["lang"]) for j in jobs]
        groups: dict[tuple, list[int]] = {}
        for i, (j, p) in enumerate(zip(jobs, plans)):
            groups.setdefault((j["text"], p["d"]), []).append(i)
        out: list[dict | None] = [None] * len(jobs)
        self.model.eval()
        for idx in groups.values():
            for s in range(0, len(idx), max_batch):
                part = idx[s:s + max_batch]
                P = [plans[i] for i in part]
                m = max(p["states"].shape[1] for p in P)
                states = torch.cat([torch.nn.functional.pad(p["states"], (0, 0, 0, m - p["states"].shape[1])) for p in P])
                mask = torch.cat([torch.nn.functional.pad(p["mask"], (0, m - p["mask"].shape[1]), value=False) for p in P])
                ctrl = torch.stack([p["ctrl"] for p in P])
                with self._precision(), self._fast():
                    mels = self.CS.sample(self.model, [p["ch"] for p in P], self.vmap, [p["d"] for p in P],
                                          states.float(), mask, ctrl, [int(jobs[i]["seed"]) for i in part],
                                          **dict(self.opts, **({"nfe": nfe} if nfe else {})))
                wavs = self.S.finish(self.voc, mels, {})
                for k, i in enumerate(part):
                    out[i] = {"wav": wavs[k], "plan": plans[i]}
                    if keep_mels:
                        out[i]["mel"] = mels[k].float().cpu()
                    if on_ready is not None:
                        on_ready(i, wavs[k])
        return out

    # ---- GROW-RL update ------------------------------------------------------------------------------------------------
    def grow_backward(self, groups: list[dict], beta: float, anchor_uncond: bool = True, crn: bool = False) -> dict:
        with self._precision():
            return self._grow_backward(groups, beta, anchor_uncond, crn)

    def _grow_backward(self, groups: list[dict], beta: float, anchor_uncond: bool, crn: bool = False) -> dict:
        """groups: {plan, mels: [G x (frames, 100)], w: (G,) advantage weights}. Accumulates gradients (no step).
        One group = one description's rollouts (same text, same length)."""
        S, dev = self.S, self.dev
        self.model.train()
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.eval()
        parts = {"flow_w": 0.0, "anchor_c": 0.0, "anchor_u": 0.0}
        n = max(1, len(groups))
        for g in groups:
            p = g["plan"]
            G = len(g["mels"])
            x1 = torch.stack([m.to(dev) for m in g["mels"]]).float()
            text = S.text_ids([p["ch"]] * G, self.vmap, dev)
            ds, dm = p["states"].expand(G, -1, -1).float(), p["mask"].expand(G, -1)
            C = p["ctrl"][None].expand(G, -1, -1).to(dev).float()
            f = torch.zeros(G, dtype=torch.bool, device=dev)
            tr = torch.ones(G, dtype=torch.bool, device=dev)
            if crn:        # common random numbers: one (x0, t) for the whole group, so the weight differences between its
                x0 = torch.randn_like(x1[:1]).expand_as(x1)     # rollouts are not drowned by the flow-matching draw
                t = torch.rand(1, device=dev).expand(G)
            else:
                x0 = torch.randn_like(x1)
                t = torch.rand(G, device=dev)
            phi = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
            wt = torch.tensor(np.asarray(g["w"]), device=dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pc = self.model(phi, text, t, None, ds, dm, f, f, ctrl=C, drop_ctrl=f).float()
                with torch.no_grad():
                    rc = self.ref(phi, text, t, None, ds, dm, f, f, ctrl=C, drop_ctrl=f).float()
            fl = (wt * ((pc - (x1 - x0)) ** 2).mean((1, 2))).mean()
            an = ((pc - rc) ** 2).mean()
            ((fl + beta * an) / n).backward()
            parts["flow_w"] += float(fl.detach()) / n
            parts["anchor_c"] += float(an.detach()) / n
            if anchor_uncond:
                du = f if self.opts["uncond_map"] else tr
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pu = self.model(phi, text, t, None, ds, dm, tr, tr, ctrl=C, drop_ctrl=du).float()
                    with torch.no_grad():
                        ru = self.ref(phi, text, t, None, ds, dm, tr, tr, ctrl=C, drop_ctrl=du).float()
                au = ((pu - ru) ** 2).mean()
                (beta * au / n).backward()
                parts["anchor_u"] += float(au.detach()) / n
        self.model.eval()
        return parts

    def flat_grad(self) -> np.ndarray:
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float()
                          for p in self.params]).cpu().numpy()

    def step(self, flat: np.ndarray | None, lr_scale: float = 1.0, max_grad_norm: float = 1.0) -> float:
        """Apply the summed gradient (already averaged over GPUs by the caller) and an AdamW step."""
        if flat is None:
            self.opt.zero_grad(set_to_none=True)
            return 0.0
        o = 0
        g = torch.from_numpy(flat).to(self.dev)
        for p in self.params:
            k = p.numel()
            p.grad = g[o:o + k].view_as(p).to(p.dtype).clone()
            o += k
        for grp, lr in zip(self.opt.param_groups, self.lrs):
            grp["lr"] = lr * lr_scale
        gn = float(torch.nn.utils.clip_grad_norm_(self.params, max_grad_norm))
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return gn

    def checksum(self) -> float:
        tot = 0.0
        for i, p in enumerate(self.params):
            tot += float(p.detach().double().sum()) * (1.0 + (i % 7) * 0.125) + float(p.detach().double().abs().sum())
        return tot

    def save(self, d: Path, extra: dict) -> None:
        """GROW-RL checkpoint format (LoRA merged): loads with f5ctrl.model.load_trained / infer.py --ckpt."""
        d.mkdir(parents=True, exist_ok=True)
        st = {"ctrl": {"inp": {k: v.detach().cpu() for k, v in self.model.inp.state_dict().items()},
                       "film": {k: v.detach().cpu() for k, v in self.model.film.state_dict().items()}},
              "desc_model": self.lora.merged_state(self.model.m)}
        torch.save(st, d / "ema.pt")
        src = json.loads((self.ckpt / "meta.json").read_text())
        (d / "meta.json").write_text(json.dumps({**src, "loop": extra}, indent=1, default=str), encoding="utf-8")
