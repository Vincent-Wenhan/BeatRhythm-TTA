# src/method/beatrhythmtta.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from copy import deepcopy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Adapter
from .utils import (
    forward,
    disable_dropout,
    bn_modules,
    bn_affine_params_only,
    set_bn_train_only,
    set_bn_eval_only,
    is_multilabel,
    as_2class_if_binary,
)


# ----------------- local helpers -----------------
def _get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    cur: nn.Module = model
    for part in name.split("."):
        if part.isdigit():
            cur = cur[int(part)]  # type: ignore[index]
        else:
            cur = getattr(cur, part)
    return cur


class OutputHook:
    """Capture OUTPUT of a module."""
    def __init__(self, module: nn.Module):
        self.out: Optional[torch.Tensor] = None
        self.h = module.register_forward_hook(self._fn)

    def _fn(self, module, inp, out):
        self.out = out

    def close(self):
        try:
            self.h.remove()
        except Exception:
            pass


def _augment_time_aligned(
    x: torch.Tensor,
    noise_std: float,
    gain_std: float,
    mask_ratio: float,
    mask_num: int,
) -> torch.Tensor:
    """
    Time-aligned aug: keep time index unchanged (r-peaks alignment preserved).
    x: (B,C,T)
    """
    B, C, T = x.shape
    y = x

    if gain_std > 0:
        g = torch.randn(B, 1, 1, device=x.device) * float(gain_std) + 1.0
        y = y * g
    if noise_std > 0:
        y = y + torch.randn_like(y) * float(noise_std)

    if mask_ratio > 0 and mask_num > 0:
        L = max(1, int(T * float(mask_ratio)))
        L = min(L, T)
        fill = y.mean(dim=2, keepdim=True)  # (B,C,1)
        # safe upper bound
        hi = max(1, T - L + 1)
        for _ in range(int(mask_num)):
            s = torch.randint(0, hi, (B,), device=x.device)
            y = y.clone()
            for i in range(B):
                ss = int(s[i].item())
                y[i, :, ss : ss + L] = fill[i]
    return y


def _map_rpeaks_sample_to_feat(r: torch.Tensor, T_in: int, T_feat: int) -> torch.Tensor:
    """
    Proportional mapping (robust to stride/pad).
    r: (K,)
    """
    if T_in <= 1 or T_feat <= 1:
        return torch.zeros_like(r)
    rf = torch.round(r.float() / float(T_in - 1) * float(T_feat - 1)).long()
    return rf.clamp(0, T_feat - 1)


def _pool_beats(feat: torch.Tensor, r_list_feat: List[torch.Tensor], w_feat: int) -> torch.Tensor:
    """
    feat: (B,D,Tf) -> (Nbeats, D), beat order: loop i then beats.
    """
    B, D, Tf = feat.shape
    outs: List[torch.Tensor] = []
    for i in range(B):
        rp = r_list_feat[i]
        if rp is None or rp.numel() == 0:
            continue
        rp = rp.long().clamp(0, Tf - 1)
        l = (rp - w_feat).clamp(0, Tf - 1)
        r = (rp + w_feat).clamp(0, Tf - 1)
        for j in range(rp.numel()):
            seg = feat[i, :, l[j] : r[j] + 1]  # (D,win)
            outs.append(seg.mean(dim=1))
    if len(outs) == 0:
        return feat.new_zeros((0, D))
    return torch.stack(outs, dim=0)


def _beat_sqi_from_raw(
    x: torch.Tensor,                 # (B,C,T)
    r_list: List[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fixed-parameter SQI gating (stable across batches).
    SAME beat order as _pool_beats: loop i then beats.
    Returns:
      beat_w: (Nbeats,) in [0,1]
      counts: (B,) number of beats per sample in the same order
    """
    # ratios
    pre_ratio    = 0.25
    post_ratio   = 0.45
    center_ratio = 0.10
    ma_ratio     = 0.80

    # sigmoid params
    alpha, a0 = 6.0, 0.35     # qrs_conc gate
    beta,  b0 = 2.0, 1.0      # sharp gate
    gamma, c0 = 6.0, 0.35     # bw_ratio gate (smaller better)

    B, C, T = x.shape
    ws: List[torch.Tensor] = []
    counts = torch.zeros((B,), device=x.device, dtype=torch.long)

    for i in range(B):
        r = r_list[i]
        if r is None or r.numel() < 1:
            counts[i] = 0
            continue

        r = r.long().clamp(0, T - 1)
        if r.numel() >= 2:
            rr = (r[1:] - r[:-1]).float()
            med_rr = rr.median()
        else:
            med_rr = x.new_tensor(200.0)

        med_rr = med_rr.clamp(min=10.0, max=float(T))
        pre  = int((pre_ratio * med_rr).item())
        post = int((post_ratio * med_rr).item())
        cen  = int((center_ratio * med_rr).item())

        k_eff = 0
        for rp in r:
            s = max(0, int(rp.item()) - pre)
            e = min(T, int(rp.item()) + post)
            seg = x[i, :, s:e]  # (C,L)

            # very short segment -> low quality
            if seg.numel() < 16:
                ws.append(x.new_zeros(()))
                k_eff += 1
                continue

            E = (seg ** 2).mean()

            cs = max(0, int(rp.item()) - cen - s)
            ce = min(e - s, int(rp.item()) + cen - s)
            center = seg[:, cs:ce] if ce > cs else seg
            Ec = (center ** 2).mean()
            qrs_conc = (Ec / (E + eps)).clamp(0, 10)

            L = int(seg.shape[-1])
            k = int(max(5, min(L, int(ma_ratio * med_rr.item()))))
            base = F.avg_pool1d(seg.unsqueeze(0), kernel_size=k, stride=1, padding=k // 2).squeeze(0)
            Eb = (base ** 2).mean()
            bw_ratio = (Eb / (E + eps)).clamp(0, 10)

            d = seg[:, 1:] - seg[:, :-1]
            absd = d.abs().reshape(-1)
            n = int(absd.numel())
            # kthvalue is 1-indexed
            kk = max(1, min(n, int(math.ceil(0.95 * n))))
            sharp = absd.kthvalue(kk).values / (seg.pow(2).mean().sqrt() + eps)

            sqi = (
                torch.sigmoid(alpha * (qrs_conc - a0))
                * torch.sigmoid(beta  * (sharp    - b0))
                * torch.sigmoid(gamma * (c0 - bw_ratio))
            )
            ws.append(sqi)
            k_eff += 1

        counts[i] = k_eff

    if len(ws) == 0:
        return x.new_zeros((0,)), counts
    beat_w = torch.stack(ws, dim=0).clamp(0.0, 1.0)
    return beat_w, counts


def _aggregate_sample_sqi_from_beats(
    beat_w: torch.Tensor,            # (Nbeats,)
    counts: torch.Tensor,            # (B,)
    mode: str = "mean",
) -> torch.Tensor:
    """
    Beat -> sample weight (B,)
    Assumes beat_w order matches _pool_beats: loop i then beats.
    """
    B = int(counts.numel())
    out: List[torch.Tensor] = []
    idx = 0
    for i in range(B):
        k = int(counts[i].item())
        if k <= 0:
            out.append(beat_w.new_tensor(0.0))
            continue
        wi = beat_w[idx : idx + k]
        idx += k
        if wi.numel() == 0:
            out.append(beat_w.new_tensor(0.0))
        else:
            out.append(wi.median() if mode == "median" else wi.mean())
    return torch.stack(out, dim=0)


def _cos_loss_vec(a: torch.Tensor, b: torch.Tensor, stopgrad: bool = True) -> torch.Tensor:
    """
    a,b: (N,D) -> (N,)
    """
    if stopgrad:
        b = b.detach()
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return 1.0 - (a * b).sum(dim=-1)


def _cos_loss(a: torch.Tensor, b: torch.Tensor, stopgrad: bool = True) -> torch.Tensor:
    return _cos_loss_vec(a, b, stopgrad=stopgrad).mean()


# ----------------- method -----------------
class BeatRhythmTTA(Adapter):
    """
    - weak/strong time-aligned views
    - hook mid-layer feature (default layer4) to do:
        global meanpool consistency + beat pooling consistency
    - SQI from raw ECG to weight beat loss (+ optional pseudo-label mask weight)
    - update BN affine only
    - EMA teacher generates pseudo labels and also used for output
    """
    requires_grad = True

    def __init__(self, model: nn.Module, cfg: Any, device: torch.device):
        super().__init__(model, cfg, device)
        self.model = model
        self.cfg = cfg
        self.device = device

        m = getattr(cfg, "method", cfg)

        self.lr = float(getattr(m, "lr", 1e-4))
        self.steps = int(getattr(m, "steps", 1))
        self.lambda_beat = float(getattr(m, "lambda_beat", 1.0))
        self.lambda_global = float(getattr(m, "lambda_global", 1.0))

        self.feat_layer = str(getattr(m, "feat_layer", "layer4"))
        self.w_feat = int(getattr(m, "w_feat", 2))
        self.stopgrad = bool(getattr(m, "stopgrad", True))

        # weak/strong aug (backward compatible)
        base_noise = float(getattr(m, "noise_std", 0.01))
        base_gain  = float(getattr(m, "gain_std", 0.10))
        base_mr    = float(getattr(m, "mask_ratio", 0.0))
        base_mn    = int(getattr(m, "mask_num", 1))

        self.w_noise = float(getattr(m, "w_noise_std", base_noise * 0.25))
        self.w_gain  = float(getattr(m, "w_gain_std",  base_gain  * 0.25))
        self.w_mr    = float(getattr(m, "w_mask_ratio", base_mr))
        self.w_mn    = int(getattr(m, "w_mask_num",     base_mn))

        self.s_noise = float(getattr(m, "s_noise_std", base_noise))
        self.s_gain  = float(getattr(m, "s_gain_std",  base_gain))
        self.s_mr    = float(getattr(m, "s_mask_ratio", base_mr))
        self.s_mn    = int(getattr(m, "s_mask_num",     base_mn))

        # pseudo label
        self.lambda_pl = float(getattr(m, "lambda_pl", 1.0))
        self.ema_m = float(getattr(m, "ema_m", 0.999))
        self.pos_th = float(getattr(m, "pos_th", 0.85))
        self.neg_th = float(getattr(m, "neg_th", 0.15))
        self.temp = float(getattr(m, "temp", 1.0))
        self.use_soft = bool(getattr(m, "use_soft", True))

        # SQI
        self.sqi_floor = float(getattr(m, "sqi_floor", 0.05))
        self.sqi_on = str(getattr(m, "sqi_on", "clean")).lower()  # "weak" | "clean"
        self.tau_q = float(getattr(m, "tau_q", 0.05))   # sample SQI gate threshold
        self.hard_sqi_gate = bool(getattr(m, "hard_sqi_gate", True))

        # task type
        self.multilabel = bool(is_multilabel(cfg))

        # batch cache (for r_peaks)
        self._batch: Optional[Dict[str, Any]] = None

        # feature hook (OUTPUT)
        layer = _get_module_by_name(self.model, self.feat_layer)
        self.hook = OutputHook(layer)

        # BN affine only
        self.bn_params = bn_affine_params_only(self.model)
        self.bn_init = [p.detach().clone() for p in self.bn_params]

        # BN uses batch stats (no running stats)
        for bn in bn_modules(self.model):
            bn.track_running_stats = False

        disable_dropout(self.model)
        set_bn_train_only(self.model)

        self.opt = torch.optim.Adam(self.bn_params, lr=self.lr)

        # EMA teacher
        self.teacher = deepcopy(self.model).to(self.device)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        for bn in bn_modules(self.teacher):
            bn.track_running_stats = False
        disable_dropout(self.teacher)
        set_bn_eval_only(self.teacher)

        self.teacher_init = deepcopy(self.teacher.state_dict())

    def close(self) -> None:
        self.hook.close()

    def set_batch(self, batch: Dict[str, Any]) -> None:
        self._batch = batch

    def reset(self) -> None:
        for p, t in zip(self.bn_params, self.bn_init):
            p.data.copy_(t)
        self.opt.zero_grad(set_to_none=True)

        self.teacher.load_state_dict(self.teacher_init, strict=True)
        set_bn_eval_only(self.teacher)

    def _get_feat(self) -> torch.Tensor:
        feat = self.hook.out
        if feat is None:
            raise RuntimeError(f"[PseudolabelSqiTTA] Hook got None at '{self.feat_layer}'. Check layer name.")
        if feat.ndim != 3:
            raise RuntimeError(f"[PseudolabelSqiTTA] Expected 3D feat (B,D,T). Got {tuple(feat.shape)}")

        fmt = str(getattr(getattr(self.cfg, "method", self.cfg), "feat_format", "BDT")).upper()
        if fmt == "BDT":
            return feat.contiguous()
        if fmt == "BTD":
            return feat.permute(0, 2, 1).contiguous()
        raise RuntimeError(f"[PseudolabelSqiTTA] Unknown feat_format={fmt}, use 'BDT' or 'BTD'.")

    def _parse_rpeaks(self, B: int) -> Optional[List[torch.Tensor]]:
        if self._batch is None or ("r_peaks" not in self._batch) or (self._batch["r_peaks"] is None):
            return None

        rp = self._batch["r_peaks"]
        out: List[torch.Tensor] = []

        if isinstance(rp, torch.Tensor):
            # (B,K) with -1 padding
            if rp.ndim != 2 or rp.shape[0] != B:
                return None
            for i in range(B):
                ri = rp[i]
                ri = ri[ri >= 0].detach().to(self.device).long()
                out.append(ri)
            return out

        if isinstance(rp, list):
            if len(rp) != B:
                return None
            for i in range(B):
                ri = rp[i]
                if ri is None:
                    out.append(torch.empty(0, device=self.device, dtype=torch.long))
                elif isinstance(ri, torch.Tensor):
                    out.append(ri.detach().to(self.device).long())
                else:
                    out.append(torch.tensor(ri, device=self.device, dtype=torch.long))
            return out

        return None

    @torch.no_grad()
    def _ema_update_teacher(self) -> None:
        m = float(self.ema_m)
        for p_t, p_s in zip(self.teacher.parameters(), self.model.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=(1.0 - m))

    def _pseudo_loss(
        self,
        logits_s: torch.Tensor,
        logits_t: torch.Tensor,
        sample_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        multilabel: sigmoid BCE with pos/neg mask (pos_th/neg_th)
        single-label: KL(student || teacher) with confidence mask (pos_th)
        """
        if self.multilabel:
            p = torch.sigmoid(logits_t / max(self.temp, 1e-6))
            mask = ((p > self.pos_th) | (p < self.neg_th)).float()
            if sample_w is not None:
                mask = mask * sample_w.unsqueeze(1).float()

            tgt = p.detach() if self.use_soft else (p > 0.5).float().detach()
            bce = F.binary_cross_entropy_with_logits(logits_s, tgt, reduction="none")
            den = mask.sum().clamp_min(1e-6)
            return (bce * mask).sum() / den

        # single-label (incl. binary logits)
        lt = as_2class_if_binary(logits_t)
        ls = as_2class_if_binary(logits_s)

        pt = torch.softmax(lt / max(self.temp, 1e-6), dim=1).detach()
        pmax = pt.max(dim=1).values
        mask = (pmax > self.pos_th).float()
        if sample_w is not None:
            mask = mask * sample_w.float()

        # KL per-sample: sum_c pt * (log pt - log ps)
        logps = torch.log_softmax(ls, dim=1)
        kl = (pt * (torch.log(pt.clamp_min(1e-6)) - logps)).sum(dim=1)  # (B,)
        den = mask.sum().clamp_min(1e-6)
        return (kl * mask).sum() / den

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        disable_dropout(self.model)

        if not self.adapt:
            set_bn_eval_only(self.model)
            with torch.no_grad():
                return forward(self.model, x)

        # safer: only BN in train
        set_bn_train_only(self.model)

        logits_out: Optional[torch.Tensor] = None
        B, _, T_in = x.shape

        for _ in range(self.steps):
            x_w = _augment_time_aligned(x, self.w_noise, self.w_gain, self.w_mr, self.w_mn)
            x_s = _augment_time_aligned(x, self.s_noise, self.s_gain, self.s_mr, self.s_mn)

            # teacher pseudo (on weak)
            logits_t: Optional[torch.Tensor] = None
            if self.lambda_pl > 0:
                with torch.no_grad():
                    disable_dropout(self.teacher)
                    set_bn_eval_only(self.teacher)
                    logits_t = forward(self.teacher, x_w)

            # student forward (weak)
            logits_w = forward(self.model, x_w)
            feat_w = self._get_feat()  # (B,D,Tf)

            # student forward (strong)
            logits_s = forward(self.model, x_s)
            feat_s = self._get_feat()

            # global consistency
            g1 = feat_w.mean(dim=2)
            g2 = feat_s.mean(dim=2)
            loss_global = _cos_loss(g1, g2, stopgrad=self.stopgrad)

            # beat consistency + sample_w
            loss_beat = torch.zeros((), device=x.device)
            sample_w: Optional[torch.Tensor] = None

            r_list = self._parse_rpeaks(B=B)
            if r_list is not None:
                x_sqi = x.detach() if self.sqi_on == "clean" else x_w.detach()
                beat_w, counts = _beat_sqi_from_raw(x_sqi, r_list)
                sample_w = _aggregate_sample_sqi_from_beats(beat_w, counts, mode="mean")  # (B,)
                gate_q = (sample_w >= self.tau_q).float()  # (B,)

                Tf = int(feat_w.shape[-1])
                r_feat = [_map_rpeaks_sample_to_feat(ri, T_in, Tf) for ri in r_list]

                b1 = _pool_beats(feat_w, r_feat, self.w_feat)
                b2 = _pool_beats(feat_s, r_feat, self.w_feat)

                if b1.numel() > 0 and b2.numel() > 0 and b1.shape[0] == b2.shape[0]:
                    l_vec = _cos_loss_vec(b1, b2, stopgrad=self.stopgrad)  # (Nb,)
                    if beat_w.numel() == l_vec.numel():
                        w = beat_w.clamp_min(self.sqi_floor)
                        loss_beat = (w * l_vec).sum() / (w.sum() + 1e-6)
                    else:
                        loss_beat = l_vec.mean()

            # pseudo-label loss (teacher weak -> student strong)
            loss_pl = torch.zeros((), device=x.device)
            if self.lambda_pl > 0 and logits_t is not None:
                if sample_w is None:
                    loss_pl = self._pseudo_loss(logits_s, logits_t, sample_w=None)
                else:
                    if self.hard_sqi_gate:
                        sw = gate_q
                    else:
                        sw = sample_w.float()
                    loss_pl = self._pseudo_loss(logits_s, logits_t, sample_w=sw)

            loss = loss_pl + self.lambda_beat * loss_beat + self.lambda_global * loss_global

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()

            if self.lambda_pl > 0:
                self._ema_update_teacher()

            with torch.no_grad():
                disable_dropout(self.teacher)
                set_bn_eval_only(self.teacher)
                logits_out = forward(self.teacher, x)

        assert logits_out is not None
        return logits_out
