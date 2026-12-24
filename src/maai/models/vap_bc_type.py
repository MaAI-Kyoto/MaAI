from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import VapConfig
from .vap_v3 import VapV3
from ..encoder import build_audio_encoder
from ..modules import GPT, GPTStereo
from ..objective import ObjectiveVAP


class _BCTypeInterpretMixin:
    """Shared semantic cluster interpretation helpers for v2 and v3 ``bc_type`` models."""

    num_clusters: int
    bc_type_meta: Optional[Dict[str, Any]]

    def get_cluster_profiles(self) -> List[Dict[str, Any]]:
        """Return the list of all cluster semantic profiles bundled with the model."""
        if self.bc_type_meta and isinstance(self.bc_type_meta.get("clusters"), list):
            return list(self.bc_type_meta["clusters"])
        return [
            {
                "id": i,
                "id_1based": i + 1,
                "code": f"C{i + 1}",
                "label_ja": f"C{i + 1}",
                "label_en": f"C{i + 1}",
                "short_name_ja": f"C{i + 1}",
                "short_name_en": f"C{i + 1}",
                "pragmatic_role_ja": "",
                "pragmatic_role_en": "",
                "description_ja": "",
                "description_en": "",
                "prosody_summary": "",
                "top_words": [],
            }
            for i in range(self.num_clusters)
        ]

    def describe_cluster(self, cluster_id: int) -> Dict[str, Any]:
        """Return the semantic & prosodic interpretation dict for ``cluster_id`` (0-based)."""
        profiles = self.get_cluster_profiles()
        idx = int(cluster_id)
        if 0 <= idx < len(profiles):
            return dict(profiles[idx])
        raise ValueError(f"cluster_id must be in [0, {len(profiles) - 1}], got {cluster_id}")

    def cluster_labels(self, lang: str = "ja", short: bool = False) -> List[str]:
        """Return human-readable cluster labels in cluster index order ``0..K-1``."""
        key = ("short_name_" if short else "label_") + ("en" if lang == "en" else "ja")
        return [str(p.get(key, p.get("code", f"C{i + 1}"))) for i, p in enumerate(self.get_cluster_profiles())]

    def interpret(
        self,
        result: Dict[str, Any],
        *,
        top_k: int = 3,
        timing_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Convert a frame result dict into a human- and LLM-interpretable summary.

        Args:
            result: A frame output dict containing ``p_bc`` and ``p_bc_type``
                (e.g. from ``Maai.get_result()`` or ``MaaiBatch.to_frames()``).
            top_k: Number of top candidate clusters to include.
            timing_threshold: Threshold on ``p_bc`` for ``should_backchannel``.

        Returns:
            dict: Semantic interpretation including ``should_backchannel``,
            ``p_bc``, ``predicted_id``, ``predicted_code``, ``label_ja``,
            ``label_en``, ``pragmatic_role_ja``, ``description_ja``,
            ``prosody_summary``, ``top_words``, ``probability``,
            ``joint_probability``, and ``top_k``.
        """
        p_bc = float(result.get("p_bc", 0.0))
        p_bc_detect = float(result.get("p_bc_detect", 0.0))
        probs = [float(v) for v in result["p_bc_type"]]
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        best_id = int(order[0])
        best_prof = self.describe_cluster(best_id)
        best_prob = probs[best_id]

        k = max(1, min(int(top_k), len(order)))
        top_candidates = []
        for cid in order[:k]:
            prof = self.describe_cluster(cid)
            prob = probs[cid]
            top_candidates.append(
                {
                    "id": cid,
                    "id_1based": cid + 1,
                    "code": prof.get("code", f"C{cid + 1}"),
                    "probability": prob,
                    "joint_probability": p_bc * prob,
                    "label_ja": prof.get("label_ja", f"C{cid + 1}"),
                    "label_en": prof.get("label_en", f"C{cid + 1}"),
                    "short_name_ja": prof.get("short_name_ja", f"C{cid + 1}"),
                    "short_name_en": prof.get("short_name_en", f"C{cid + 1}"),
                    "pragmatic_role_ja": prof.get("pragmatic_role_ja", ""),
                    "pragmatic_role_en": prof.get("pragmatic_role_en", ""),
                    "top_words": [w["word"] for w in prof.get("top_words", [])[:4]],
                }
            )

        return {
            "should_backchannel": p_bc >= float(timing_threshold),
            "p_bc": p_bc,
            "p_bc_detect": p_bc_detect,
            "predicted_id": best_id,
            "predicted_id_1based": best_id + 1,
            "predicted_code": best_prof.get("code", f"C{best_id + 1}"),
            "probability": best_prob,
            "joint_probability": p_bc * best_prob,
            "label_ja": best_prof.get("label_ja", f"C{best_id + 1}"),
            "label_en": best_prof.get("label_en", f"C{best_id + 1}"),
            "short_name_ja": best_prof.get("short_name_ja", f"C{best_id + 1}"),
            "short_name_en": best_prof.get("short_name_en", f"C{best_id + 1}"),
            "pragmatic_role_ja": best_prof.get("pragmatic_role_ja", ""),
            "pragmatic_role_en": best_prof.get("pragmatic_role_en", ""),
            "description_ja": best_prof.get("description_ja", ""),
            "description_en": best_prof.get("description_en", ""),
            "prosody_summary": best_prof.get("prosody_summary", ""),
            "top_words": [w["word"] for w in best_prof.get("top_words", [])[:5]],
            "top_k": top_candidates,
        }


class VapGPT_bc_type(_BCTypeInterpretMixin, nn.Module):
    """Voice Activity Projection with Latent Backchannel Type Prediction (VAP-BC-Type).

    Predicts both backchannel timing (0.5 s ahead) and an interpretable latent
    backchannel type distribution (surface form + speaker-normalized prosody),
    together with a continuous L2-normalized latent backchannel embedding.

    Built for the pretrained (non-finetuned) Mimi 12.5 Hz encoder. Like
    :class:`~maai.models.vap_nod_para.VapGPT_nod_para`, this model projects raw
    encoder features (``LayerNorm -> Linear -> GELU``) inside :meth:`forward`
    and :meth:`forward_batch` so :class:`~maai.model.Maai`,
    :class:`~maai.model.MaaiMultiple`, and :class:`~maai.batch.MaaiBatch`
    share identical feature preprocessing.
    """

    projects_encoder_features_in_forward: bool = True

    def __init__(self, conf: Optional[VapConfig] = None):
        super().__init__()
        if conf is None:
            conf = VapConfig()
        self.conf = conf
        self.sample_rate = conf.sample_rate
        self.frame_hz = conf.frame_hz

        self.num_clusters: int = int(getattr(conf, "bc_type_num_clusters", 8))
        self.bc_head_hidden: int = int(getattr(conf, "bc_type_head_hidden", 256))
        self.emb_dim: int = int(getattr(conf, "bc_type_emb_dim", 48))
        self.input_norm: int = int(getattr(conf, "bc_type_input_norm", 1))
        self.input_dropout: float = float(getattr(conf, "bc_type_input_dropout", 0.1))
        self.dual_stream_bc_head: int = int(getattr(conf, "bc_type_dual_stream_head", 1))

        # Raw encoder feature projection (default Mimi 512d -> conf.dim).
        enc_dim = 512 if conf.encoder_type == "mimi" else 256
        self.encoder_input_dim: int = enc_dim
        self.input_ln: Optional[nn.LayerNorm] = (
            nn.LayerNorm(enc_dim) if self.input_norm == 1 else None
        )
        self.input_drop: Optional[nn.Dropout] = (
            nn.Dropout(self.input_dropout) if self.input_dropout > 0.0 else None
        )
        self.decrease_dimension: nn.Linear = nn.Linear(enc_dim, conf.dim)

        # Single-channel and cross-channel causal Transformers
        self.ar_channel = GPT(
            dim=conf.dim,
            dff_k=3,
            num_layers=conf.channel_layers,
            num_heads=conf.num_heads,
            dropout=conf.dropout,
            context_limit=conf.context_limit,
        )
        self.ar = GPTStereo(
            dim=conf.dim,
            dff_k=3,
            num_layers=conf.cross_layers,
            num_heads=conf.num_heads,
            dropout=conf.dropout,
            context_limit=conf.context_limit,
        )

        self.objective = ObjectiveVAP(bin_times=conf.bin_times, frame_hz=conf.frame_hz)

        # Standard auxiliary & backchannel timing heads
        self.va_classifier = nn.Linear(conf.dim, 1)
        self.vap_head = nn.Linear(conf.dim, self.objective.n_classes)
        self.bc_head = nn.Linear(conf.dim, 1)
        self.bc_detect_head = nn.Linear(conf.dim, 1)

        # Latent backchannel cluster head: P(Cluster k | BC_t)
        bc_in_dim = conf.dim * 3 if self.dual_stream_bc_head == 1 else conf.dim
        if self.bc_head_hidden > 0:
            self.bc_cluster_head: nn.Module = nn.Sequential(
                nn.LayerNorm(bc_in_dim),
                nn.Linear(bc_in_dim, self.bc_head_hidden),
                nn.GELU(),
                nn.Dropout(conf.dropout),
                nn.Linear(self.bc_head_hidden, self.num_clusters),
            )
        else:
            self.bc_cluster_head = nn.Linear(bc_in_dim, self.num_clusters)

        # Continuous latent backchannel embedding head (unit-norm vector)
        self.bc_emb_head: Optional[nn.Module] = None
        if self.emb_dim > 0:
            h = self.bc_head_hidden if self.bc_head_hidden > 0 else conf.dim
            self.bc_emb_head = nn.Sequential(
                nn.LayerNorm(bc_in_dim),
                nn.Linear(bc_in_dim, h),
                nn.GELU(),
                nn.Dropout(conf.dropout),
                nn.Linear(h, self.emb_dim),
            )

        # Populated automatically from checkpoint bundle (.pt) when loaded
        self.bc_type_meta: Optional[Dict[str, Any]] = None
        self.bc_encoder_params: Optional[Dict[str, Any]] = None

    def load_encoder(self, cpc_model):
        """Load and build the audio encoders for both speakers."""
        self.encoder1 = build_audio_encoder(self.conf, cpc_model=cpc_model)
        self.encoder1 = self.encoder1.eval()
        self.encoder2 = build_audio_encoder(self.conf, cpc_model=cpc_model)
        self.encoder2 = self.encoder2.eval()

        encoder_dim = int(getattr(self.encoder1, "output_dim", self.encoder_input_dim))
        if encoder_dim != self.encoder_input_dim:
            self.encoder_input_dim = encoder_dim
            self.input_ln = nn.LayerNorm(encoder_dim) if self.input_norm == 1 else None
            self.decrease_dimension = nn.Linear(encoder_dim, self.conf.dim)

        if self.conf.freeze_encoder == 1:
            print("freeze encoder")
            self.encoder1.freeze()
            self.encoder2.freeze()

    @property
    def horizon_time(self) -> float:
        return self.objective.horizon_time

    def _project_input(self, x: Tensor) -> Tensor:
        if self.input_ln is not None:
            x = F.gelu(self.decrease_dimension(self.input_ln(x)))
        else:
            x = F.relu(self.decrease_dimension(x))
        if self.input_drop is not None:
            x = self.input_drop(x)
        return x

    def encode_audio(self, audio1: Tensor, audio2: Tensor) -> Tuple[Tensor, Tensor]:
        """Encode raw audio inputs into raw encoder features (swapped channel order).

        Note: Channel swap matches ``VapGPT_bc``:
          - ``audio1`` = User (speaker eliciting the backchannel) -> model channel 2
          - ``audio2`` = System (listener producing the backchannel) -> model channel 1
        """
        x1 = self.encoder1(audio2)  # Listener (System)
        x2 = self.encoder2(audio1)  # Speaker (User)
        return x1, x2

    def _compute_heads(self, out: Dict[str, Tensor]) -> Dict[str, Tensor]:
        x = out["x"]
        if self.dual_stream_bc_head == 1:
            bc_feat = torch.cat([x, out["x1"], out["x2"]], dim=-1)
        else:
            bc_feat = x

        p_bc = self.bc_head(x).sigmoid().squeeze(-1)
        p_bc_detect = self.bc_detect_head(x).sigmoid().squeeze(-1)
        p_bc_type = self.bc_cluster_head(bc_feat).softmax(dim=-1)
        bc_type_id = torch.argmax(p_bc_type, dim=-1)

        res = {
            "p_bc": p_bc,
            "p_bc_detect": p_bc_detect,
            "p_bc_type": p_bc_type,
            "bc_type_id": bc_type_id,
        }
        if self.bc_emb_head is not None:
            res["bc_emb"] = F.normalize(self.bc_emb_head(bc_feat), p=2, dim=-1)
        return res

    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        cache: Optional[dict] = None,
        return_all_frames: bool = False,
    ) -> Tuple[dict | List[dict], dict]:
        """Streaming causal forward pass with optional KV cache.

        Args:
            x1: Raw encoder features for listener channel ``(B, T, enc_dim)``.
            x2: Raw encoder features for speaker channel ``(B, T, enc_dim)``.
            cache: Past KV cache dictionary or ``None``.
            return_all_frames: Return a list of per-frame dicts if ``True``.
        """
        if cache is None:
            cache = {}

        h1 = self._project_input(x1)
        h2 = self._project_input(x2)

        o1 = self.ar_channel(h1, past_kv=cache.get("ar1"))
        o2 = self.ar_channel(h2, past_kv=cache.get("ar2"))
        out = self.ar(
            o1["x"],
            o2["x"],
            past_kv1=cache.get("cross1"),
            past_kv2=cache.get("cross2"),
            past_kv1_c=cache.get("cross1_c"),
            past_kv2_c=cache.get("cross2_c"),
        )

        new_cache = {
            "ar1": (o1["past_k"], o1["past_v"]),
            "ar2": (o2["past_k"], o2["past_v"]),
            "cross1": (out["past_k1"], out["past_v1"]),
            "cross2": (out["past_k2"], out["past_v2"]),
            "cross1_c": (out["past_k1_c"], out["past_v1_c"]),
            "cross2_c": (out["past_k2_c"], out["past_v2_c"]),
        }

        heads = self._compute_heads(out)
        p_bc_all = heads["p_bc"].to("cpu").tolist()[0]
        p_bc_det_all = heads["p_bc_detect"].to("cpu").tolist()[0]
        p_bc_type_all = heads["p_bc_type"].to("cpu").tolist()[0]
        bc_type_id_all = heads["bc_type_id"].to("cpu").tolist()[0]
        bc_emb_all = heads["bc_emb"].to("cpu").tolist()[0] if "bc_emb" in heads else None

        frames: List[dict] = []
        for t in range(x1.shape[1]):
            frame: Dict[str, Any] = {
                "p_bc": float(p_bc_all[t]),
                "p_bc_detect": float(p_bc_det_all[t]),
                "p_bc_type": [float(v) for v in p_bc_type_all[t]],
                "bc_type_id": int(bc_type_id_all[t]),
            }
            if bc_emb_all is not None:
                frame["bc_emb"] = [float(v) for v in bc_emb_all[t]]
            frames.append(frame)

        ret = frames if return_all_frames else frames[-1]
        return ret, new_cache

    def forward_batch(self, x1: Tensor, x2: Tensor) -> Dict[str, Tensor]:
        """Full-sequence forward without a KV cache (offline batch inference)."""
        h1 = self._project_input(x1)
        h2 = self._project_input(x2)
        o1 = self.ar_channel(h1)
        o2 = self.ar_channel(h2)
        out = self.ar(o1["x"], o2["x"])
        return self._compute_heads(out)


class VapBCTypeV3(_BCTypeInterpretMixin, VapV3):
    """MaAI v3 Latent Backchannel Timing & Type Prediction model.

    Extends :class:`~maai.models.vap_v3.VapV3` (supporting ``small`` CPC12,
    ``medium`` Mimi all-9-layers, and ``medium+`` Mimi all-9-layers + Nemotron
    Streaming ASR encoders at 12.5 Hz with a 30 s CrossNorm stereo trunk) with
    the backchannel timing, latent cluster distribution, and continuous latent
    embedding heads of :class:`VapGPT_bc_type`.

    Channel order matches :class:`VapGPT_bc_type` and :class:`VapGPT_bc`:
      - ``audio1`` = User (speaker eliciting the backchannel) -> model channel 2
      - ``audio2`` = System (listener producing the backchannel) -> model channel 1
    """

    def __init__(self, config: dict, assets: Optional[dict] = None, runtime: Optional[dict] = None):
        super().__init__(config, assets, runtime)
        dim = int(self.config["dim"])
        bc_cfg = dict(self.config.get("bc_type") or {})

        self.num_clusters: int = int(bc_cfg.get("num_clusters", 8))
        self.bc_head_hidden: int = int(bc_cfg.get("bc_head_hidden", 256))
        self.emb_dim: int = int(bc_cfg.get("emb_dim", 48))
        self.dual_stream_bc_head: int = int(bc_cfg.get("dual_stream_bc_head", 1))
        head_dropout = float(bc_cfg.get("dropout", 0.0))

        self.bc_head = nn.Linear(dim, 1)
        self.bc_detect_head = nn.Linear(dim, 1)

        bc_in_dim = dim * 3 if self.dual_stream_bc_head == 1 else dim
        if self.bc_head_hidden > 0:
            self.bc_cluster_head: nn.Module = nn.Sequential(
                nn.LayerNorm(bc_in_dim),
                nn.Linear(bc_in_dim, self.bc_head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(self.bc_head_hidden, self.num_clusters),
            )
        else:
            self.bc_cluster_head = nn.Linear(bc_in_dim, self.num_clusters)

        self.bc_emb_head: Optional[nn.Module] = None
        if self.emb_dim > 0:
            h = self.bc_head_hidden if self.bc_head_hidden > 0 else dim
            self.bc_emb_head = nn.Sequential(
                nn.LayerNorm(bc_in_dim),
                nn.Linear(bc_in_dim, h),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(h, self.emb_dim),
            )

        self.bc_type_meta: Optional[Dict[str, Any]] = None
        self.bc_encoder_params: Optional[Dict[str, Any]] = None

    def encode_audio(self, audio1: Tensor, audio2: Tensor) -> Tuple[Tensor, Tensor]:
        """Encode audio with channel swap matching ``VapGPT_bc_type`` (audio2=listener -> x1, audio1=user -> x2)."""
        return super().encode_audio(audio2, audio1)

    @torch.no_grad()
    def process_batch(self, w1: Tensor, w2: Tensor, logits: bool = False) -> dict:
        """Whole-recording batch pass with channel swap matching :meth:`encode_audio`."""
        return super().process_batch(w2, w1, logits=logits)

    def _compute_heads(self, out: Dict[str, Tensor]) -> Dict[str, Tensor]:
        x = out["x"]
        if self.dual_stream_bc_head == 1:
            bc_feat = torch.cat([x, out["x1"], out["x2"]], dim=-1)
        else:
            bc_feat = x

        p_bc = self.bc_head(x).sigmoid().squeeze(-1)
        p_bc_detect = self.bc_detect_head(x).sigmoid().squeeze(-1)
        p_bc_type = self.bc_cluster_head(bc_feat).softmax(dim=-1)
        bc_type_id = torch.argmax(p_bc_type, dim=-1)

        res: Dict[str, Tensor] = {
            "p_bc": p_bc,
            "p_bc_detect": p_bc_detect,
            "p_bc_type": p_bc_type,
            "bc_type_id": bc_type_id,
        }
        if self.bc_emb_head is not None:
            res["bc_emb"] = F.normalize(self.bc_emb_head(bc_feat), p=2, dim=-1)
        return res

    def _outputs(self, out: dict) -> dict:
        return self._compute_heads(out)

    def _batch_outputs(self, out: dict, logits: bool = False) -> dict:
        return self._compute_heads(out)

    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        cache: Optional[dict] = None,
        return_all_frames: bool = False,
    ) -> Tuple[dict | List[dict], dict]:
        out, new_cache = self._trunk(x1, x2, cache or {})
        heads = self._compute_heads(out)

        p_bc_all = heads["p_bc"].to("cpu").tolist()[0]
        p_bc_det_all = heads["p_bc_detect"].to("cpu").tolist()[0]
        p_bc_type_all = heads["p_bc_type"].to("cpu").tolist()[0]
        bc_type_id_all = heads["bc_type_id"].to("cpu").tolist()[0]
        bc_emb_all = heads["bc_emb"].to("cpu").tolist()[0] if "bc_emb" in heads else None

        frames: List[dict] = []
        for t in range(x1.shape[1]):
            frame: Dict[str, Any] = {
                "p_bc": float(p_bc_all[t]),
                "p_bc_detect": float(p_bc_det_all[t]),
                "p_bc_type": [float(v) for v in p_bc_type_all[t]],
                "bc_type_id": int(bc_type_id_all[t]),
            }
            if bc_emb_all is not None:
                frame["bc_emb"] = [float(v) for v in bc_emb_all[t]]
            frames.append(frame)

        return (frames if return_all_frames else frames[-1]), new_cache
