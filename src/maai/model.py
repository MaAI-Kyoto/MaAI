import torch
import torch.nn as nn
import time
import numpy as np
import threading
import queue
import copy
import os

from .input import Base, Zero
from .util import resolve_and_load_model, resolve_encoder_type, mono_variant, MONO_CAPABLE_MODES
from .models.vap import VapGPT
from .models.vap_mono import VapGPT_mono
from .models.vad import VadGPT, VadGPT_mono
from .models.bc_det import BcDetGPT, BcDetGPT_mono
from .models.vap_bc import VapGPT_bc
from .models.vap_bc_2type import VapGPT_bc_2type
from .models.vap_bc_type import VapGPT_bc_type
from .models.vap_nod import VapGPT_nod
from .models.vap_nod_timing import VapGPT_nod_timing
from .models.vap_nod_para import VapGPT_nod_para
from .models.config import VapConfig
from .models.vap_v3 import FRAME_HZ as V3_FRAME_HZ, is_v3_checkpoint, load_v3, v3_checkpoint_mode
# from .models.vap_prompt import VapGPT_prompt

# Deprecated mode names -> (unified mode, forced mc value or None, single-channel only).
DEPRECATED_MODE_ALIASES = {
    "vap_mc": ("vap", True, False),
    "vap_mono": ("vap", False, True),
    "vap_mc_mono": ("vap", True, True),
    "vad_mono": ("vad", None, True),
    "bc_det_mono": ("bc_det", None, True),
}

# Model class for each checkpoint variant.
MODEL_CLASSES = {
    "vap": VapGPT,
    "vap_mc": VapGPT,
    "vap_mono": VapGPT_mono,
    "vap_mc_mono": VapGPT_mono,
    "vad": VadGPT,
    "vad_mono": VadGPT_mono,
    "bc_det": BcDetGPT,
    "bc_det_mono": BcDetGPT_mono,
    "bc": VapGPT_bc,
    "bc_2type": VapGPT_bc_2type,
    "bc_type": VapGPT_bc_type,
    "nod": VapGPT_nod,
    "nod_timing": VapGPT_nod_timing,
    "nod_para": VapGPT_nod_para,
}


def _load_vap_model(
    conf: VapConfig,
    mode: str,
    lang: str,
    *,
    mono: bool,
    mc: bool,
    frame_rate: float,
    context_len_sec: float,
    device: str,
    cpc_model: str,
    model_type: str,
    local_model=None,
    cache_dir: str = None,
    force_download: bool = False,
):
    """Build the model for ``mode`` and load its pretrained (or local) weights.

    Shared by :class:`Maai` and :class:`maai.batch.MaaiBatch`. ``conf`` must
    already carry the frame rate, context limit and encoder settings.

    Returns:
        tuple: (model on ``device`` in eval mode, checkpoint variant name such
        as ``'vap_mc'`` or ``'vap_mc_mono'``).
    """
    # v3 checkpoint (format "maai_v3", "maai_v3_teacher", or "maai_v3_bc_type"):
    # the file carries its own architecture, encoder weights, frame rate (12.5 Hz) and attention window.
    if isinstance(local_model, dict) and is_v3_checkpoint(local_model):
        ckpt_mode = v3_checkpoint_mode(local_model)
        if mode != ckpt_mode:
            raise ValueError(
                f"v3 checkpoint format '{local_model.get('format')}' is for mode='{ckpt_mode}', got mode='{mode}'."
            )
        if mono:
            raise ValueError("v3 checkpoints are two-channel models; audio_ch2 is required.")
        print("Loading v3 model:", local_model.get("name", "(unnamed)"))
        vap = load_v3(local_model, device, cpc_model=cpc_model, conf=conf)
        return vap, f"{ckpt_mode}_v3"

    # Resolve the checkpoint variant (mc / mono) first, since it decides
    # which model class to build.
    nod_param_stats_from_file = None
    nod_count_thresholds_from_file = None
    bc_type_meta_from_file = None
    bc_encoder_params_from_file = None
    model_config_from_file = None
    if local_model is None:
        variant, sd = resolve_and_load_model(
            mode,
            mc,
            mono,
            frame_rate,
            context_len_sec,
            lang,
            device,
            cache_dir,
            force_download,
            model_type=model_type,
        )
        if isinstance(sd, dict) and "state_dict" in sd:
            nod_param_stats_from_file = sd.get("nod_param_stats")
            nod_count_thresholds_from_file = sd.get("nod_count_thresholds") or sd.get(
                "nod_repetitions_thresholds"
            )
            bc_type_meta_from_file = sd.get("bc_type_meta")
            bc_encoder_params_from_file = sd.get("bc_encoder_params")
            model_config_from_file = sd.get("model_config")
            merged_sd = {}
            merged_sd.update(sd.get("encoder_state_dict") or {})
            merged_sd.update(sd["state_dict"])
            sd = merged_sd
    else:
        # mc and non-mc checkpoints share the architecture, so only the
        # channel count matters for a local file.
        variant = mono_variant(mode) if mono else mode
        print("Loading model from local file:", local_model)
        raw = torch.load(local_model, map_location="cpu")
        if isinstance(raw, dict):
            nod_param_stats_from_file = raw.get("nod_param_stats")
            nod_count_thresholds_from_file = raw.get(
                "nod_count_thresholds"
            ) or raw.get("nod_repetitions_thresholds")
            bc_type_meta_from_file = raw.get("bc_type_meta")
            bc_encoder_params_from_file = raw.get("bc_encoder_params")
            model_config_from_file = raw.get("model_config")
            if "state_dict" in raw:
                merged_sd = {}
                merged_sd.update(raw.get("encoder_state_dict") or {})
                merged_sd.update(raw["state_dict"])
                sd = merged_sd
            else:
                sd = raw
        else:
            sd = raw

    if variant == "nod_para":
        conf.dropout = 0.2

    if variant == "bc_type" and isinstance(model_config_from_file, dict):
        for _src, _dst in (
            ("dim", "dim"),
            ("channel_layers", "channel_layers"),
            ("cross_layers", "cross_layers"),
            ("num_heads", "num_heads"),
            ("dropout", "dropout"),
            ("num_clusters", "bc_type_num_clusters"),
            ("bc_head_hidden", "bc_type_head_hidden"),
            ("emb_dim", "bc_type_emb_dim"),
            ("input_norm", "bc_type_input_norm"),
            ("input_dropout", "bc_type_input_dropout"),
            ("dual_stream_bc_head", "bc_type_dual_stream_head"),
        ):
            if _src in model_config_from_file:
                setattr(conf, _dst, model_config_from_file[_src])

    if variant == "vap_prompt":
        from .models.vap_prompt import VapGPT_prompt
        vap = VapGPT_prompt(conf)
    elif variant in MODEL_CLASSES:
        vap = MODEL_CLASSES[variant](conf)
    else:
        raise ValueError(f"Invalid mode: {mode}. Supported modes are: {list(MODEL_CLASSES) + ['vap_prompt']}")

    # Store the initial state of the model to check for unchanged parameters
    initial_state_dict = {name: param.clone() for name, param in vap.named_parameters()}

    if hasattr(vap, "conf"):
        setattr(vap.conf, "runtime_device", device)
    vap.load_encoder(cpc_model=cpc_model)
    if mode == "nod_para" and isinstance(sd, dict):
        remapped_sd: dict = {}
        for _k, _v in sd.items():
            if _k.startswith("nod_count_head."):
                remapped_sd[
                    "nod_repetitions_head." + _k[len("nod_count_head.") :]
                ] = _v
            else:
                remapped_sd[_k] = _v
        sd = remapped_sd
    vap.load_state_dict(sd, strict=False)

    if (
        mode == "nod_para"
        and nod_param_stats_from_file is not None
        and isinstance(nod_param_stats_from_file, dict)
    ):
        for _k in ("range_mean", "range_std", "speed_mean", "speed_std"):
            if _k in nod_param_stats_from_file:
                vap.nod_param_stats[_k] = float(nod_param_stats_from_file[_k])
    if (
        mode == "nod_para"
        and nod_count_thresholds_from_file is not None
        and isinstance(nod_count_thresholds_from_file, dict)
    ):
        for _k in ("t0", "t1", "t2"):
            if _k in nod_count_thresholds_from_file:
                vap.nod_repetitions_thresholds[_k] = float(
                    nod_count_thresholds_from_file[_k]
                )
        if "t_swing" in nod_count_thresholds_from_file:
            vap.nod_swing_up_threshold = float(nod_count_thresholds_from_file["t_swing"])

    if variant == "bc_type":
        if isinstance(bc_type_meta_from_file, dict):
            vap.bc_type_meta = bc_type_meta_from_file
        if isinstance(bc_encoder_params_from_file, dict):
            vap.bc_encoder_params = bc_encoder_params_from_file

    if conf.encoder_type == "cpc" and 'encoder.downsample.1.weight' in sd:
        vap.encoder1.downsample[1].weight = nn.Parameter(sd['encoder.downsample.1.weight'])
        vap.encoder1.downsample[1].bias = nn.Parameter(sd['encoder.downsample.1.bias'])
        vap.encoder1.downsample[2].ln.weight = nn.Parameter(sd['encoder.downsample.2.ln.weight'])
        vap.encoder1.downsample[2].ln.bias = nn.Parameter(sd['encoder.downsample.2.ln.bias'])

        if getattr(vap, "encoder2", None) is not None:
            vap.encoder2.downsample[1].weight = nn.Parameter(sd['encoder.downsample.1.weight'])
            vap.encoder2.downsample[1].bias = nn.Parameter(sd['encoder.downsample.1.bias'])
            vap.encoder2.downsample[2].ln.weight = nn.Parameter(sd['encoder.downsample.2.ln.weight'])
            vap.encoder2.downsample[2].ln.bias = nn.Parameter(sd['encoder.downsample.2.ln.bias'])

    # print(sd.keys())
    # input("Model loaded. Press Enter to continue...")
    if conf.encoder_type == "mimi" and 'encoder.frame_rate_conv.weight' in sd:
        vap.encoder1.frame_rate_conv.weight = nn.Parameter(sd['encoder.frame_rate_conv.weight'])
        vap.encoder1.frame_rate_conv.bias = nn.Parameter(sd['encoder.frame_rate_conv.bias'])

        if getattr(vap, "encoder2", None) is not None:
            vap.encoder2.frame_rate_conv.weight = nn.Parameter(sd['encoder.frame_rate_conv.weight'])
            vap.encoder2.frame_rate_conv.bias = nn.Parameter(sd['encoder.frame_rate_conv.bias'])

    # Check for parameters that were not updated from their initial values
    for name, param in vap.named_parameters():
        if name in initial_state_dict:
            if torch.equal(param.data, initial_state_dict[name].data):
                # Exclude encoder parameters that are loaded separately
                if not name.startswith('encoder.'):
                    print(f"Warning: Parameter '{name}' was not updated from its initial value.")

    vap.to(device)
    vap = vap.eval()
    return vap, variant


class Maai():
    """Main wrapper class for running the MaAI model.

    Handles audio input streams, model loading, audio processing,
    feature extraction, and VAP outputs in a background thread.

    Most modes are two-channel: ``audio_ch1`` and ``audio_ch2`` carry the two
    speakers, and both are encoded and attended to jointly. The ``vap``,
    ``vad`` and ``bc_det`` modes also have dedicated single-channel models
    with their own pretrained weights that take one stream and run a single
    encoder. They are selected automatically when ``audio_ch2`` is omitted or
    is a ``MaaiInput.Zero`` (silence is fed internally so that ``x2`` remains
    present in the result dict for the output helpers).

    For ``vap``, ``mc=True`` (the default) selects the noise-robust
    (multi-condition) model when one exists for the language, and falls back
    to the standard model otherwise. The checkpoint actually loaded is exposed
    as ``self.variant`` (e.g. ``'vap_mc'``, ``'vap_mc_mono'``).
    """
    
    BINS_P_NOW = [0, 1]
    BINS_PFUTURE = [2, 3]
    
    CALC_PROCESS_TIME_INTERVAL = 100

    def __init__(
        self,
        mode,
        lang: str,
        audio_ch1: Base,
        audio_ch2: Base = None,
        frame_rate: float = 10,
        context_len_sec: int = 20,
        device: str = "cpu",
        # num_channels: int = 2,
        cpc_model: str = os.path.expanduser("~/.cache/cpc/60k_epoch4-d0f474de.pt"),
        model_type: str = "normal",
        mimi_model_name: str = "kyutai/mimi",
        use_mimi_onnx: bool = True,
        mimi_onnx_precision: str = "fp32",
        mimi_onnx_fp32_path: str | None = None,
        mimi_onnx_fp32_meta_path: str | None = None,
        mimi_onnx_int8_path: str | None = None,
        mimi_onnx_int8_meta_path: str | None = None,
        mimi_local_onnx_fp32_path: str | None = None,
        mimi_local_onnx_fp32_meta_path: str | None = None,
        mimi_local_onnx_int8_path: str | None = None,
        mimi_local_onnx_int8_meta_path: str | None = None,
        mimi_onnx_cpu_intra_threads: int | None = None,
        mimi_onnx_cpu_inter_threads: int | None = None,
        mimi_onnx_allow_spinning: bool = False,
        cache_dir: str = None,
        force_download: bool = False,
        use_kv_cache: bool = True,
        local_model = None,
        return_p_bins: bool = False,
        inference_chunk_frames: int = 1,
        mc: bool = True,
        size: str | None = None,
        nemotron_onnx_precision: str | None = None,
        nemotron_onnx_cpu_intra_threads: int | None = None,
        nemotron_onnx_dir: str | None = None,
    ):
        """Initialize the Maai instance.

        Args:
            mode (str): Operational mode (e.g., 'vap', 'vad', 'bc_det', 'bc', 'nod').
                The old names 'vap_mc', 'vap_mono', 'vap_mc_mono', 'vad_mono'
                and 'bc_det_mono' are deprecated aliases.
            lang (str): Language setting (e.g., 'jp', 'en').
            audio_ch1 (Base): Audio input source for channel 1.
            audio_ch2 (Base): Audio input source for channel 2.
                For 'vap', 'vad' and 'bc_det', omitting it (or passing a
                MaaiInput.Zero) selects the single-channel model.
            frame_rate (float): Frame rate for processing audio.
            context_len_sec (int): Audio context length in seconds.
            device (str): Device to run the model on ('cpu', 'cuda').
            cpc_model (str): Path to CPC model weights.
            model_type (str): General model type (e.g., 'normal').
            mimi_model_name (str): Hugging Face model name for Mimi.
            use_mimi_onnx (bool): Whether to use ONNX backend for Mimi.
            mimi_onnx_precision (str): Precision for ONNX model ('fp32', 'int8').
            mimi_onnx_fp32_path (str | None): Path to FP32 ONNX model.
            mimi_onnx_fp32_meta_path (str | None): Path to FP32 ONNX meta.
            mimi_onnx_int8_path (str | None): Path to INT8 ONNX model.
            mimi_onnx_int8_meta_path (str | None): Path to INT8 ONNX meta.
            mimi_local_onnx_fp32_path (str | None): Path to local FP32 ONNX model.
            mimi_local_onnx_fp32_meta_path (str | None): Path to local FP32 ONNX meta.
            mimi_local_onnx_int8_path (str | None): Path to local INT8 ONNX model.
            mimi_local_onnx_int8_meta_path (str | None): Path to local INT8 ONNX meta.
            mimi_onnx_cpu_intra_threads (int | None): ONNX CPU intra-op threads.
            mimi_onnx_cpu_inter_threads (int | None): ONNX CPU inter-op threads.
            mimi_onnx_allow_spinning (bool): Whether the ONNX CPU threads keep spinning between
                inferences (ONNX Runtime's default). Off by default so that the idle threads do not
                occupy the cores in real-time use; the outputs are identical either way.
            cache_dir (str): Cache directory for model weights.
            force_download (bool): Force download of model weights.
            use_kv_cache (bool): Whether to use KV caching during inference.
            local_model (str | None): Path to a local custom model file.
            return_p_bins (bool): Whether to return probability bins in 'vap' mode.
            inference_chunk_frames (int): Number of Mimi/VAP frames evaluated
                in one causal forward. When greater than one, only the final
                frame of each batch is emitted through ``get_result()``.
            mc (bool): Prefer the noise-robust (multi-condition) model in
                'vap' mode. Falls back to the standard model when no mc model
                exists for the language. Ignored by the other modes.
            size (str | None): With ``model_type="ver3"``: 'small' (CPC),
                'medium' (Mimi), 'medium+' (Mimi + Nemotron) or 'large' (the
                teacher; GPU). v3 models run at 12.5 Hz with a 30 s context
                (``frame_rate`` and ``context_len_sec`` are ignored). Their
                Mimi encoder (medium, medium+) uses the ``mimi_onnx_*``
                settings above with the all-layer FP32 graph.
            nemotron_onnx_precision (str | None): v3 medium+ only, like
                ``mimi_onnx_precision``: 'nb8' (8-bit weight products, about
                2x faster; CPU only, the default on CPU), 'fp32' (the default
                on CUDA, where it runs on the GPU), or 'torch' (PyTorch; slow).
            nemotron_onnx_cpu_intra_threads (int | None): v3 medium+ only:
                ONNX CPU intra-op threads of the Nemotron graph (default 4).
            nemotron_onnx_dir (str | None): v3 medium+ only: a local copy of
                the Nemotron model folder (``ring_*.onnx``, ``ring_state.pt``)
                instead of downloading it.
        """

        if mode in DEPRECATED_MODE_ALIASES:
            new_mode, forced_mc, mono_only = DEPRECATED_MODE_ALIASES[mode]
            if forced_mc is not None:
                mc = forced_mc
            if mono_only and audio_ch2 is not None and not isinstance(audio_ch2, Zero):
                raise ValueError(
                    f"mode='{mode}' takes a single input channel; "
                    "audio_ch2 must be omitted (or a MaaiInput.Zero)."
                )
            hint = f"mode='{new_mode}'"
            if new_mode == "vap":
                hint += f", mc={mc}"
            if mono_only:
                hint += " with audio_ch2 omitted"
            print(f"[Warning] mode='{mode}' is deprecated; use {hint} instead.")
            mode = new_mode

        # model_type="ver3": v3 checkpoints for mode='vap' (vap_<lang>) and mode='bc_type' (vap_bc_type_<lang>).
        if model_type == "ver3":
            if mode not in ("vap", "bc_type"):
                raise ValueError("model_type='ver3' supports mode='vap' and mode='bc_type' only.")
            if local_model is None:
                if size is None:
                    sizes_hint = "('small', 'medium', 'medium+')" if mode == "bc_type" else "('small', 'medium', 'medium+' or 'large')"
                    raise ValueError(f"model_type='ver3' needs size= {sizes_hint}.")
                from .util import download_v3_model

                local_model = download_v3_model(
                    lang, size, mc=mc, cache_dir=cache_dir, force_download=force_download, mode=mode
                )
            model_type = "normal"  # the v3 file carries its own encoders; the v2 encoder settings are unused

        # A v3 checkpoint (format "maai_v3") fixes the frame rate (12.5 Hz) and the
        # context (its attention window), so they override the arguments.
        if local_model is not None and not isinstance(local_model, dict):
            try:
                _raw = torch.load(local_model, map_location="cpu", weights_only=True)
            except Exception:
                _raw = None  # not a plain tensor file; the regular loader handles it
            if is_v3_checkpoint(_raw):
                local_model = _raw
        if isinstance(local_model, dict) and is_v3_checkpoint(local_model):
            frame_rate = V3_FRAME_HZ
            context_len_sec = int(local_model["config"].get("window", 375)) / V3_FRAME_HZ

        if audio_ch2 is None:
            if mode not in MONO_CAPABLE_MODES:
                raise ValueError(f"audio_ch2 is required for mode '{mode}'.")
            audio_ch2 = Zero()
        mono = mode in MONO_CAPABLE_MODES and isinstance(audio_ch2, Zero)

        self.return_p_bins = bool(return_p_bins)
        inference_chunk_frames = int(inference_chunk_frames)
        if inference_chunk_frames < 1:
            raise ValueError("inference_chunk_frames must be at least 1.")

        encoder_type = resolve_encoder_type(model_type)

        conf = VapConfig()
        conf.frame_hz = float(frame_rate)
        # The cache is retained as context_len-1 history frames.  This mask
        # also makes each query in a multi-frame forward observe the same
        # sliding context that it would have received in separate forwards.
        conf.context_limit = int(round(float(context_len_sec) * float(frame_rate)))
        conf.encoder_type = encoder_type
        conf.mimi_model_name = mimi_model_name
        conf.mimi_use_onnx = 1 if bool(use_mimi_onnx) else 0
        conf.mimi_onnx_frames_per_call = int(inference_chunk_frames)
        precision = str(mimi_onnx_precision).strip().lower()
        if precision not in {"fp32", "int8"}:
            raise ValueError("mimi_onnx_precision must be 'fp32' or 'int8'.")
        if str(device).startswith("cuda") and precision == "int8":
            raise ValueError("mimi_onnx_precision='int8' is not supported with CUDA. Use 'fp32' on CUDA.")
        conf.mimi_onnx_precision = precision
        if mimi_onnx_cpu_intra_threads is not None:
            conf.mimi_onnx_cpu_intra_threads = int(mimi_onnx_cpu_intra_threads)
        if mimi_onnx_cpu_inter_threads is not None:
            conf.mimi_onnx_cpu_inter_threads = int(mimi_onnx_cpu_inter_threads)
        conf.mimi_onnx_allow_spinning = bool(mimi_onnx_allow_spinning)
        fp32_onnx = mimi_local_onnx_fp32_path or mimi_onnx_fp32_path
        fp32_meta = mimi_local_onnx_fp32_meta_path or mimi_onnx_fp32_meta_path
        int8_onnx = mimi_local_onnx_int8_path or mimi_onnx_int8_path
        int8_meta = mimi_local_onnx_int8_meta_path or mimi_onnx_int8_meta_path
        if fp32_onnx is not None:
            conf.mimi_onnx_fp32_path = str(fp32_onnx)
        if fp32_meta is not None:
            conf.mimi_onnx_fp32_meta_path = str(fp32_meta)
        if int8_onnx is not None:
            conf.mimi_onnx_int8_path = str(int8_onnx)
        if int8_meta is not None:
            conf.mimi_onnx_int8_meta_path = str(int8_meta)
        if cache_dir is not None:
            conf.mimi_onnx_hf_cache_dir = cache_dir
        conf.mimi_onnx_hf_force_download = bool(force_download)
        if nemotron_onnx_precision is not None:
            nprec = str(nemotron_onnx_precision).strip().lower()
            if device.startswith("cuda") and nprec == "nb8":
                raise ValueError("nemotron_onnx_precision='nb8' is not supported with CUDA. Use 'fp32' on CUDA.")
            conf.nemotron_onnx_precision = nprec
        if nemotron_onnx_cpu_intra_threads is not None:
            conf.nemotron_onnx_cpu_intra_threads = int(nemotron_onnx_cpu_intra_threads)
        if nemotron_onnx_dir:
            conf.nemotron_onnx_dir = str(nemotron_onnx_dir)

        # # Middle size model
        # if "middle" in lang:
        #     conf.dim = 256
        #     conf.channel_layers = 2
        #     conf.cross_layers = 6
        #     conf.num_heads = 8
        
        try:
            self.device = str(torch.device(device))
        except RuntimeError as exc:
            raise ValueError("Device must be a valid torch device string such as 'cpu', 'cuda', or 'cuda:0'.") from exc

        if not (self.device == "cpu" or self.device.startswith("cuda")):
            raise ValueError("Device must be 'cpu', 'cuda', or 'cuda:N'.")

        self.vap, variant = _load_vap_model(
            conf,
            mode,
            lang,
            mono=mono,
            mc=mc,
            frame_rate=frame_rate,
            context_len_sec=context_len_sec,
            device=self.device,
            cpc_model=cpc_model,
            model_type=model_type,
            local_model=local_model,
            cache_dir=cache_dir,
            force_download=force_download,
        )

        # Models that encode and attend over a single channel only (their
        # encode_audio / forward take one stream, and there is no encoder2).
        self.single_tower = bool(getattr(self.vap, "is_single_tower", False))

        self.mode = mode
        # Checkpoint actually loaded, e.g. 'vap_mc' or 'vap_mc_mono'.
        self.variant = variant
        self.mc = variant in ("vap_mc", "vap_mc_mono")
        # Single-channel model in use (vad_mono / bc_det_mono still run two
        # towers internally, so this is not the same as single_tower).
        self.is_mono = variant.endswith("_mono")
        self.model_type = model_type
        self.encoder_type = encoder_type
        self._use_mimi_onnx = bool(use_mimi_onnx)
        self.inference_chunk_frames = inference_chunk_frames
        if self.inference_chunk_frames > 1:
            if self.encoder_type != "mimi":
                raise ValueError(
                    "inference_chunk_frames > 1 currently supports the Mimi encoder only."
                )
        self.mic1 = audio_ch1
        self.mic2 = audio_ch2

        # Always subscribe a dedicated queue for each mic if possible
        self._mic1_queue = self.mic1.subscribe()
        self._mic2_queue = self.mic2.subscribe()

        self.audio_contenxt_lim_sec = context_len_sec
        self.frame_rate = float(frame_rate)
        
        # Context length of the audio embeddings (depends on frame rate)
        self.audio_context_len = int(round(self.audio_contenxt_lim_sec * self.frame_rate))
        
        self.sampling_rate = 16000
        self.frame_contxt_padding = 320
        
        # Frame size
        # 10Hz -> 320 + 1600 samples
        # 12.5Hz -> 320 + 1280 samples
        # 20Hz -> 320 + 800 samples
        # 50Hz -> 320 + 320 samples
        self.audio_samples_per_frame = int(round(self.sampling_rate / self.frame_rate))
        self.audio_frame_size = (
            self.audio_samples_per_frame * self.inference_chunk_frames
            + self.frame_contxt_padding
        )
        
        self.current_x1_audio = []
        self.current_x2_audio = []
        
        self.result_p_now = 0.
        self.result_p_future = 0.
        self.result_p_bc_react = 0.
        self.result_p_bc_emo = 0.
        self.result_p_bc = 0.
        self.result_p_nod_short = 0.
        self.result_p_nod_long = 0.
        self.result_p_nod_long_p = 0.
        self.result_last_time = -1
        
        self.result_vad = [0., 0.]

        self.process_time_abs = -1

        self.e1_full = []
        self.e2_full = []

        self.list_process_time_context = []
        self.last_interval_time = time.time()

        self.result_dict_queue = queue.Queue()

        self.use_kv_cache = use_kv_cache
        self.vap_cache = None
        
        # Thread control
        self._stop_event = threading.Event()
        self._worker_thread = None

        self.reset_runtime_state()

    def reset_runtime_state(self):
        """Reset the internal audio buffers and cache states."""
        self.current_x1_audio = []
        self.current_x2_audio = []
        self.e1_full = []
        self.e2_full = []
        self.vap_cache = None
        self._skip_first_encoder_output = bool(self.encoder_type == "mimi" and self._use_mimi_onnx)

        for encoder_name in ["encoder1", "encoder2"]:
            encoder = getattr(self.vap, encoder_name, None)
            if encoder is not None and hasattr(encoder, "reset_streaming_state"):
                encoder.reset_streaming_state()

    @staticmethod
    def _trim_vap_cache(cache: dict, max_frames: int) -> dict:
        """Keep only the newest ``max_frames`` entries of every VAP KV cache."""
        trimmed = {}
        for key, (k_list, v_list) in cache.items():
            trimmed[key] = (
                [
                    tensor[..., -max_frames:, :]
                    if isinstance(tensor, torch.Tensor) and tensor.dim() >= 3
                    else tensor
                    for tensor in k_list
                ],
                [
                    tensor[..., -max_frames:, :]
                    if isinstance(tensor, torch.Tensor) and tensor.dim() >= 3
                    else tensor
                    for tensor in v_list
                ],
            )
        return trimmed

    # def _increase_mimi_chunk_threshold(self, attempted_num_samples: int):
    #     if self.encoder_type != "mimi":
    #         return

    #     previous_threshold = int(self.audio_frame_size)
    #     next_threshold = int(attempted_num_samples) + int(Base.FRAME_SIZE)
    #     if next_threshold <= self.audio_frame_size:
    #         next_threshold = self.audio_frame_size + int(Base.FRAME_SIZE)

    #     self.audio_frame_size = next_threshold
    #     if self.audio_frame_size != previous_threshold:
    #         print(
    #             f"[Info] Mimi streaming chunk threshold adjusted: {previous_threshold} -> {self.audio_frame_size} samples "
    #             f"({self.audio_frame_size / self.sampling_rate:.3f} sec)."
    #         )
    
    def worker(self):
        """Background loop to fetch audio from queues and run inference."""
        
        # Clear the queues at the start
        # This is to ensure that the queues are empty before starting the processing loop
        self._mic1_queue.queue.clear()
        self._mic2_queue.queue.clear()
        
        while not self._stop_event.is_set():
            x1 = self.mic1.get_audio_data(self._mic1_queue)
            x2 = self.mic2.get_audio_data(self._mic2_queue)

            if self._stop_event.is_set() or x1 is None or x2 is None:
                break

            self.process(x1, x2)

            # Clear the queues if they are too large
            if self._mic1_queue.qsize() > 100:
                self._mic1_queue.queue.clear()
                print("[Warning] Audio queue (channel 1) overflow detected. Clearing audio queues.")
            if self._mic2_queue.qsize() > 100:
                self._mic2_queue.queue.clear()
                print("[Warning] Audio queue (channel 2) overflow detected. Clearing audio queues.")

            # print(self._mic1_queue.qsize(), self._mic2_queue.qsize())

            # self._mic1_queue.queue.clear()
            # self._mic2_queue.queue.clear()

    def start(self):
        """Start the background audio fetching and processing thread."""

        self.reset_runtime_state()

        self.mic1.start()
        self.mic2.start()
        self._stop_event.clear()
        # Queue を空にしてからスレッド起動（スレッドに古いデータが届かないよう先にクリア）
        self._mic1_queue.queue.clear()
        self._mic2_queue.queue.clear()
        self._worker_thread = threading.Thread(target=self.worker, daemon=True)
        self._worker_thread.start()
    
    def stop(self, wait: bool = True, timeout: float = 2.0):
        """
        Safely stop the background processing thread.
        Args:
            wait (bool): If True, wait for the thread to finish.
            timeout (float): Max seconds to wait when joining.
        """
        self._stop_event.set()
        # Unblock blocking gets by pushing sentinels
        try:
            self._mic1_queue.put(None)
            self._mic2_queue.put(None)
        except Exception:
            pass
        if wait and self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

        # Best-effort queue cleanup
        try:
            self._mic1_queue.queue.clear()
            self._mic2_queue.queue.clear()
        except Exception:
            pass

        self.reset_runtime_state()

    def process(self, x1, x2):
        """Process a chunk of audio for both channels.
        
        Args:
            x1 (np.ndarray): Audio data chunk for channel 1.
            x2 (np.ndarray): Audio data chunk for channel 2.
        """
        
        time_start = time.time()

        # Initialize buffer if empty
        if len(self.current_x1_audio) == 0:
            self.current_x1_audio = np.zeros(self.frame_contxt_padding, dtype=np.float32)
        if len(self.current_x2_audio) == 0:
            self.current_x2_audio = np.zeros(self.frame_contxt_padding, dtype=np.float32)
        
        # x1 = x1.astype(np.float32, copy=False)
        # x2 = x2.astype(np.float32, copy=False)

        # Add to buffer
        self.current_x1_audio = np.concatenate([self.current_x1_audio, x1])
        self.current_x2_audio = np.concatenate([self.current_x2_audio, x2])

        # Return if the buffer does not have enough length
        if len(self.current_x1_audio) < self.audio_frame_size:
            return

        # Extract data for inference
        x1_proc = self.current_x1_audio
        x2_proc = self.current_x2_audio

        x1_dist = x1_proc[self.frame_contxt_padding:]
        x2_dist = x2_proc[self.frame_contxt_padding:]

        with torch.inference_mode():
            # Create tensors more efficiently with specified dtype and device
            x1_ = torch.from_numpy(x1_proc).float().unsqueeze(0).unsqueeze(0)
            x2_ = torch.from_numpy(x2_proc).float().unsqueeze(0).unsqueeze(0)
            
            # Move to device only once
            if self.device != 'cpu':
                x1_ = x1_.to(self.device, non_blocking=True)
                x2_ = x2_.to(self.device, non_blocking=True)

            # try:
            if self.single_tower:
                e1 = self.vap.encode_audio(x1_)
                e2 = None
            else:
                e1, e2 = self.vap.encode_audio(x1_, x2_)
            # except RuntimeError as exc:
            #     short_chunk_error = (
            #         self.encoder_type == "mimi"
            #         and "Calculated padded input size per channel" in str(exc)
            #         and "Kernel size can't be greater than actual input size" in str(exc)
            #     )
            #     if short_chunk_error:
            #         self._increase_mimi_chunk_threshold(len(self.current_x1_audio))
            #         self.process_time_abs = time.time()
            #         return
            #     raise

            if e1.shape[1] == 0 or (e2 is not None and e2.shape[1] == 0):
                # if self.encoder_type == "mimi":
                #     self._increase_mimi_chunk_threshold(len(self.current_x1_audio))
                # self.process_time_abs = time.time()
                if self.frame_contxt_padding > 0:
                    self.current_x1_audio = self.current_x1_audio[-self.frame_contxt_padding:].copy()
                    self.current_x2_audio = self.current_x2_audio[-self.frame_contxt_padding:].copy()
                else:
                    self.current_x1_audio = np.empty(0, dtype=np.float32)
                    self.current_x2_audio = np.empty(0, dtype=np.float32)
                print("[Warning] No audio features extracted. Skipping this frame.")
                return

            # Skip the first Mimi encoder output to avoid the startup-only mismatch
            # between ONNX and PyTorch cache warmup behavior.
            if self._skip_first_encoder_output:
                self._skip_first_encoder_output = False
                self.process_time_abs = time.time()
                if self.frame_contxt_padding > 0:
                    self.current_x1_audio = self.current_x1_audio[-self.frame_contxt_padding:].copy()
                    self.current_x2_audio = self.current_x2_audio[-self.frame_contxt_padding:].copy()
                else:
                    self.current_x1_audio = np.empty(0, dtype=np.float32)
                    self.current_x2_audio = np.empty(0, dtype=np.float32)
                return

            # Full model
            if not self.use_kv_cache:
                
                self.e1_full.append(e1)

                x1_full_ = torch.cat(self.e1_full, dim=1)
                # A list item may contain multiple frames.  Retain the
                # rolling context by time dimension, not list length.
                if x1_full_.shape[1] > self.audio_context_len:
                    x1_full_ = x1_full_[:, -self.audio_context_len :]
                self.e1_full = [x1_full_]

                if not self.single_tower:
                    self.e2_full.append(e2)
                    x2_full_ = torch.cat(self.e2_full, dim=1)
                    if x2_full_.shape[1] > self.audio_context_len:
                        x2_full_ = x2_full_[:, -self.audio_context_len :]
                    self.e2_full = [x2_full_]

                # Move to device only if necessary
                if self.device != 'cpu':
                    x1_full_ = x1_full_.to(self.device, non_blocking=True)
                    if not self.single_tower:
                        x2_full_ = x2_full_.to(self.device, non_blocking=True)

                if self.single_tower:
                    out, _ = self.vap.forward(
                        x1_full_,
                        cache=None,
                        return_all_frames=self.inference_chunk_frames > 1,
                    )
                else:
                    out, _ = self.vap.forward(
                        x1_full_,
                        x2_full_,
                        cache=None,
                        return_all_frames=self.inference_chunk_frames > 1,
                    )

            # User KV cache
            elif self.use_kv_cache:

                if self.single_tower:
                    out, self.vap_cache = self.vap.forward(
                        e1,
                        cache=self.vap_cache,
                        return_all_frames=self.inference_chunk_frames > 1,
                    )
                else:
                    out, self.vap_cache = self.vap.forward(
                        e1,
                        e2,
                        cache=self.vap_cache,
                        return_all_frames=self.inference_chunk_frames > 1,
                    )

                if self.vap_cache is not None:
                    self.vap_cache = self._trim_vap_cache(
                        self.vap_cache, self.audio_context_len - 1
                    )

            if self.inference_chunk_frames > 1 and (
                e1.shape[1] != self.inference_chunk_frames
                or (e2 is not None and e2.shape[1] != self.inference_chunk_frames)
            ):
                shapes = f"ch1={e1.shape[1]}"
                if e2 is not None:
                    shapes += f", ch2={e2.shape[1]}"
                raise RuntimeError(
                    "Mimi emitted an unexpected number of VAP frames: "
                    f"{shapes}, expected={self.inference_chunk_frames}."
                )

            emitted_at = time.time()
            if self.inference_chunk_frames > 1:
                # No-cache inference returns the complete context, whereas
                # cached inference returns only this chunk.  The public
                # realtime queue emits only the final frame of each batch.
                out_frames = out[-self.inference_chunk_frames :]
                out = out_frames[-1]
                x1_result = x1_dist[-self.audio_samples_per_frame :].copy()
                x2_result = x2_dist[-self.audio_samples_per_frame :].copy()
            else:
                x1_result = x1_dist.copy()
                x2_result = x2_dist.copy()

            # Pre-create result dict structure to avoid repeated key creation
            result_dict = {
                "t": emitted_at,
                "x1": x1_result,
                "x2": x2_result,
            }
            
            # Use dictionary mapping for mode-specific outputs (faster than if-elif chain)
            mode_outputs = {
                "vap": lambda: {
                    "p_now": out['p_now'],
                    "p_future": out['p_future'],
                    "vad": out['vad'],
                    "p_bins": out['p_bins'],
                    "p_bins_now": out['p_bins_now'],
                    "p_bins_future": out['p_bins_future'],
                },
                "vad": lambda: {
                    "vad": out['vad'],
                },
                "bc_det": lambda: {
                    "p_bc_det": out['p_bc_det'],
                },
                "vap_prompt": lambda: {
                    "p_now": out['p_now'],
                    "p_future": out['p_future'],
                    "vad": out['vad']
                },
                "bc": lambda: {
                    "p_bc": out['p_bc'],
                    "p_bc_detect": out['p_bc_detect']
                },
                "bc_2type": lambda: {
                    "p_bc_react": out['p_bc_react'],
                    "p_bc_emo": out['p_bc_emo']
                },
                "bc_type": lambda: {
                    "p_bc": out["p_bc"],
                    "p_bc_detect": out["p_bc_detect"],
                    "p_bc_type": out["p_bc_type"],
                    "bc_type_id": out["bc_type_id"],
                    **({"bc_emb": out["bc_emb"]} if "bc_emb" in out else {}),
                },
                "nod": lambda: {
                    "p_bc": out['p_bc'],
                    "p_nod_short": out['p_nod_short'],
                    "p_nod_long": out['p_nod_long'],
                    "p_nod_long_p": out['p_nod_long_p']
                },
                "nod_timing": lambda: {
                    "p_bc": out['p_bc'],
                    "p_nod": out['p_nod'],
                },
                "nod_para": lambda: {
                    "p_nod": out["p_nod"],
                    "nod_repetitions": out["nod_repetitions"],
                    "nod_repetitions_pred": out["nod_repetitions_pred"],
                    "nod_range": out["nod_range"],
                    "nod_speed": out["nod_speed"],
                    "nod_swing_up": out["nod_swing_up"],
                    "nod_swing_up_pred": out["nod_swing_up_pred"],
                },
            }
            
            # Get mode-specific outputs
            if self.mode in mode_outputs:
                _out = mode_outputs[self.mode]()
                if not self.return_p_bins and self.mode == "vap":
                    for _k in ("p_bins", "p_bins_now", "p_bins_future"):
                        _out.pop(_k, None)
                result_dict.update(_out)
            
            self.result_dict_queue.put(result_dict)
            
            time_process = time.time() - time_start
            self.list_process_time_context.append(time_process)

            # Performance monitoring (unchanged for clarity)
            if len(self.list_process_time_context) > self.CALC_PROCESS_TIME_INTERVAL:
                ave_proc_time = np.mean(self.list_process_time_context)  # np.mean is faster than np.average
                num_process_frame = len(self.list_process_time_context) / (time.time() - self.last_interval_time)
                self.last_interval_time = time.time()

                frame_budget = 1.0 / self.frame_rate
                rtf = ave_proc_time / frame_budget
                perf_message = f'[{self.variant}] Average processing time: {ave_proc_time:.5f} [sec], #process/sec: {num_process_frame:.3f}, RTF: {rtf:.2f}'
                if self.encoder_type == "mimi":
                    perf_message += f', chunk_samples: {self.audio_frame_size}'
                # High load warning (always shown when RTF > 1.0)
                if rtf > 1.0:
                    perf_message += "  [WARNING] HIGH LOAD (RTF > 1.0)"
                    if self.encoder_type == "mimi":
                        perf_message += (
                            ": Consider setting inference_chunk_frames=2 "
                            "to batch-process frames and reduce per-frame overhead."
                        )
                print(perf_message)
                self.list_process_time_context.clear()  # clear() is faster than = []
            
            self.process_time_abs = time.time()

        # Keep only the last samples in the buffer (use views for efficiency)
        if self.frame_contxt_padding > 0:
            self.current_x1_audio = self.current_x1_audio[-self.frame_contxt_padding:].copy()
            self.current_x2_audio = self.current_x2_audio[-self.frame_contxt_padding:].copy()
        else:
            self.current_x1_audio = np.empty(0, dtype=np.float32)
            self.current_x2_audio = np.empty(0, dtype=np.float32)
    
    def get_result(self):
        """Retrieve the latest inference result from the queue.
        
        Returns:
            dict: The latest result containing predictions and raw audio data.
        """
        return self.result_dict_queue.get()

    @property
    def bc_type_meta(self):
        """Semantic cluster interpretation metadata (available in ``mode='bc_type'``)."""
        return getattr(self.vap, "bc_type_meta", None)

    def describe_bc_type(self, cluster_id: int) -> dict:
        """Return semantic & prosodic profile for a backchannel cluster (0-based)."""
        if not hasattr(self.vap, "describe_cluster"):
            raise ValueError(f"describe_bc_type is only supported in mode='bc_type' (current: '{self.mode}').")
        return self.vap.describe_cluster(cluster_id)

    def interpret_bc_type(
        self,
        result: dict,
        *,
        top_k: int = 3,
        timing_threshold: float = 0.5,
    ) -> dict:
        """Interpret a ``get_result()`` dict into semantic backchannel descriptions."""
        if not hasattr(self.vap, "interpret"):
            raise ValueError(f"interpret_bc_type is only supported in mode='bc_type' (current: '{self.mode}').")
        return self.vap.interpret(result, top_k=top_k, timing_threshold=timing_threshold)
    
    def set_prompt_ch1(self, prompt: str):
        """
        Set the prompt text for speaker 1. This method is only available for the 'vap_prompt' mode.
        
        Args:
            prompt (str): The prompt text for speaker 1.
        """
        
        if self.mode != "vap_prompt":
            raise ValueError("This method is only available for the 'vap_prompt' mode.")
        
        self.vap.set_prompt_ch1(prompt, self.device)

    def set_prompt_ch2(self, prompt: str):
        """
        Set the prompt text for speaker 2. This method is only available for the 'vap_prompt' mode.

        Args:
            prompt (str): The prompt text for speaker 2.
        """

        if self.mode != "vap_prompt":
            raise ValueError("This method is only available for the 'vap_prompt' mode.")

        self.vap.set_prompt_ch2(prompt, self.device)


class MaaiMultiple:
    """
    Run several Maai models in parallel that share a single audio encoder.

    This is useful when you want to combine, for example, the turn-taking
    (``vap``) model with the backchannel (``bc``) model and the nodding
    (``nod``) model on the same input audio. A naive approach would build
    one ``Maai`` instance per model and run the (relatively expensive) audio
    encoder once for each instance. ``MaaiMultiple`` instead encodes the
    audio once per frame and feeds the encoded features into every sub-model.

    All sub-models must share the same encoder configuration:
    ``model_type``, ``frame_rate``, ``context_len_sec``, ``device``,
    ``inference_chunk_frames`` and the ``mimi_*`` parameters. v3 models
    (``"model_type": "ver3"`` with ``"size"``, or a v3 ``local_model``) can be
    listed too: they keep their own encoders (no sharing) and run at 12.5 Hz,
    so they combine with the other 12.5 Hz models (``model_type="normal-ver2"``).
    Per-model differences allowed in ``configs`` are
    ``mode``, ``lang``, ``mc``, ``local_model``, ``return_p_bins`` and an
    optional ``label`` used as the result key.

    When ``audio_ch2`` is omitted (or is a ``MaaiInput.Zero``), the ``vap``,
    ``vad`` and ``bc_det`` sub-models use their single-channel models. The
    single-channel ``vap`` model encodes one stream only, so the shared
    encoder is taken from a two-tower sub-model when the list contains one,
    and channel 2 is not encoded at all when no sub-model needs it. Modes without a
    single-channel model (e.g. ``bc``, ``nod``) require ``audio_ch2``.

    Each call to :meth:`get_result` returns a single ``dict`` whose top level
    contains shared fields ``t``, ``x1``, ``x2`` plus one nested ``dict``
    per sub-model keyed by its label (or its mode if no label is given).
    """

    CALC_PROCESS_TIME_INTERVAL = 100

    # Modes whose ``encode_audio`` swaps audio1/audio2 before model forward.
    _SWAP_MODES = {"bc", "bc_2type", "bc_type", "nod", "nod_timing", "nod_para"}

    def __init__(
        self,
        configs: list,
        audio_ch1: Base,
        audio_ch2: Base = None,
        frame_rate: float = 10,
        context_len_sec: int = 20,
        device: str = "cpu",
        cpc_model: str = os.path.expanduser("~/.cache/cpc/60k_epoch4-d0f474de.pt"),
        model_type: str = "normal",
        mimi_model_name: str = "kyutai/mimi",
        use_mimi_onnx: bool = True,
        mimi_onnx_precision: str = "fp32",
        mimi_onnx_fp32_path: str | None = None,
        mimi_onnx_fp32_meta_path: str | None = None,
        mimi_onnx_int8_path: str | None = None,
        mimi_onnx_int8_meta_path: str | None = None,
        mimi_local_onnx_fp32_path: str | None = None,
        mimi_local_onnx_fp32_meta_path: str | None = None,
        mimi_local_onnx_int8_path: str | None = None,
        mimi_local_onnx_int8_meta_path: str | None = None,
        mimi_onnx_cpu_intra_threads: int | None = None,
        mimi_onnx_cpu_inter_threads: int | None = None,
        mimi_onnx_allow_spinning: bool = False,
        cache_dir: str = None,
        force_download: bool = False,
        use_kv_cache: bool = True,
        inference_chunk_frames: int = 1,
        nemotron_onnx_precision: str | None = None,
        nemotron_onnx_cpu_intra_threads: int | None = None,
        nemotron_onnx_dir: str | None = None,
    ):
        if not configs:
            raise ValueError("MaaiMultiple requires at least one model config.")

        inference_chunk_frames = int(inference_chunk_frames)
        if inference_chunk_frames < 1:
            raise ValueError("inference_chunk_frames must be at least 1.")

        # Create the silent channel here (not inside each Maai) so that every
        # sub-model and self.mic2 share the same source.
        if audio_ch2 is None:
            audio_ch2 = Zero()

        shared_kwargs = dict(
            audio_ch1=audio_ch1,
            audio_ch2=audio_ch2,
            frame_rate=frame_rate,
            context_len_sec=context_len_sec,
            device=device,
            cpc_model=cpc_model,
            model_type=model_type,
            mimi_model_name=mimi_model_name,
            use_mimi_onnx=use_mimi_onnx,
            mimi_onnx_precision=mimi_onnx_precision,
            mimi_onnx_fp32_path=mimi_onnx_fp32_path,
            mimi_onnx_fp32_meta_path=mimi_onnx_fp32_meta_path,
            mimi_onnx_int8_path=mimi_onnx_int8_path,
            mimi_onnx_int8_meta_path=mimi_onnx_int8_meta_path,
            mimi_local_onnx_fp32_path=mimi_local_onnx_fp32_path,
            mimi_local_onnx_fp32_meta_path=mimi_local_onnx_fp32_meta_path,
            mimi_local_onnx_int8_path=mimi_local_onnx_int8_path,
            mimi_local_onnx_int8_meta_path=mimi_local_onnx_int8_meta_path,
            mimi_onnx_cpu_intra_threads=mimi_onnx_cpu_intra_threads,
            mimi_onnx_cpu_inter_threads=mimi_onnx_cpu_inter_threads,
            mimi_onnx_allow_spinning=mimi_onnx_allow_spinning,
            nemotron_onnx_precision=nemotron_onnx_precision,
            nemotron_onnx_cpu_intra_threads=nemotron_onnx_cpu_intra_threads,
            nemotron_onnx_dir=nemotron_onnx_dir,
            cache_dir=cache_dir,
            force_download=force_download,
            use_kv_cache=use_kv_cache,
            inference_chunk_frames=inference_chunk_frames,
        )

        self.sub_maais: list[Maai] = []
        self.labels: list[str] = []
        seen_labels: set[str] = set()
        for cfg in configs:
            if "mode" not in cfg or "lang" not in cfg:
                raise ValueError("Each entry of `configs` must contain 'mode' and 'lang'.")
            label = cfg.get("label", cfg["mode"])
            if label in seen_labels:
                raise ValueError(
                    f"Duplicate label '{label}'. Provide a unique 'label' field in each config."
                )
            seen_labels.add(label)
            self.labels.append(label)
            sub = Maai(
                mode=cfg["mode"],
                lang=cfg["lang"],
                mc=cfg.get("mc", True),
                local_model=cfg.get("local_model"),
                return_p_bins=cfg.get("return_p_bins", False),
                size=cfg.get("size"),
                **(shared_kwargs | {"model_type": cfg.get("model_type", model_type)}),
            )
            self.sub_maais.append(sub)

        primary = self.sub_maais[0]

        # v3 sub-models run their own encoders on the raw audio; the others
        # share one encoder. All must use the same frame (hop and overlap).
        self._v3_subs = [sub for sub in self.sub_maais if sub.variant.endswith("_v3")]
        shared_subs = [sub for sub in self.sub_maais if not sub.variant.endswith("_v3")]
        for sub in self.sub_maais[1:]:
            if (sub.audio_samples_per_frame, sub.frame_contxt_padding) != (
                primary.audio_samples_per_frame, primary.frame_contxt_padding
            ):
                raise ValueError(
                    "All sub-models must use the same frame. v3 models run at 12.5 Hz; "
                    "combine them with 12.5 Hz models only (model_type='normal-ver2')."
                )

        # Single-channel sub-models have no encoder2 and take one stream in
        # forward().  Channel 2 only has to be encoded when at least one
        # sub-model actually reads it, and the shared encoder must come from a
        # sub-model that owns both.
        self._needs_ch2 = any(
            not getattr(sub.vap, "is_single_tower", False) for sub in shared_subs
        )
        self._encoder_owner = next(
            (
                sub
                for sub in shared_subs
                if not getattr(sub.vap, "is_single_tower", False)
            ),
            shared_subs[0] if shared_subs else None,
        )

        # Mic configuration. Each Maai sub-instance subscribes a queue from
        # the input source in __init__; we keep only the primary's queues and
        # detach the rest so the audio source does not push frames into queues
        # that nobody drains.
        self.mic1 = audio_ch1
        self.mic2 = audio_ch2
        self._mic1_queue = primary._mic1_queue
        self._mic2_queue = primary._mic2_queue
        for sub in self.sub_maais[1:]:
            self._unsubscribe(self.mic1, sub._mic1_queue)
            self._unsubscribe(self.mic2, sub._mic2_queue)

        # Shared frame parameters (validated via primary; all sub-Maais use
        # the same encoder configuration so these match across instances).
        owner = self._encoder_owner or primary
        self.device = primary.device
        self.encoder_type = owner.encoder_type
        self._use_mimi_onnx = owner._use_mimi_onnx
        self.frame_rate = float(owner.frame_rate)
        self.audio_contenxt_lim_sec = owner.audio_contenxt_lim_sec
        self.audio_context_len = owner.audio_context_len
        self.sampling_rate = primary.sampling_rate
        self.frame_contxt_padding = primary.frame_contxt_padding
        self.audio_frame_size = primary.audio_frame_size
        self.audio_samples_per_frame = primary.audio_samples_per_frame
        self.use_kv_cache = bool(use_kv_cache)
        self.inference_chunk_frames = inference_chunk_frames
        if self.inference_chunk_frames > 1 and self._encoder_owner is not None and self.encoder_type != "mimi":
            raise ValueError(
                "inference_chunk_frames > 1 currently supports the Mimi encoder only."
            )

        # Shared audio buffers and (when KV cache is disabled) shared encoded
        # context. These are populated by the worker on each frame.
        self.current_x1_audio = []
        self.current_x2_audio = []
        self.eA_full: list[torch.Tensor] = []
        self.eB_full: list[torch.Tensor] = []

        # One result queue, populated with a combined dict per frame.
        self.result_dict_queue: queue.Queue = queue.Queue()

        # Performance monitoring.
        self.list_process_time_context: list[float] = []
        self.last_interval_time = time.time()
        self.process_time_abs = -1

        # Threading.
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._sub_executor = None
        self._ensure_sub_executor()

        self.reset_runtime_state()

    @staticmethod
    def _unsubscribe(source: Base, q):
        try:
            with source._lock:
                if q in source._subscriber_queues:
                    source._subscriber_queues.remove(q)
        except Exception:
            pass

    def _ensure_sub_executor(self) -> None:
        """Create the sub-model pool if missing. Recreated after ``stop()`` on ``start()``."""
        if len(self.sub_maais) <= 1:
            self._sub_executor = None
            return
        if self._sub_executor is not None:
            return
        from concurrent.futures import ThreadPoolExecutor

        self._sub_executor = ThreadPoolExecutor(
            max_workers=len(self.sub_maais),
            thread_name_prefix="maai-multi-sub",
        )

    def reset_runtime_state(self):
        self.current_x1_audio = []
        self.current_x2_audio = []
        self.eA_full = []
        self.eB_full = []
        self._skip_first_encoder_output = bool(
            self._encoder_owner is not None and self.encoder_type == "mimi" and self._use_mimi_onnx
        )

        owners = [self._encoder_owner.vap] if self._encoder_owner is not None else []
        owners += [sub.vap for sub in self._v3_subs]  # v3: their own encoders
        for vap in owners:
            for encoder_name in ["encoder1", "encoder2"]:
                encoder = getattr(vap, encoder_name, None)
                if encoder is not None and hasattr(encoder, "reset_streaming_state"):
                    encoder.reset_streaming_state()

        for sub in self.sub_maais:
            sub.vap_cache = None
            sub.e1_full = []
            sub.e2_full = []

    def worker(self):
        self._mic1_queue.queue.clear()
        self._mic2_queue.queue.clear()

        while not self._stop_event.is_set():
            x1 = self.mic1.get_audio_data(self._mic1_queue)
            x2 = self.mic2.get_audio_data(self._mic2_queue)

            if self._stop_event.is_set() or x1 is None or x2 is None:
                break

            self.process(x1, x2)

            if self._mic1_queue.qsize() > 100:
                self._mic1_queue.queue.clear()
                print("[Warning] Audio queue (channel 1) overflow detected. Clearing audio queues.")
            if self._mic2_queue.qsize() > 100:
                self._mic2_queue.queue.clear()
                print("[Warning] Audio queue (channel 2) overflow detected. Clearing audio queues.")

    def start(self):
        self.reset_runtime_state()
        self._ensure_sub_executor()

        self.mic1.start()
        self.mic2.start()
        self._stop_event.clear()
        # Queue を空にしてからスレッド起動（スレッドに古いデータが届かないよう先にクリア）
        self._mic1_queue.queue.clear()
        self._mic2_queue.queue.clear()
        self._worker_thread = threading.Thread(target=self.worker, daemon=True)
        self._worker_thread.start()

    def stop(self, wait: bool = True, timeout: float = 2.0):
        self._stop_event.set()
        try:
            self._mic1_queue.put(None)
            self._mic2_queue.put(None)
        except Exception:
            pass
        if wait and self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

        try:
            self._mic1_queue.queue.clear()
            self._mic2_queue.queue.clear()
        except Exception:
            pass

        if getattr(self, "_sub_executor", None) is not None:
            self._sub_executor.shutdown(wait=False)
            self._sub_executor = None

        self.reset_runtime_state()

    def _trim_audio_buffers(self):
        if self.frame_contxt_padding > 0:
            self.current_x1_audio = self.current_x1_audio[-self.frame_contxt_padding:].copy()
            self.current_x2_audio = self.current_x2_audio[-self.frame_contxt_padding:].copy()
        else:
            self.current_x1_audio = np.empty(0, dtype=np.float32)
            self.current_x2_audio = np.empty(0, dtype=np.float32)

    @staticmethod
    def _trim_kv_cache(cache: dict, ctx_len: int) -> dict:
        new_cache = {}
        for key, (k_list, v_list) in cache.items():
            new_k_list = []
            new_v_list = []
            for t in k_list:
                if isinstance(t, torch.Tensor) and t.dim() >= 3:
                    new_k_list.append(t[..., -(ctx_len - 1):, :])
                else:
                    new_k_list.append(t)
            for t in v_list:
                if isinstance(t, torch.Tensor) and t.dim() >= 3:
                    new_v_list.append(t[..., -(ctx_len - 1):, :])
                else:
                    new_v_list.append(t)
            new_cache[key] = (new_k_list, new_v_list)
        return new_cache

    def process(self, x1, x2):
        time_start = time.time()

        if len(self.current_x1_audio) == 0:
            self.current_x1_audio = np.zeros(self.frame_contxt_padding, dtype=np.float32)
        if len(self.current_x2_audio) == 0:
            self.current_x2_audio = np.zeros(self.frame_contxt_padding, dtype=np.float32)

        self.current_x1_audio = np.concatenate([self.current_x1_audio, x1])
        self.current_x2_audio = np.concatenate([self.current_x2_audio, x2])

        if len(self.current_x1_audio) < self.audio_frame_size:
            return

        x1_proc = self.current_x1_audio
        x2_proc = self.current_x2_audio
        x1_dist = x1_proc[self.frame_contxt_padding:]
        x2_dist = x2_proc[self.frame_contxt_padding:]

        with torch.inference_mode():
            x1_t = torch.from_numpy(x1_proc).float().unsqueeze(0).unsqueeze(0)
            x2_t = torch.from_numpy(x2_proc).float().unsqueeze(0).unsqueeze(0)
            if self.device != "cpu":
                x1_t = x1_t.to(self.device, non_blocking=True)
                x2_t = x2_t.to(self.device, non_blocking=True)

            # Shared encoding step. We extract the shared features (before model-specific downsample)
            # using the primary model's encoder. The state/KV cache is maintained here.
            # (v3 sub-models encode the raw audio themselves in _step_v3.)
            if self._encoder_owner is None:
                self._emit(x1_dist, x2_dist, x1_t, x2_t, None, None, None, None, time_start)
                return
            shared_vap = self._encoder_owner.vap
            eB_shared = None
            input_num_samples_B = None

            if self.encoder_type == "mimi":
                eA_shared, input_num_samples_A = shared_vap.encoder1.forward_shared(x1_t)
                if self._needs_ch2:
                    eB_shared, input_num_samples_B = shared_vap.encoder2.forward_shared(x2_t)
            else:
                eA_shared = shared_vap.encoder1.forward_shared(x1_t)
                if self._needs_ch2:
                    eB_shared = shared_vap.encoder2.forward_shared(x2_t)

            if eA_shared.shape[1] == 0 or (
                eB_shared is not None and eB_shared.shape[1] == 0
            ):
                self._trim_audio_buffers()
                print("[Warning] No audio features extracted. Skipping this frame.")
                return

            # Skip the first Mimi encoder output to avoid the startup-only
            # mismatch between ONNX and PyTorch cache warmup behavior, just
            # like Maai.process does.
            if self._skip_first_encoder_output:
                self._skip_first_encoder_output = False
                # v3 sub-models still take this frame (their encoders keep their state), without a result.
                for sub in self._v3_subs:
                    self._step_v3(sub, x1_t, x2_t)
                self.process_time_abs = time.time()
                self._trim_audio_buffers()
                return

            # If KV cache is disabled, maintain a shared rolling context of
            # encoded features and feed each sub-model with the full window.
            if not self.use_kv_cache:
                self.eA_full.append(eA_shared)
                eA_in = torch.cat(self.eA_full, dim=1)
                # A list item may contain multiple frames (inference_chunk_frames > 1).
                # Retain the rolling context by time dimension, not list length.
                if eA_in.shape[1] > self.audio_context_len:
                    eA_in = eA_in[:, -self.audio_context_len:]
                self.eA_full = [eA_in]

                eB_in = None
                if self._needs_ch2:
                    self.eB_full.append(eB_shared)
                    eB_in = torch.cat(self.eB_full, dim=1)
                    if eB_in.shape[1] > self.audio_context_len:
                        eB_in = eB_in[:, -self.audio_context_len:]
                    self.eB_full = [eB_in]
            else:
                eA_in = eA_shared
                eB_in = eB_shared

            if self.inference_chunk_frames > 1 and (
                eA_in.shape[1] != self.inference_chunk_frames
                or (eB_in is not None and eB_in.shape[1] != self.inference_chunk_frames)
            ) and self.use_kv_cache:
                shapes = f"chA={eA_in.shape[1]}"
                if eB_in is not None:
                    shapes += f", chB={eB_in.shape[1]}"
                raise RuntimeError(
                    "Mimi emitted an unexpected number of VAP frames: "
                    f"{shapes}, expected={self.inference_chunk_frames}."
                )

            self._emit(x1_dist, x2_dist, x1_t, x2_t, eA_in, eB_in, input_num_samples_A, input_num_samples_B, time_start)

    def _step_v3(self, sub: "Maai", x1_t: torch.Tensor, x2_t: torch.Tensor) -> dict:
        """One frame of a v3 sub-model: its own encoders on the raw audio, then the trunk with its KV cache."""
        with torch.inference_mode():
            e1, e2 = sub.vap.encode_audio(x1_t, x2_t)
            out, sub.vap_cache = sub.vap.forward(e1, e2, cache=sub.vap_cache)
            sub.vap_cache = self._trim_kv_cache(sub.vap_cache, sub.audio_context_len)
            return self._extract_outputs(sub.mode, out, sub.return_p_bins)

    def _emit(self, x1_dist, x2_dist, x1_t, x2_t, eA_in, eB_in, input_num_samples_A, input_num_samples_B, time_start):
        """Run every sub-model on this frame and queue the combined result."""
        with torch.inference_mode():
            if self.inference_chunk_frames > 1:
                # One combined result per process() call, representing only
                # the newest frame -- same convention as Maai.process().
                x1_result = x1_dist[-self.audio_samples_per_frame:].copy()
                x2_result = x2_dist[-self.audio_samples_per_frame:].copy()
            else:
                x1_result = x1_dist.copy()
                x2_result = x2_dist.copy()

            results_combined: dict = {
                "t": time.time(),
                "x1": x1_result,
                "x2": x2_result,
            }

            def _run_sub(label: str, sub: "Maai") -> tuple[str, dict]:
                if sub.variant.endswith("_v3"):
                    return label, self._step_v3(sub, x1_t, x2_t)
                # inference_mode is thread-local, so re-enter it in workers.
                with torch.inference_mode():
                    # Reproduce the per-mode swap that lives in each model's
                    # encode_audio: bc/bc_2type/nod/nod_para want the swapped
                    # (user, system) ordering, the others want the natural one.
                    single_tower = getattr(sub.vap, "is_single_tower", False)
                    if sub.mode in self._SWAP_MODES:
                        e1_shared, e2_shared = eB_in, eA_in
                    else:
                        e1_shared, e2_shared = eA_in, eB_in

                    # Apply the model-specific downsampling layer
                    e2 = None
                    if self.encoder_type == "mimi":
                        if sub.mode in self._SWAP_MODES:
                            n1, n2 = input_num_samples_B, input_num_samples_A
                        else:
                            n1, n2 = input_num_samples_A, input_num_samples_B
                        e1 = sub.vap.encoder1.forward_specific(e1_shared, input_num_samples=n1)
                        if not single_tower:
                            e2 = sub.vap.encoder2.forward_specific(e2_shared, input_num_samples=n2)
                    else:
                        e1 = sub.vap.encoder1.forward_specific(e1_shared)
                        if not single_tower:
                            e2 = sub.vap.encoder2.forward_specific(e2_shared)

                    # Apply each sub-model's decrease_dimension here (most models
                    # apply it inside encode_audio). nod_para and bc_type apply
                    # their own projections internally inside forward().
                    if (
                        sub.mode != "nod_para"
                        and not getattr(sub.vap, "projects_encoder_features_in_forward", False)
                        and hasattr(sub.vap, "decrease_dimension")
                    ):
                        e1 = torch.relu(sub.vap.decrease_dimension(e1))
                        if e2 is not None:
                            e2 = torch.relu(sub.vap.decrease_dimension(e2))

                    args = (e1,) if single_tower else (e1, e2)
                    if self.use_kv_cache:
                        out, sub.vap_cache = sub.vap.forward(*args, cache=sub.vap_cache)
                        if sub.vap_cache is not None:
                            sub.vap_cache = self._trim_kv_cache(
                                sub.vap_cache, self.audio_context_len
                            )
                    else:
                        out, _ = sub.vap.forward(*args, cache=None)

                    return label, self._extract_outputs(sub.mode, out, sub.return_p_bins)

            if self._sub_executor is not None:
                futures = [
                    self._sub_executor.submit(_run_sub, label, sub)
                    for label, sub in zip(self.labels, self.sub_maais)
                ]
                for fut in futures:
                    label, extracted = fut.result()
                    results_combined[label] = extracted
            else:
                for label, sub in zip(self.labels, self.sub_maais):
                    _, extracted = _run_sub(label, sub)
                    results_combined[label] = extracted

            self.result_dict_queue.put(results_combined)

            time_process = time.time() - time_start
            self.list_process_time_context.append(time_process)

            if len(self.list_process_time_context) > self.CALC_PROCESS_TIME_INTERVAL:
                ave_proc_time = np.mean(self.list_process_time_context)
                num_process_frame = (
                    len(self.list_process_time_context)
                    / (time.time() - self.last_interval_time)
                )
                self.last_interval_time = time.time()

                frame_budget = 1.0 / self.frame_rate
                rtf = ave_proc_time / frame_budget
                modes = ",".join(self.labels)
                msg = (
                    f"[multi:{modes}] Average processing time: {ave_proc_time:.5f} [sec], "
                    f"#process/sec: {num_process_frame:.3f}, RTF: {rtf:.2f}"
                )
                if self.encoder_type == "mimi":
                    msg += f", chunk_samples: {self.audio_frame_size}"
                # High load warning (always shown when RTF > 1.0)
                if rtf > 1.0:
                    msg += "  [WARNING] HIGH LOAD (RTF > 1.0)"
                    if self.encoder_type == "mimi":
                        msg += (
                            ": Consider setting inference_chunk_frames=2 "
                            "to batch-process frames and reduce per-frame overhead."
                        )
                print(msg)
                self.list_process_time_context.clear()

            self.process_time_abs = time.time()

        self._trim_audio_buffers()

    @staticmethod
    def _extract_outputs(mode: str, out: dict, return_p_bins: bool) -> dict:
        if mode == "vap":
            d = {
                "p_now": out["p_now"],
                "p_future": out["p_future"],
                "vad": out["vad"],
                "p_bins": out["p_bins"],
                "p_bins_now": out["p_bins_now"],
                "p_bins_future": out["p_bins_future"],
            }
            if not return_p_bins:
                for k in ("p_bins", "p_bins_now", "p_bins_future"):
                    d.pop(k, None)
            return d
        if mode == "vad":
            return {"vad": out["vad"]}
        if mode == "bc_det":
            return {"p_bc_det": out["p_bc_det"]}
        if mode == "vap_prompt":
            return {
                "p_now": out["p_now"],
                "p_future": out["p_future"],
                "vad": out["vad"],
            }
        if mode == "bc":
            return {
                "p_bc": out["p_bc"],
                "p_bc_detect": out["p_bc_detect"],
            }
        if mode == "bc_2type":
            return {
                "p_bc_react": out["p_bc_react"],
                "p_bc_emo": out["p_bc_emo"],
            }
        if mode == "bc_type":
            d = {
                "p_bc": out["p_bc"],
                "p_bc_detect": out["p_bc_detect"],
                "p_bc_type": out["p_bc_type"],
                "bc_type_id": out["bc_type_id"],
            }
            if "bc_emb" in out:
                d["bc_emb"] = out["bc_emb"]
            return d
        if mode == "nod":
            return {
                "p_bc": out["p_bc"],
                "p_nod_short": out["p_nod_short"],
                "p_nod_long": out["p_nod_long"],
                "p_nod_long_p": out["p_nod_long_p"],
            }
        if mode == "nod_para":
            return {
                "p_nod": out["p_nod"],
                "nod_repetitions": out["nod_repetitions"],
                "nod_repetitions_pred": out["nod_repetitions_pred"],
                "nod_range": out["nod_range"],
                "nod_speed": out["nod_speed"],
                "nod_swing_up": out["nod_swing_up"],
                "nod_swing_up_pred": out["nod_swing_up_pred"],
            }
        return {}

    def get_result(self):
        return self.result_dict_queue.get()

    def get_sub_maai(self, label: str) -> Maai:
        """Return the underlying ``Maai`` instance registered under ``label``."""
        for lbl, sub in zip(self.labels, self.sub_maais):
            if lbl == label:
                return sub
        raise KeyError(f"No sub-model with label '{label}'. Available: {self.labels}")

    def interpret_bc_type(
        self,
        result: dict,
        *,
        label: str | None = None,
        top_k: int = 3,
        timing_threshold: float = 0.5,
    ) -> dict:
        """Interpret a combined ``get_result()`` dict for a ``bc_type`` sub-model."""
        for lbl, sub in zip(self.labels, self.sub_maais):
            if sub.mode == "bc_type" and (label is None or lbl == label):
                sub_res = result[lbl] if lbl in result else result
                return sub.interpret_bc_type(sub_res, top_k=top_k, timing_threshold=timing_threshold)
        raise ValueError("No 'bc_type' sub-model is loaded in this MaaiMultiple instance.")

    def set_prompt_ch1(self, prompt: str, label: str | None = None):
        """Set channel-1 prompt on every ``vap_prompt`` sub-model (or only on ``label``)."""
        applied = False
        for lbl, sub in zip(self.labels, self.sub_maais):
            if sub.mode == "vap_prompt" and (label is None or lbl == label):
                sub.set_prompt_ch1(prompt)
                applied = True
        if label is not None and not applied:
            raise ValueError(f"No 'vap_prompt' sub-model found for label '{label}'.")

    def set_prompt_ch2(self, prompt: str, label: str | None = None):
        """Set channel-2 prompt on every ``vap_prompt`` sub-model (or only on ``label``)."""
        applied = False
        for lbl, sub in zip(self.labels, self.sub_maais):
            if sub.mode == "vap_prompt" and (label is None or lbl == label):
                sub.set_prompt_ch2(prompt)
                applied = True
        if label is not None and not applied:
            raise ValueError(f"No 'vap_prompt' sub-model found for label '{label}'.")
