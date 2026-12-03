"""Shared test helpers: paths, the CLI runner, environment patching, a fake ACE-Step install (distribution metadata
and an empty `acestep` package on a temporary import path, never imported), a fake ACE-Step *engine* (the same
metadata plus a stdlib-only `acestep` package with the API surface ADR-004 verified, writing a deterministic WAV for a
seed and a duration), a fake checkpoints directory, and a fake EzAudio checkout (ADR-006: a stdlib-only
`api/ezaudio.py` with the API surface read at 86f18268, its ckpts/ layout, the flan-t5-xl cache snapshot and stand-ins
for the modules it needs). Nothing here is part of the package; no engine, no weights, no GPU and no network are
needed."""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sound_design_skill import cli, device  # noqa: E402
from sound_design_skill.engines.acestep import REQUIRED_FILES, XL_FILES  # noqa: E402
from sound_design_skill.engines import ezaudio  # noqa: E402

# what `acestep-download` leaves in a checkpoints directory, as far as this skill and ACE-Step's own
# check_main_model_exists look: the required files plus the 1.7B LM that ACE-Step insists on (never loaded here)
CHECKPOINT_FILES = REQUIRED_FILES + ("acestep-5Hz-lm-1.7B/model.safetensors",)
# what `acestep-download --model acestep-v15-xl-turbo` adds to it (ADR-016): the files the XL repository lists
XL_CHECKPOINT_FILES = XL_FILES


def _dir_from_env(key: str, sibling: str, marker: str) -> Optional[Path]:
    for c in ([Path(os.environ[key])] if os.environ.get(key) else []) + [ROOT.parent / sibling]:
        if (c / marker).is_file():
            return c
    return None


OS_DIR = _dir_from_env("AI_VIDEO_PRODUCTION_OS_DIR", "AI-video-production-OS", "registry/conformance.py")
FFMPEG_SKILL_DIR = _dir_from_env("SOUND_DESIGN_FFMPEG_SKILL_DIR", "ffmpeg-skill", "scripts/_contract.py")
# qc-skill (>= 1.3.0, its ADR-025 loop_seam rule), for roadmap step 7's "passes qc-skill's loop seam check"
QC_SKILL_DIR = _dir_from_env("SOUND_DESIGN_QC_SKILL_DIR", "qc-skill", "src/qc_skill/measurements/loop_seam.py")


def run_cli(*argv: str) -> Tuple[int, Dict[str, Any]]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(list(argv))
    return rc, json.loads(buf.getvalue())


@contextmanager
def env(**values: Optional[str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def no_engines_env(cache: str) -> Dict[str, Optional[str]]:
    """No engine environment and an empty Hugging Face cache, whatever this machine has installed."""
    return {"SOUND_DESIGN_ACESTEP_PYTHON": None, "SOUND_DESIGN_ACESTEP_CHECKPOINTS": None,
            "SOUND_DESIGN_EZAUDIO_DIR": None, "SOUND_DESIGN_EZAUDIO_PYTHON": None,
            "HF_HUB_CACHE": cache, "HF_HOME": cache, "XDG_CACHE_HOME": cache}


@contextmanager
def gpu(mb=None, *, cpu_only=False, unknown=False, apple_mb=None, xpu_smi=False):
    """device.detect() sees one NVIDIA GPU of `mb` MiB, Apple Silicon with `apple_mb` MiB, no GPU, an nvidia-smi
    that answers with no rows (memory not measured), or Intel's xpu-smi on PATH (an XPU, not measured)."""
    if xpu_smi:
        with mock.patch.object(device.shutil, "which", lambda n: "/usr/bin/xpu-smi" if n == "xpu-smi" else None), \
                mock.patch.object(device.platform, "system", return_value="Linux"):
            yield
        return
    if apple_mb is not None:
        with mock.patch.object(device.shutil, "which", lambda n: "/usr/sbin/sysctl" if n == "sysctl" else None), \
                mock.patch.object(device.platform, "system", return_value="Darwin"), \
                mock.patch.object(device.platform, "machine", return_value="arm64"), \
                mock.patch.object(device, "run_process_group", return_value=(0, str(apple_mb * 1024 ** 2), "")):
            yield
        return
    if cpu_only:
        with mock.patch.object(device.shutil, "which", lambda n: None), \
                mock.patch.object(device.platform, "system", return_value="Linux"):
            yield
        return
    answer = (9, "", "NVIDIA-SMI has failed") if unknown else (0, f"0, NVIDIA RTX Test, {mb}, {mb - 500}, 550.54.15\n", "")
    with mock.patch.object(device.shutil, "which", lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None), \
            mock.patch.object(device, "run_process_group", return_value=answer):
        yield


def fake_checkpoints(root: str, files: Sequence[str] = CHECKPOINT_FILES) -> str:
    """Empty weights files laid out like ACE-Step's checkpoints directory (= the HF repo layout)."""
    for rel in files:
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    return root


def fake_hf_snapshot(cache: str, repo_id: str, files: Sequence[str] = CHECKPOINT_FILES) -> str:
    d = Path(cache) / ("models--" + repo_id.replace("/", "--")) / "snapshots" / "0123abcd"
    return fake_checkpoints(str(d), files)


# The fake engine: module and class names, signatures and dataclass fields as read from ace-step/ACE-Step-1.5 at
# ca1e85fe (ADR-004), reduced to what this skill calls. GenerationParams / GenerationConfig are dataclasses, so a field
# name that does not exist upstream fails with TypeError. Behaviour is set by acestep/fake_config.json; every call is
# appended to the "log" file named there.
FAKE_ACESTEP = {
    "__init__.py": '"""Fake ACE-Step package for sound-design-skill tests."""\n',
    "_fake.py": '''import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
def config():
    with open(os.path.join(HERE, "fake_config.json"), encoding="utf-8") as fh:
        return json.load(fh)
def log(event, **data):
    path = config().get("log")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(data, event=event)) + "\\n")
''',
    "model_downloader.py": '''import os, socket
from pathlib import Path
from acestep._fake import log
MAIN_MODEL_COMPONENTS = ["acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"]
DEFAULT_VAE_VARIANT = "official"
def get_checkpoints_dir(custom_dir=None):
    if custom_dir:
        return Path(custom_dir)
    env_dir = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return Path(os.getcwd()) / "checkpoints"
def _contains_model_weights(model_path):
    names = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
             "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.safetensors.index.json",
             "diffusion_pytorch_model.bin", "diffusion_pytorch_model.bin.index.json")
    return model_path.is_dir() and any((model_path / n).exists() for n in names)
def check_main_model_exists(checkpoints_dir=None):
    d = Path(checkpoints_dir) if checkpoints_dir is not None else get_checkpoints_dir()
    return all(_contains_model_weights(d / c) for c in MAIN_MODEL_COMPONENTS)
def check_model_exists(model_name, checkpoints_dir=None):
    d = Path(checkpoints_dir) if checkpoints_dir is not None else get_checkpoints_dir()
    return bool(model_name) and _contains_model_weights(d / model_name)
def _can_access_google(timeout=3.0):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(("www.google.com", 443))
        return True
    except (socket.timeout, socket.error, OSError) as e:
        log("google_probe_failed", error=type(e).__name__)
        return False
    finally:
        sock.close()
def _download_from_huggingface_internal(repo_id, local_dir, token=None):
    log("download", source="huggingface", repo=repo_id)
    raise RuntimeError("fake: a real download would start here")
def _download_from_modelscope_internal(repo_id, local_dir):
    log("download", source="modelscope", repo=repo_id)
    raise RuntimeError("fake: a real download would start here")
def _smart_download(repo_id, local_dir, token=None, prefer_source=None):
    use_hf = _can_access_google() if prefer_source is None else prefer_source == "huggingface"
    first, second = ((_download_from_huggingface_internal, _download_from_modelscope_internal) if use_hf
                     else (_download_from_modelscope_internal, _download_from_huggingface_internal))
    try:
        first(repo_id, local_dir) if first is _download_from_modelscope_internal else first(repo_id, local_dir, token)
        return True, "ok"
    except Exception as e:
        try:
            second(repo_id, local_dir) if second is _download_from_modelscope_internal else second(repo_id, local_dir, token)
            return True, "ok"
        except Exception as e2:
            return False, f"both failed: {e}; {e2}"
def ensure_main_model(checkpoints_dir=None, prefer_source=None):
    if checkpoints_dir is None:
        checkpoints_dir = get_checkpoints_dir()
    if check_main_model_exists(checkpoints_dir):
        return True, "present"
    return _smart_download("ACE-Step/Ace-Step1.5", Path(checkpoints_dir), prefer_source=prefer_source)
SUBMODEL_REGISTRY = {"acestep-v15-xl-turbo": "ACE-Step/acestep-v15-xl-turbo"}
def download_submodel(model_name, checkpoints_dir=None, force=False, token=None, prefer_source=None):
    if model_name not in SUBMODEL_REGISTRY:
        return False, "Unknown model " + model_name
    d = Path(checkpoints_dir) if checkpoints_dir is not None else get_checkpoints_dir()
    if not force and (d / model_name).exists():
        return True, "already exists"
    return _smart_download(SUBMODEL_REGISTRY[model_name], d / model_name, token, prefer_source)
def ensure_dit_model(model_name, checkpoints_dir=None, token=None, prefer_source=None, force=False):
    d = Path(checkpoints_dir) if checkpoints_dir is not None else get_checkpoints_dir()
    if not force and check_model_exists(model_name, d):
        return True, "present"
    if model_name == "acestep-v15-turbo":
        return ensure_main_model(d, prefer_source)
    return download_submodel(model_name, d, force=force, token=token, prefer_source=prefer_source)
''',
    "handler.py": '''import os, time
from pathlib import Path
from acestep import model_downloader
from acestep._fake import config, log
class AceStepHandler:
    def __init__(self):
        self.device = "cpu"
        self.sample_rate = 48000
        # as upstream (handler.py, progress.py _get_project_root): a timing cache under ACESTEP_PROJECT_ROOT or the cwd
        root = os.path.abspath(os.environ.get("ACESTEP_PROJECT_ROOT") or os.getcwd())
        self._progress_estimates_path = os.path.join(root, ".cache", "acestep", "progress_estimates.json")
    def initialize_service(self, project_root, config_path, device="auto", use_flash_attention=False, compile_model=False,
                           offload_to_cpu=False, offload_dit_to_cpu=False, quantization=None, prefer_source=None,
                           use_mlx_dit=True, vae_checkpoint=None):
        try:
            return self._initialize(project_root, config_path, device, vae_checkpoint, prefer_source)
        except Exception as exc:      # as upstream: every exception becomes (message, False)
            return f"Error initializing model: {exc}", False
    def _initialize(self, project_root, config_path, device, vae_checkpoint, prefer_source):
        cfg = config()
        env_ckpt = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
        ckpt = str(model_downloader.get_checkpoints_dir()) if env_ckpt else os.path.join(project_root, "checkpoints")
        log("initialize_service", project_root=project_root, config_path=config_path, device=device,
            vae_checkpoint=vae_checkpoint, prefer_source=prefer_source, checkpoint_dir=ckpt,
            hf_offline=os.environ.get("HF_HUB_OFFLINE"))
        if cfg.get("mode") == "force_download" or not model_downloader.check_main_model_exists(Path(ckpt)):
            ok, msg = model_downloader._smart_download("ACE-Step/Ace-Step1.5", Path(ckpt), prefer_source=prefer_source)
            if not ok:
                return f"ERROR: Failed to download main model: {msg}", False
        # as upstream _ensure_models_present: a DiT outside the main repository (XL) comes from SUBMODEL_REGISTRY
        if cfg.get("mode") == "force_dit_download" or not model_downloader.check_model_exists(config_path, Path(ckpt)):
            ok, msg = model_downloader.ensure_dit_model(config_path, Path(ckpt), prefer_source=prefer_source,
                                                        force=cfg.get("mode") == "force_dit_download")
            if not ok:
                return f"ERROR: Failed to download DiT model {config_path}: {msg}", False
        if cfg.get("mode") == "init_fail":
            return "Error initializing model: CUDA out of memory\\n\\nTraceback: ...", False
        if cfg.get("mode") == "sleep":
            time.sleep(60)
        self.device = "cpu" if device == "auto" else device
        return "ok", True
''',
    "inference.py": '''import array, hashlib, math, os, random, sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from acestep._fake import config, log
@dataclass
class GenerationParams:
    task_type: str = "text2music"
    caption: str = ""
    lyrics: str = ""
    instrumental: bool = False
    vocal_language: str = "unknown"
    bpm: Optional[int] = None
    keyscale: str = ""
    timesignature: str = ""
    duration: float = -1.0
    inference_steps: int = 8
    seed: int = -1
    thinking: bool = True
    use_cot_metas: bool = True
    use_cot_caption: bool = True
    use_cot_lyrics: bool = False
    use_cot_language: bool = True
@dataclass
class GenerationConfig:
    batch_size: int = 2
    allow_lm_batch: bool = False
    use_random_seed: bool = True
    seeds: Optional[List[int]] = None
    lm_batch_chunk_size: int = 8
    constrained_decoding_debug: bool = False
    audio_format: str = "flac"
@dataclass
class GenerationResult:
    audios: List[Dict[str, Any]] = field(default_factory=list)
    status_message: str = ""
    extra_outputs: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None
def _wav(path, seed, seconds, rate=48000, bpm=None):
    """Stereo 16-bit PCM, a function of (seed, seconds, bpm) only: a seeded tone plus seeded noise, and with a tempo a
    decaying click on every beat from 0 s (an engine that keeps the requested tempo exactly)."""
    import wave
    rng = random.Random(seed)
    freq = 110.0 + rng.random() * 330.0
    n = int(round(seconds * rate))
    step = 2 * math.pi * freq / rate
    data = array.array("h", [0]) * (2 * n)
    beat = int(round(rate * 60.0 / bpm)) if bpm else 0
    for i in range(n):
        v = int(6000 * math.sin(step * i)) + rng.randint(-500, 500)
        if beat:
            ph = i % beat
            v += int(20000 * math.exp(-ph / (0.01 * rate)) * math.sin(2 * math.pi * 1000.0 * ph / rate))
        data[2 * i] = v
        data[2 * i + 1] = v      # in phase: a mono downmix (ffmpeg-skill scenes) must not cancel it
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
def generate_music(dit_handler, llm_handler, params, config_, save_dir=None, progress=None):
    cfg = config()
    est = getattr(dit_handler, "_progress_estimates_path", None)
    if est:            # as upstream, a generation saves its timing record (logged first: generate_music stays last)
        os.makedirs(os.path.dirname(est), exist_ok=True)
        with open(est, "w", encoding="utf-8") as fh:
            fh.write('{"records": []}')
        log("progress_estimates", path=est)
    log("generate_music", params=asdict(params), config=asdict(config_), llm_handler_is_none=llm_handler is None,
        save_dir=save_dir)
    if cfg.get("mode") == "fail":
        return GenerationResult(success=False, error="fake: DiT diffusion failed", status_message="failed")
    seed = config_.seeds[0] if (not config_.use_random_seed and config_.seeds) else random.randint(0, 2 ** 32 - 1)
    if cfg.get("mode") == "wrong_seed":
        seed = (seed + 1) % 2 ** 32
    seconds = params.duration - (2.0 if cfg.get("mode") == "short" else 0.0)
    os.makedirs(save_dir, exist_ok=True)
    key = hashlib.sha256(f"{params.caption}|{seed}|{params.duration}".encode("utf-8")).hexdigest()[:16]
    path = os.path.join(save_dir, f"{key}.wav")
    _wav(path, seed, seconds, bpm=params.bpm)
    return GenerationResult(audios=[{"path": path, "tensor": None, "key": key, "sample_rate": 48000,
                                     "params": dict(asdict(params), seed=seed)}], status_message="ok")
''',
}


@contextmanager
def fake_acestep_engine(root: str, version: str = "1.5.0", **cfg: Any) -> Iterator[Dict[str, Any]]:
    """`ace-step` metadata plus a working fake `acestep` package (FAKE_ACESTEP) in `root`, on sys.path and PYTHONPATH,
    so the worker subprocess runs it as it would run ACE-Step. Yields {"site", "config", "log", "calls"()}; change the
    behaviour with set_mode(mode) or keyword arguments (mode="ok" | "short" | "fail" | "wrong_seed" | "init_fail" |
    "force_download" | "force_dit_download" | "sleep")."""
    site = Path(root) / "site"
    pkg = site / "acestep"
    pkg.mkdir(parents=True, exist_ok=True)
    for name, text in FAKE_ACESTEP.items():
        (pkg / name).write_text(text, encoding="utf-8")
    log_path = Path(root) / "fake_acestep_calls.jsonl"
    conf = dict({"mode": "ok", "log": str(log_path)}, **cfg)

    def set_mode(mode: str) -> None:
        conf["mode"] = mode
        (pkg / "fake_config.json").write_text(json.dumps(conf), encoding="utf-8")

    def calls() -> list:
        if not log_path.is_file():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    set_mode(conf["mode"])
    with _on_path(site, version):
        yield {"site": str(site), "log": str(log_path), "calls": calls, "set_mode": set_mode}


@contextmanager
def fake_acestep_install(root: str, version: str = "1.5.0") -> Iterator[str]:
    """`ace-step` distribution metadata and an empty `acestep` package in `root`, on sys.path and PYTHONPATH (so the
    worker subprocess sees it too). The package is only found, never imported (it raises if it is)."""
    site = Path(root) / "site"
    (site / "acestep").mkdir(parents=True, exist_ok=True)
    (site / "acestep" / "__init__.py").write_text("raise ImportError('the skill must never import acestep')\n", encoding="utf-8")
    with _on_path(site, version):
        yield str(site)


@contextmanager
def _on_path(site: Path, version: str) -> Iterator[None]:
    meta = site / f"ace_step-{version}.dist-info"
    meta.mkdir(exist_ok=True)
    (meta / "METADATA").write_text(f"Metadata-Version: 2.1\nName: ace-step\nVersion: {version}\n", encoding="utf-8")
    sys.path.insert(0, str(site))
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site)] + ([old] if old else []))
    try:
        yield
    finally:
        sys.path.remove(str(site))
        if old is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old


# The fake EzAudio: api/ezaudio.py with the class, the `configs` table, the method names, signatures and defaults read
# from haidog-yaqub/EzAudio at 86f18268 (ADR-006), reduced to what this skill calls. A keyword that does not exist
# upstream fails with TypeError. As upstream, the model config is opened relative to the working directory and the
# VAE's config.json is read beside the VAE checkpoint; `length * latent_sr` must be an int (torch.randn takes integer
# sizes). Behaviour is set by api/fake_config.json; every call is appended to the "log" file named there.
EZAUDIO_COMMIT = "86f18268117dde73bb274401c610e639e4a8fae1"
FAKE_EZAUDIO_API = '''import json, math, os, random, socket, sys, time
from pathlib import Path
import urllib.request

MAX_SEED = 2 ** 31 - 1
HERE = os.path.dirname(os.path.abspath(__file__))

configs = {'s3_xl': {'path': 'ckpts/s3/ezaudio_s3_xl.pt',
                     'url': 'https://huggingface.co/OpenSound/EzAudio/resolve/main/ckpts/s3/ezaudio_s3_xl.pt',
                     'config': 'ckpts/ezaudio-xl.yml'},
           's3_l': {'path': 'ckpts/s3/ezaudio_s3_l.pt',
                     'url': 'https://huggingface.co/OpenSound/EzAudio/resolve/main/ckpts/s3/ezaudio_s3_l.pt',
                     'config': 'ckpts/ezaudio-l.yml'},
          'vae': {'path': 'ckpts/vae/1m.pt',
                  'url': 'https://huggingface.co/OpenSound/EzAudio/resolve/main/ckpts/vae/1m.pt'}
          }


def _config():
    with open(os.path.join(HERE, "fake_config.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _log(event, **data):
    path = _config().get("log")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(data, event=event)) + "\\n")


class EzAudio:
    def __init__(self, model_name, ckpt_path=None, vae_path=None, device='cuda'):
        self.device = device
        mode = _config().get("mode")
        config_name = configs[model_name]['config']
        if ckpt_path is None or mode == "force_download":
            ckpt_path = self.download_ckpt(configs[model_name])
        if vae_path is None:
            vae_path = self.download_ckpt(configs['vae'])
        with open(config_name) as fh:                       # relative to the working directory, as upstream
            fh.read()
        with open(os.path.join(os.path.dirname(vae_path), 'config.json')) as fh:   # load_vae
            fh.read()
        for p in (ckpt_path, vae_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
        _log("init", model_name=model_name, ckpt_path=str(ckpt_path), vae_path=str(vae_path), device=device,
             cwd=os.getcwd(), hf_offline=os.environ.get("HF_HUB_OFFLINE"))
        if mode == "t5_network":                             # what T5EncoderModel.from_pretrained would do online
            socket.create_connection(("huggingface.co", 443), timeout=5)
        if mode == "init_fail":
            raise RuntimeError("CUDA out of memory")
        self.params = {'autoencoder': {'sr': 24000, 'latent_sr': 50}}

    def download_ckpt(self, model_dict):
        _log("download", url=model_dict['url'])
        local_path = Path(model_dict['path'])
        urllib.request.urlretrieve(model_dict['url'], local_path)
        return local_path

    def generate_audio(self, text, length=10,
                       guidance_scale=5, guidance_rescale=0.75, ddim_steps=100, eta=1,
                       random_seed=None, randomize_seed=False):
        mode = _config().get("mode")
        _log("generate_audio", text=text, length=length, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
             ddim_steps=ddim_steps, eta=eta, random_seed=random_seed, randomize_seed=randomize_seed)
        frames = length * self.params['autoencoder']['latent_sr']
        if not isinstance(frames, int):
            raise TypeError("randn(): argument 'size' must be tuple of ints, but found element of type float")
        if randomize_seed or random_seed is None:
            random_seed = random.randint(0, MAX_SEED)
        if mode == "fail":
            raise RuntimeError("fake: diffusion failed")
        if mode == "sleep":
            time.sleep(60)
        sr = 16000 if mode == "wrong_rate" else self.params['autoencoder']['sr']
        seconds = length - (1 if mode == "short" else 0)
        rng = random.Random(random_seed)
        freq = 200.0 + rng.random() * 2000.0
        n = seconds * sr
        audio = [0.4 * math.sin(2 * math.pi * freq * i / sr) + rng.uniform(-0.05, 0.05) for i in range(n)]
        return sr, audio
'''
# soundfile.write and torch.cuda.is_available, the two things the adapter calls outside EzAudio; the other modules
# EzAudio needs only have to be findable (doctor never imports them)
FAKE_SOUNDFILE = '''import array, sys, wave
def write(file, data, samplerate, subtype=None, **kwargs):
    if subtype != "PCM_16":
        raise ValueError("fake soundfile: only PCM_16")
    pcm = array.array("h", [max(-32768, min(32767, int(round(float(v) * 32767)))) for v in data])
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(file, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(samplerate))
        w.writeframes(pcm.tobytes())
'''
FAKE_TORCH = '''class cuda:
    @staticmethod
    def is_available():
        return False
'''


def fake_ezaudio_checkout(root: str, weights: bool = True, commit: str = EZAUDIO_COMMIT) -> str:
    """An EzAudio checkout as `git clone` + the weights download leave it (files that matter here only)."""
    d = Path(root)
    for rel, text in (("api/ezaudio.py", FAKE_EZAUDIO_API), ("src/inference.py", "# fake\n"),
                      (ezaudio.CONFIG_FILE, "model_name: EzAudio-XL\n"), (ezaudio.VAE_CONFIG, "{}\n"),
                      (".git/HEAD", "ref: refs/heads/main\n"), (".git/refs/heads/main", commit + "\n")):
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    if weights:
        fake_checkpoints(str(d), ezaudio.WEIGHT_FILES)
    return str(d)


@contextmanager
def fake_ezaudio_engine(root: str, cache: Optional[str] = None, **cfg: Any) -> Iterator[Dict[str, Any]]:
    """A fake EzAudio checkout (SOUND_DESIGN_EZAUDIO_DIR), the flan-t5-xl snapshot in the Hugging Face cache (`cache`,
    default `root`), and stand-ins for EzAudio's modules on sys.path and PYTHONPATH, so the worker subprocess runs it as
    it would run EzAudio. Yields {"dir", "log", "calls"(), "set_mode"(mode)}; mode = "ok" | "short" | "fail" |
    "wrong_rate" | "init_fail" | "force_download" | "t5_network" | "sleep"."""
    checkout = fake_ezaudio_checkout(os.path.join(root, "EzAudio"))
    fake_hf_snapshot(cache or root, ezaudio.T5_REPO, ezaudio.T5_FILES)
    site = Path(root) / "ez-site"
    for mod in ezaudio.MODULES:
        (site / mod).mkdir(parents=True, exist_ok=True)
        (site / mod / "__init__.py").write_text({"torch": FAKE_TORCH, "soundfile": FAKE_SOUNDFILE}.get(mod, '"""stand-in"""\n'),
                                                encoding="utf-8")
    log_path = Path(root) / "fake_ezaudio_calls.jsonl"
    conf = dict({"mode": "ok", "log": str(log_path)}, **cfg)

    def set_mode(mode: str) -> None:
        conf["mode"] = mode
        (Path(checkout) / "api" / "fake_config.json").write_text(json.dumps(conf), encoding="utf-8")

    def calls() -> list:
        if not log_path.is_file():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    set_mode(conf["mode"])
    old_dir = os.environ.get("SOUND_DESIGN_EZAUDIO_DIR")
    old_pp = os.environ.get("PYTHONPATH")
    os.environ["SOUND_DESIGN_EZAUDIO_DIR"] = checkout
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site)] + ([old_pp] if old_pp else []))
    sys.path.insert(0, str(site))
    try:
        yield {"dir": checkout, "log": str(log_path), "calls": calls, "set_mode": set_mode}
    finally:
        sys.path.remove(str(site))
        for k, v in (("SOUND_DESIGN_EZAUDIO_DIR", old_dir), ("PYTHONPATH", old_pp)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def write_tone_wav(path: str, seconds: float = 1.0, rate: int = 48000, freq: float = 440.0) -> str:
    import math
    import struct
    import wave
    n = int(seconds * rate)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / rate))) for i in range(n)))
    return path


def _write_pcm16(path: str, samples: Sequence[float], rate: int, channels: int) -> str:
    import array
    import wave
    data = array.array("h", (max(-32767, min(32767, int(v * 32767))) for v in samples for _ in range(channels)))
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return path


def write_bed_wav(path: str, seconds: float = 20.0, rate: int = 48000, bpm: float = 120.0, channels: int = 2,
                  seed: int = 1) -> str:
    """A stand-in music bed (roadmap step 7) that repeats exactly every two 4/4 bars, like a looped beat: two chords of
    three harmonic-rich tones alternating every bar (frequencies whole multiples of 1 / (two bars), so they repeat
    too), a decaying kick on every beat, and a seeded noise pad (low-passed and white) of two bars, tiled."""
    import math
    import random
    rng = random.Random(seed)
    beat = 60.0 / bpm
    bar, period = 4 * beat, 8 * beat
    q = 1.0 / period
    chords = tuple(tuple(round(f / q) * q for f in c) for c in ((220.0, 277.18, 329.63), (196.0, 246.94, 293.66)))
    pad, lp = [], 0.0
    for _ in range(int(round(period * rate))):
        w = rng.random() * 2 - 1
        lp += 0.05 * (w - lp)
        pad.append(0.25 * lp + 0.01 * w)
    out = []
    for i in range(int(seconds * rate)):
        t = i / rate
        ph = t % beat
        v = 0.1 * sum(math.sin(2 * math.pi * f * t) + 0.4 * math.sin(4 * math.pi * f * t) + 0.2 * math.sin(6 * math.pi * f * t)
                      for f in chords[int(t // bar) % 2]) / 3
        v += 0.35 * math.exp(-ph * 25) * math.sin(2 * math.pi * 55 * ph) + pad[i % len(pad)]
        out.append(v)
    return _write_pcm16(path, out, rate, channels)


def write_drifting_bed_wav(path: str, seconds: float = 14.0, rate: int = 48000, bpm: float = 112.0, channels: int = 2,
                           seed: int = 3) -> str:
    """A stand-in bed that never repeats exactly, closer to generated music than `write_bed_wav`: four chords of two
    harmonic-rich tones a bar each (frequencies not tied to the bar), a decaying kick on every beat, low-passed noise
    that is never tiled, and a slow 5 % level drift. A loop of it needs the crossfade, not a period."""
    import math
    import random
    rng = random.Random(seed)
    beat = 60.0 / bpm
    chords = ((220.0, 277.18, 329.63), (196.0, 246.94, 293.66), (174.61, 220.0, 261.63), (196.0, 246.94, 311.13))
    out, lp = [], 0.0
    for i in range(int(seconds * rate)):
        t = i / rate
        ph = t % beat
        w = rng.random() * 2 - 1
        lp += 0.05 * (w - lp)
        v = 0.1 * sum(math.sin(2 * math.pi * f * t) + 0.4 * math.sin(4 * math.pi * f * t)
                      for f in chords[int(t // (4 * beat)) % 4]) / 3
        v += 0.35 * math.exp(-ph * 25) * math.sin(2 * math.pi * 55 * ph) + 0.25 * lp + 0.01 * w
        out.append(v * (1 + 0.05 * math.sin(2 * math.pi * 0.13 * t)))
    return _write_pcm16(path, out, rate, channels)


def run_qc_loop_seam(qc_dir: Path, wav: str, seams: Sequence[float], workspace: str, **limits: float) -> Dict[str, Any]:
    """qc-skill's own CLI (`qc run`, stdlib only, imported from its checkout) on one WAV with an AudioRule.loop_seam
    of the wrap and the listed seams; returns its report."""
    import subprocess
    req = {"operation": "check", "kind": "audio", "input": wav,
           "rules": {"audio": {"loop_seam": dict({"include_wrap": True, "seams": list(seams)}, **limits)}}}
    req_path = os.path.join(workspace, "qc-request.json")
    with open(req_path, "w", encoding="utf-8") as f:
        json.dump(req, f)
    proc = subprocess.run([sys.executable, "-m", "qc_skill.cli", "run", req_path, "--json", "--workspace", workspace,
                           "--no-cache", "--allowed-input-root", os.path.dirname(os.path.abspath(wav))],
                          capture_output=True, text=True, encoding="utf-8",
                          env=dict(os.environ, PYTHONPATH=str(Path(qc_dir) / "src")))
    doc = json.loads(proc.stdout)
    if "report" not in doc:
        raise AssertionError(f"qc run failed ({proc.returncode}): {proc.stdout[-2000:]} {proc.stderr[-2000:]}")
    return doc["report"]


def write_burst_wav(path: str, kind: str, seconds: float, at: float = 0.0, rate: int = 48000, seed: int = 2) -> str:
    """Stand-in transition sounds (step 7), seeded noise under an envelope: "whoosh" swells to `at` and fades, "hit"
    starts at `at` and decays, "rise" grows to the end."""
    import math
    import random
    rng = random.Random(seed)
    out = []
    for i in range(int(seconds * rate)):
        t = i / rate
        if kind == "whoosh":
            e = max(0.0, 1 - abs(t - at) / at) ** 2
        elif kind == "hit":
            e = 0.0 if t < at else math.exp(-(t - at) * 30)
        else:
            e = (t / seconds) ** 3
        out.append(0.8 * e * (rng.random() * 2 - 1))
    return _write_pcm16(path, out, rate, 1)
