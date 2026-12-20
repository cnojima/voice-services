"""One upstream GPT-SoVITS process (its own `api_v2.py`), supervised and called over HTTP.

Moved from the `voice` project's voice/gpt_sovits.py (commit 650dd4a) and reshaped for a
service: it no longer swallows startup errors (the pool decides what a failure means) and
no longer knows about Config, languages or Kokoro fallback.

The upstream stack (torch + CUDA, its own venv under `<gpt_sovits_root>/runtime`) is a
different environment from this project's, so it is never imported in-process: it runs as a
subprocess and is talked to over HTTP. Each instance holds one voice at a time;
`switch_voice()` hot-swaps weights on the running process.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from itertools import chain
from typing import Iterator

import httpx
import numpy as np

from voice_services.config import TTSConfig
from voice_services.devices import is_windows
from voice_services.tts.voices import load_voice, min_plausible_duration_s

# Always request cuda: this project is CUDA-first, and a CPU TTS service is not a supported
# configuration (upstream would silently degrade to cpu + fp32).
_DEVICE = "cuda"
_BERT_BASE_PATH = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
_CNHUBERT_BASE_PATH = "GPT_SoVITS/pretrained_models/chinese-hubert-base"

# Warm-up line per reference-clip language. The text must be in the language it is sent as:
# Japanese text sent as "en" decodes to near-silence, which trips the short-output retries.
_WARMUP_TEXTS = {"ja": "これはウォームアップです。", "en": "This is a warm-up."}


def warmup_request(ref_lang: str) -> tuple[str, str]:
    """(text, text_lang) for a voice's warm-up synthesis: a line in its reference clip's
    language, or the Japanese line sent as Japanese when there is none for that language."""
    if ref_lang in _WARMUP_TEXTS:
        return _WARMUP_TEXTS[ref_lang], ref_lang
    return _WARMUP_TEXTS["ja"], "ja"

_STARTUP_POLL_S = 1.0
SYNTHESIZE_RETRIES = 3
_WAV_HEADER_BYTES = 44  # upstream sends a bare header chunk first when streaming wav

_CUSTOM_CONFIG_TEMPLATE = """\
custom:
  bert_base_path: '{bert_base_path}'
  cnhuhbert_base_path: '{cnhuhbert_base_path}'
  device: {device}
  is_half: true
  t2s_weights_path: '{t2s_weights_path}'
  version: {version}
  vits_weights_path: '{vits_weights_path}'
"""


def upstream_python(gpt_sovits_root: str) -> str:
    sub = ("runtime", "Scripts", "python.exe") if is_windows() else ("runtime", "bin", "python")
    return os.path.join(gpt_sovits_root, *sub)


class UpstreamInstance:
    """One `api_v2.py` on 127.0.0.1:<port>. Not thread-safe: the pool serializes calls per instance."""

    def __init__(self, cfg: TTSConfig, port: int):
        self.cfg = cfg
        self.port = port
        self.voice_name: str | None = None
        self.ready = False
        self._url = f"http://127.0.0.1:{port}"
        self._voice: dict | None = None
        self._proc: subprocess.Popen | None = None
        self._log_path: str | None = None
        self._client = httpx.Client(timeout=30.0)

    def start(self, voice_name: str) -> None:
        """Bring the instance up serving `voice_name`, warmed. Raises on any failure (and
        cleans up), including VoiceNotFoundError for a bad voice. If something already answers
        on the port it is attached to, and told to load the voice."""
        try:
            voice = load_voice(self.cfg.weights_root, voice_name)
            if self._already_running():
                self._set_weights(voice)
            else:
                self._launch(voice)
            self._voice = voice
            self.synthesize(*warmup_request(voice["ref_lang"]))  # pay cold-start cost now, not on a user's turn
            self.voice_name = voice_name
            self.ready = True
        except BaseException:
            self.close()
            raise

    def switch_voice(self, name: str) -> None:
        """Hot-swap to a different voice's weights on the running process. Raises on failure;
        on success, `.voice_name` reflects the new voice."""
        voice = load_voice(self.cfg.weights_root, name)
        self._set_weights(voice)
        self._voice = voice
        self.voice_name = name

    def _set_weights(self, voice: dict) -> None:
        for endpoint, path in (("set_gpt_weights", voice["gpt_weights"]), ("set_sovits_weights", voice["sovits_weights"])):
            resp = self._client.get(f"{self._url}/{endpoint}", params={"weights_path": path}, timeout=60.0)
            if resp.status_code != 200:
                raise RuntimeError(f"{endpoint} {resp.status_code}: {resp.text[:300]}")

    def _already_running(self) -> bool:
        try:
            self._client.get(self._url, timeout=1.0)
            return True
        except httpx.TransportError:
            return False

    def _write_custom_config(self, voice: dict) -> str:
        text = _CUSTOM_CONFIG_TEMPLATE.format(
            bert_base_path=_BERT_BASE_PATH,
            cnhuhbert_base_path=_CNHUBERT_BASE_PATH,
            device=_DEVICE,
            t2s_weights_path=voice["gpt_weights"],
            vits_weights_path=voice["sovits_weights"],
            version=voice["version"],
        )
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", prefix="gpt_sovits_cfg_", delete=False, encoding="utf-8"
        )
        f.write(text)
        f.close()
        return f.name

    def _launch(self, voice: dict) -> None:
        root = self.cfg.gpt_sovits_root
        if not root:
            raise RuntimeError("VOICE_GPT_SOVITS_ROOT is not set (the upstream GPT-SoVITS checkout)")
        python = upstream_python(root)
        if not os.path.isfile(python):
            raise RuntimeError(f"GPT-SoVITS venv python not found: {python}")

        config_path = self._write_custom_config(voice)

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([root, os.path.join(root, "GPT_SoVITS")])
        if self.cfg.ffmpeg_bin:
            env["PATH"] = os.pathsep.join([self.cfg.ffmpeg_bin, env.get("PATH", "")])
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        log = tempfile.NamedTemporaryFile(
            mode="w", suffix=".log", prefix="gpt_sovits_api_", delete=False, encoding="utf-8"
        )
        self._log_path = log.name
        self._proc = subprocess.Popen(
            [python, "-X", "utf8", "api_v2.py", "-a", "127.0.0.1", "-p", str(self.port), "-c", config_path],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        atexit.register(self.close)

        timeout_s = self.cfg.startup_timeout_s
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"api_v2.py exited early (code {self._proc.returncode}); log: {self._log_path}"
                )
            if self._already_running():
                return
            time.sleep(_STARTUP_POLL_S)
        raise TimeoutError(f"api_v2.py did not come up within {timeout_s:.0f}s; log: {self._log_path}")

    def synthesize(self, text: str, language: str, sampling: dict | None = None) -> tuple[np.ndarray, int]:
        """Synthesize `text` (language `language`) in the current voice. `sampling` overrides
        temperature/top_p/top_k/fragment_interval/speed_factor for this call only (see _tts_payload). Raises on any
        request/decode failure. Retries on an implausibly short result (see
        min_plausible_duration_s) before giving up and returning it anyway."""
        floor_s = min_plausible_duration_s(text)
        last_result = None
        for _attempt in range(SYNTHESIZE_RETRIES):
            wav, sr = self._request_tts(text, language, sampling)
            last_result = wav, sr
            if len(wav) / sr >= floor_s:
                return wav, sr
        wav, sr = last_result
        print(
            f"GPT-SoVITS decode stayed implausibly short after {SYNTHESIZE_RETRIES} attempts "
            f"(voice={self.voice_name!r}, got {len(wav) / sr:.2f}s, floor={floor_s:.2f}s); using it anyway",
            file=sys.stderr,
        )
        return last_result

    def _tts_payload(self, text: str, language: str, sampling: dict | None = None) -> dict:
        # prompt_lang is the reference clip's own language (fixed per voice); text_lang is the
        # language of the text being spoken. `sampling` may carry temperature, top_p, top_k, fragment_interval and speed_factor;
        # anything it omits keeps the default (top_k: upstream's own).
        return {
            "text": text,
            "text_lang": language,
            "ref_audio_path": self._voice["ref_audio_path"],
            "prompt_text": self._voice["ref_text"],
            "prompt_lang": self._voice["ref_lang"],
            "top_p": 1,
            "temperature": 1,
            "media_type": "wav",
            **(sampling or {}),
        }

    def stream_tts(self, text: str, language: str, sampling: dict | None = None) -> tuple[int, Iterator[bytes]]:
        """Start a streamed synthesis. Returns (sample_rate, chunks) once the first bytes have
        arrived, so failures surface before the caller commits to a response. `chunks` yields
        raw little-endian 16-bit mono PCM, aligned to whole samples; closing it (or exhausting
        it) releases the upstream connection. No short-output retry: bytes already sent cannot
        be taken back."""
        cm = self._client.stream("POST", f"{self._url}/tts", json={**self._tts_payload(text, language, sampling), "streaming_mode": True})
        resp = cm.__enter__()
        try:
            if resp.status_code != 200:
                resp.read()
                raise RuntimeError(f"GPT-SoVITS API {resp.status_code}: {resp.text[:300]}")
            chunks = resp.iter_bytes()
            head = b""
            while len(head) < _WAV_HEADER_BYTES:
                more = next(chunks, b"")
                if not more:
                    raise RuntimeError("GPT-SoVITS stream ended before the WAV header")
                head += more
            sample_rate = int.from_bytes(head[24:28], "little")  # fmt chunk: sample rate
        except BaseException:
            cm.__exit__(None, None, None)
            raise

        def gen() -> Iterator[bytes]:
            carry = head[_WAV_HEADER_BYTES:]
            try:
                for chunk in chain([b""], chunks):
                    data = carry + chunk
                    cut = len(data) - len(data) % 2
                    carry = data[cut:]
                    if cut:
                        yield data[:cut]
            finally:
                cm.__exit__(None, None, None)

        return sample_rate, gen()

    def _request_tts(self, text: str, language: str, sampling: dict | None = None) -> tuple[np.ndarray, int]:
        resp = self._client.post(f"{self._url}/tts", json=self._tts_payload(text, language, sampling))
        if resp.status_code != 200:
            raise RuntimeError(f"GPT-SoVITS API {resp.status_code}: {resp.text[:300]}")
        import soundfile as sf

        data, sr = sf.read(BytesIO(resp.content), dtype="float32", always_2d=True)
        return np.ascontiguousarray(data.mean(axis=1), dtype=np.float32), sr

    @property
    def alive(self) -> bool:
        """Started, and the subprocess (if we launched one) is still running."""
        return self.ready and (self._proc is None or self._proc.poll() is None)

    @property
    def closed(self) -> bool:
        """True once close() has run: the subprocess is gone and the client can't send."""
        return self._client.is_closed

    def close(self) -> None:
        """Terminate the api_v2.py subprocess, if we started one. Idempotent (an explicit close
        and the atexit hook can both call this) and never raises -- this can run during
        interpreter shutdown, where a raised exception is an unactionable traceback."""
        self.ready = False
        try:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        except Exception:  # noqa: BLE001 -- shutdown must not raise
            pass
        self._proc = None
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass
