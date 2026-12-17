from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from .detector import detect_text_language

SAMPLE_RATE = 16000
_MODEL_CACHE: dict[tuple[str, str, str], WhisperModel] = {}


@dataclass(frozen=True)
class MicDetectionResult:
    transcript: str
    language: str
    rms_level: float = 0.0
    peak_level: float = 0.0
    whisper_language: str | None = None
    whisper_probability: float = 0.0
    error: str | None = None


def list_input_devices() -> None:
    """Print available audio input devices."""
    devices = sd.query_devices()
    default_input = sd.default.device[0] if sd.default.device else None
    print("Available input devices:")
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in > 0:
            marker = " (default)" if idx == default_input else ""
            print(f"  [{idx}] {dev['name']} - {max_in} ch{marker}")


def get_whisper_model(
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
) -> WhisperModel:
    """Lazily load and cache Whisper models keyed by configuration."""
    cache_key = (model_size, device, compute_type)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        _MODEL_CACHE[cache_key] = model
    return model


def compute_audio_levels(audio: np.ndarray) -> tuple[float, float]:
    """Return (rms_level, peak_level) for a 1D audio buffer."""
    if audio.size == 0:
        return 0.0, 0.0
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(np.square(samples))))
    peak = float(np.max(np.abs(samples)))
    return rms, peak


def record_audio(
    seconds: float = 5.0,
    sample_rate: int = SAMPLE_RATE,
    device: int | None = None,
    silence_threshold: float = 0.008,
    silence_duration: float = 0.6,
) -> np.ndarray:
    """Record mono audio and stop early once speech ends."""
    if seconds <= 0:
        raise ValueError("Recording duration must be greater than 0 seconds.")

    block_duration = 0.05  # 50ms chunks for low-latency silence cutoff
    block_size = max(1, int(round(sample_rate * block_duration)))
    max_blocks = max(1, int(round(seconds / block_duration)))
    silence_blocks_needed = max(1, int(round(silence_duration / block_duration)))

    chunks: list[np.ndarray] = []
    speech_started = False
    silent_blocks = 0

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=block_size,
        device=device,
    ) as stream:
        for _ in range(max_blocks):
            data, _ = stream.read(block_size)
            chunk = np.asarray(data, dtype=np.float32).reshape(-1).copy()
            chunks.append(chunk)

            rms = float(np.sqrt(np.mean(np.square(chunk))))
            if rms >= silence_threshold:
                speech_started = True
                silent_blocks = 0
            elif speech_started:
                silent_blocks += 1
                if silent_blocks >= silence_blocks_needed:
                    break

    return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)


def transcribe_audio(
    audio: np.ndarray,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    use_vad: bool = False,
) -> tuple[str, str | None, float]:
    """Transcribe 16 kHz mono audio using fast greedy decoding."""
    model = get_whisper_model(model_size=model_size, device=device, compute_type=compute_type)
    segments_gen, info = model.transcribe(
        audio,
        beam_size=1,
        best_of=1,
        vad_filter=use_vad,
        condition_on_previous_text=False,
    )
    segments = list(segments_gen)
    transcript = " ".join(
        seg.text.strip() for seg in segments if seg.text and seg.text.strip()
    ).strip()

    whisper_lang = info.language.upper() if getattr(info, "language", None) else None
    whisper_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    return transcript, whisper_lang, whisper_prob


def detect_language_from_mic(
    seconds: float = 5.0,
    model_size: str = "base",
    rms_threshold: float = 0.001,
    device_index: int | None = None,
    use_vad: bool = False,
    verbose: bool = True,
) -> MicDetectionResult:
    """Record speech from the microphone, transcribe it, and detect its language."""
    if verbose:
        print(f"Listening (up to {seconds:.1f}s, stops automatically when you pause)...")

    try:
        audio = record_audio(seconds=seconds, sample_rate=SAMPLE_RATE, device=device_index)
    except (sd.PortAudioError, OSError, ValueError) as exc:
        return MicDetectionResult(
            transcript="",
            language="Microphone error",
            error=str(exc),
        )

    rms, peak = compute_audio_levels(audio)
    if verbose:
        print(f"Audio levels -> RMS: {rms:.5f}, Peak: {peak:.5f}")

    if rms < rms_threshold:
        return MicDetectionResult(
            transcript="",
            language="No speech detected (audio too quiet or silent)",
            rms_level=rms,
            peak_level=peak,
        )

    try:
        transcript, whisper_lang, whisper_prob = transcribe_audio(
            audio,
            model_size=model_size,
            use_vad=use_vad,
        )
    except Exception as exc:
        return MicDetectionResult(
            transcript="",
            language="Transcription error",
            rms_level=rms,
            peak_level=peak,
            error=str(exc),
        )

    if not transcript:
        return MicDetectionResult(
            transcript="",
            language="Could not detect speech in audio",
            rms_level=rms,
            peak_level=peak,
            whisper_language=whisper_lang,
            whisper_probability=whisper_prob,
        )

    # Fast path: trust Whisper's language estimate when confidence is >= 65%
    if whisper_lang and whisper_prob >= 0.65:
        detected_lang = whisper_lang
    else:
        detected_lang = detect_text_language(transcript)
        if detected_lang == "Could not reliably detect language" and whisper_lang:
            detected_lang = whisper_lang

    return MicDetectionResult(
        transcript=transcript,
        language=detected_lang,
        rms_level=rms,
        peak_level=peak,
        whisper_language=whisper_lang,
        whisper_probability=whisper_prob,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m language_detector.mic",
        description="Record audio from the microphone and detect the spoken language.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Max recording duration in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="faster-whisper model size (default: base).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Microphone input device index (see --list-devices).",
    )
    parser.add_argument(
        "--rms-threshold",
        type=float,
        default=0.001,
        help="Minimum RMS volume threshold before skipping transcription (default: 0.001).",
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Enable Silero VAD filtering during transcription.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        try:
            list_input_devices()
            return 0
        except (sd.PortAudioError, OSError) as exc:
            print(f"Error querying audio devices: {exc}", file=sys.stderr)
            return 1

    result = detect_language_from_mic(
        seconds=args.seconds,
        model_size=args.model,
        rms_threshold=args.rms_threshold,
        device_index=args.device,
        use_vad=args.vad,
        verbose=True,
    )

    if result.error:
        print(f"Error: {result.error}", file=sys.stderr)
        list_input_devices()
        return 1

    print(f"Transcript: {result.transcript or '[None]'}")
    print(f"Detected language: {result.language}")
    if result.whisper_language:
        print(f"Whisper estimate: {result.whisper_language} ({result.whisper_probability:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())