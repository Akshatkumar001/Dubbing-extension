from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

from .detector import detect_text_language
from .mic import detect_language_from_mic, get_whisper_model
from .speaker import speak_text
from .translator import translate_text


@dataclass(frozen=True)
class DetectionAndTranslationResult:
    source_text: str
    detected_language: str
    target_language: str
    translated_text: str
    spoken: bool = False
    latency_seconds: float = 0.0


def process_input(
    target_language: str,
    text: str | None = None,
    use_mic: bool = False,
    seconds: float = 5.0,
    model_size: str = "base",
    device_index: int | None = None,
    speak_output: bool = True,
    speech_rate: int = 175,
) -> DetectionAndTranslationResult:
    """Detect language from text or mic, translate, and speak the translated output."""
    start_time = time.perf_counter()
    cleaned_target = (target_language or "").strip()
    if not cleaned_target:
        raise ValueError("Target language is required.")

    if use_mic:
        mic_res = detect_language_from_mic(
            seconds=seconds,
            model_size=model_size,
            device_index=device_index,
            verbose=True,
        )
        if mic_res.error:
            raise RuntimeError(mic_res.error)
        source_text = mic_res.transcript.strip()
        detected_language = mic_res.language
    else:
        if text is None:
            raise ValueError("Provide text or use --mic for audio input.")
        source_text = text.strip()
        detected_language = detect_text_language(source_text)

    invalid_states = {
        "No text provided",
        "No speech detected (audio too quiet or silent)",
        "Could not detect speech in audio",
        "Could not reliably detect language",
    }
    if not source_text or detected_language in invalid_states:
        return DetectionAndTranslationResult(
            source_text=source_text,
            detected_language=detected_language,
            target_language=cleaned_target,
            translated_text="",
            spoken=False,
            latency_seconds=time.perf_counter() - start_time,
        )

    translated = translate_text(
        source_text,
        target_language=cleaned_target,
        source_language=detected_language,
    )

    spoken = False
    if speak_output and translated:
        spoken = speak_text(translated, target_language=cleaned_target, rate=speech_rate)

    return DetectionAndTranslationResult(
        source_text=source_text,
        detected_language=detected_language,
        target_language=cleaned_target,
        translated_text=translated,
        spoken=spoken,
        latency_seconds=time.perf_counter() - start_time,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m language_detector.assistant",
        description="Detect language from text or mic, translate it, and speak the translation aloud.",
    )
    parser.add_argument("--text", type=str, default=None, help="Input text to detect and translate.")
    parser.add_argument("--mic", action="store_true", help="Capture speech from microphone instead of text.")
    parser.add_argument("--to", type=str, default=None, help="Target language (e.g., English, Spanish, Hindi, french).")
    parser.add_argument("--seconds", type=float, default=5.0, help="Max mic recording duration in seconds.")
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size for --mic mode.",
    )
    parser.add_argument("--device", type=int, default=None, help="Microphone device index for --mic mode.")
    parser.add_argument("--rate", type=int, default=175, help="Speech playback rate in words per minute (default: 175).")
    parser.add_argument("--no-speak", action="store_true", help="Disable spoken audio playback of the translation.")
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Keep models warm in memory and translate continuously until Ctrl+C.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    use_mic: bool = bool(args.mic)
    text: str | None = args.text

    if not use_mic and text is None:
        mode = input("Input mode - type 't' for text or 'm' for mic [t/m]: ").strip().lower()
        if mode in {"m", "mic", "audio"}:
            use_mic = True
        else:
            text = input("Enter text: ")

    target_language = args.to
    if not target_language:
        target_language = input(
            "Translate into which language? (e.g., English, Spanish, Hindi): "
        ).strip()

    # Pre-warm Whisper model once before starting
    if use_mic:
        get_whisper_model(model_size=args.model)

    while True:
        try:
            result = process_input(
                target_language=target_language,
                text=text,
                use_mic=use_mic,
                seconds=args.seconds,
                model_size=args.model,
                device_index=args.device,
                speak_output=not args.no_speak,
                speech_rate=args.rate,
            )
        except KeyboardInterrupt:
            print("\nExiting.")
            return 0
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(f"Input Text: {result.source_text or '[None]'}")
        print(f"Detected Language: {result.detected_language}")
        if result.translated_text:
            print(f"Translation ({result.target_language}): {result.translated_text}")
            if result.spoken:
                print("Audio Reply: Played translated sentence.")
        else:
            print("Translation: [Skipped - no valid text/speech detected]")
        print(f"Total Turn Time: {result.latency_seconds:.2f}s\n")

        if not args.loop:
            break

        if not use_mic:
            text = input("Enter text (or Ctrl+C to quit): ")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())