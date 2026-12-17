from __future__ import annotations

import asyncio
import io

import edge_tts
import sounddevice as sd
import soundfile as sf

from .translator import normalize_language_code

_CODE_TO_NEURAL_VOICE: dict[str, str] = {
    "af": "af-ZA-AdriNeural",
    "sq": "sq-AL-AnilaNeural",
    "ar": "ar-SA-ZariyahNeural",
    "az": "az-AZ-BanuNeural",
    "bn": "bn-IN-TanishaaNeural",
    "bg": "bg-BG-KalinaNeural",
    "ca": "ca-ES-JoanaNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "hr": "hr-HR-GabrijelaNeural",
    "cs": "cs-CZ-VlastaNeural",
    "da": "da-DK-ChristelNeural",
    "nl": "nl-NL-ColetteNeural",
    "en": "en-US-AriaNeural",
    "et": "et-EE-AnuNeural",
    "fi": "fi-FI-NooraNeural",
    "fr": "fr-FR-DeniseNeural",
    "gl": "gl-ES-SabelaNeural",
    "de": "de-DE-KatjaNeural",
    "el": "el-GR-AthinaNeural",
    "he": "he-IL-HilaNeural",
    "hi": "hi-IN-SwaraNeural",
    "hu": "hu-HU-NoemiNeural",
    "id": "id-ID-GadisNeural",
    "ga": "ga-IE-OrlaNeural",
    "it": "it-IT-ElsaNeural",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
    "lv": "lv-LV-EveritaNeural",
    "lt": "lt-LT-OnaNeural",
    "ms": "ms-MY-YasminNeural",
    "nb": "nb-NO-PernilleNeural",
    "fa": "fa-IR-DilaraNeural",
    "pl": "pl-PL-ZofiaNeural",
    "pt": "pt-BR-FranciscaNeural",
    "ro": "ro-RO-AlinaNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "sk": "sk-SK-ViktoriaNeural",
    "sl": "sl-SI-PetraNeural",
    "es": "es-ES-ElviraNeural",
    "sv": "sv-SE-SofieNeural",
    "tl": "tl-PH-BlessicaNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
    "th": "th-TH-PremwadeeNeural",
    "tr": "tr-TR-EmelNeural",
    "uk": "uk-UA-PolinaNeural",
    "ur": "ur-PK-UzmaNeural",
    "vi": "vi-VN-HoaiMyNeural",
}


def get_voice_for_language(target_language: str) -> str:
    """Return a native neural voice ID for target_language."""
    try:
        code = normalize_language_code(target_language)
    except ValueError:
        code = target_language.strip().lower()
    return _CODE_TO_NEURAL_VOICE.get(code, "en-US-AriaNeural")


def _rate_wpm_to_edge_rate(rate_wpm: int) -> str:
    """Convert WPM (baseline 175) into edge-tts percentage rate string like '+10%' or '-15%'."""
    pct = int(round(((rate_wpm - 175) / 175) * 100))
    pct = max(-50, min(100, pct))
    return f"{pct:+d}%"


async def _synthesize_to_memory(text: str, voice: str, rate_str: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buffer.write(chunk["data"])
    return buffer.getvalue()


def speak_text(text: str, target_language: str = "en", rate: int = 175) -> bool:
    """Synthesize and play speech in-memory without temp file disk I/O."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    voice = get_voice_for_language(target_language)
    rate_str = _rate_wpm_to_edge_rate(rate)

    mp3_bytes = asyncio.run(_synthesize_to_memory(cleaned, voice=voice, rate_str=rate_str))
    if not mp3_bytes:
        return False

    audio_data, sample_rate = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
    sd.play(audio_data, samplerate=sample_rate)
    sd.wait()
    return True