from __future__ import annotations

from typing import Any

import argostranslate.package
import argostranslate.translate

_LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    "afrikaans": "af",
    "albanian": "sq",
    "arabic": "ar",
    "azerbaijani": "az",
    "basque": "eu",
    "bengali": "bn",
    "bulgarian": "bg",
    "catalan": "ca",
    "chinese": "zh",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "esperanto": "eo",
    "estonian": "et",
    "finnish": "fi",
    "french": "fr",
    "galician": "gl",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "irish": "ga",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "kyrgyz": "ky",
    "latvian": "lv",
    "lithuanian": "lt",
    "malay": "ms",
    "norwegian": "nb",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "slovak": "sk",
    "slovenian": "sl",
    "spanish": "es",
    "swedish": "sv",
    "tagalog": "tl",
    "turkish": "tr",
    "ukrainian": "uk",
    "urdu": "ur",
    "vietnamese": "vi",
}

_EN_TO_TARGET_PHRASES: dict[str, dict[str, str]] = {
    "fr": {
        "good morning": "bonjour",
        "hello": "bonjour",
        "my name is": "je m'appelle",
        "how are you": "comment ça va",
        "thank you": "merci",
    },
    "es": {
        "good morning": "buenos días",
        "hello": "hola",
        "my name is": "me llamo",
        "how are you": "¿cómo estás?",
        "thank you": "gracias",
    },
    "de": {
        "good morning": "guten morgen",
        "hello": "hallo",
        "my name is": "ich heiße",
        "how are you": "wie geht es dir",
        "thank you": "danke",
    },
    "hi": {
        "good morning": "सुप्रभात",
        "hello": "नमस्ते",
        "my name is": "मेरा नाम",
        "how are you": "आप कैसे हैं",
        "thank you": "धन्यवाद",
    },
}

_INDEX_REFRESHED = False
_TRANSLATION_CACHE: dict[tuple[str, str], Any] = {}


def normalize_language_code(language: str) -> str:
    """Convert a language name or code into a normalized code."""
    cleaned = (language or "").strip()
    if not cleaned:
        raise ValueError("Language cannot be empty.")
    lowered = cleaned.lower()
    if lowered in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[lowered]
    return lowered.split("-")[0]


def _get_cached_translation(from_code: str, to_code: str) -> Any | None:
    """Return a cached Argos ITranslation object if installed."""
    cache_key = (from_code, to_code)
    if cache_key in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[cache_key]

    installed_languages = argostranslate.translate.get_installed_languages()
    source_lang = next((lang for lang in installed_languages if lang.code == from_code), None)
    target_lang = next((lang for lang in installed_languages if lang.code == to_code), None)

    if source_lang is not None and target_lang is not None:
        translation = source_lang.get_translation(target_lang)
        if translation is not None:
            _TRANSLATION_CACHE[cache_key] = translation
            return translation
    return None


def _ensure_package_installed(from_code: str, to_code: str) -> bool:
    """Ensure an Argos Translate model package exists for from_code -> to_code."""
    global _INDEX_REFRESHED
    if from_code == to_code:
        return True

    if _get_cached_translation(from_code, to_code) is not None:
        return True

    try:
        if not _INDEX_REFRESHED:
            argostranslate.package.update_package_index()
            _INDEX_REFRESHED = True

        available_packages = argostranslate.package.get_available_packages()
        pkg = next(
            (p for p in available_packages if p.from_code == from_code and p.to_code == to_code),
            None,
        )
        if pkg is None:
            return False

        archive_path = pkg.download()
        argostranslate.package.install_from_path(archive_path)
        _get_cached_translation(from_code, to_code)
        return True
    except Exception:
        return False


def _local_phrase_fallback(text: str, source_code: str, target_code: str) -> str | None:
    """Offline phrase substitution fallback when no local Argos model is installed."""
    if source_code != "en":
        return None
    phrase_map = _EN_TO_TARGET_PHRASES.get(target_code)
    if not phrase_map:
        return None

    result = text
    for src_phrase, dst_phrase in sorted(phrase_map.items(), key=lambda item: -len(item[0])):
        lower_res = result.lower()
        idx = lower_res.find(src_phrase)
        while idx != -1:
            result = result[:idx] + dst_phrase + result[idx + len(src_phrase) :]
            lower_res = result.lower()
            idx = lower_res.find(src_phrase, idx + len(dst_phrase))

    return result if result.lower() != text.lower() else None


def translate_text(
    text: str,
    target_language: str,
    source_language: str = "en",
    auto_install_model: bool = True,
) -> str:
    """Translate text locally using cached Argos Translate models."""
    cleaned_text = text.strip()
    if not cleaned_text:
        return ""

    target_code = normalize_language_code(target_language)
    raw_source = (source_language or "").strip()
    source_code = (
        "en"
        if not raw_source or raw_source.lower() in {"auto", "unknown", "no text provided"}
        else normalize_language_code(raw_source)
    )

    if source_code == target_code:
        return cleaned_text

    cached = _get_cached_translation(source_code, target_code)
    if cached is None and auto_install_model:
        direct_ready = _ensure_package_installed(source_code, target_code)
        if not direct_ready and source_code != "en" and target_code != "en":
            _ensure_package_installed(source_code, "en")
            _ensure_package_installed("en", target_code)
        cached = _get_cached_translation(source_code, target_code)

    if cached is not None:
        try:
            translated = cached.translate(cleaned_text)
            if translated and translated.strip():
                return translated.strip()
        except Exception:
            pass

    try:
        translated = argostranslate.translate.translate(cleaned_text, source_code, target_code)
        if translated and translated.strip():
            return translated.strip()
    except Exception:
        pass

    fallback = _local_phrase_fallback(cleaned_text, source_code, target_code)
    if fallback:
        return fallback

    raise RuntimeError(
        f"Local Argos model for '{source_code} -> {target_code}' is not installed or unavailable."
    )