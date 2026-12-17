from lingua import LanguageDetector, LanguageDetectorBuilder

_detector: LanguageDetector | None = None


def get_detector() -> LanguageDetector:
    """Lazily build and cache the language detector instance."""
    global _detector
    if _detector is None:
        _detector = LanguageDetectorBuilder.from_all_languages().build()
    return _detector


def detect_text_language(text: str) -> str:
    """Detect the language of input text and return a human-readable name."""
    cleaned = text.strip()
    if not cleaned:
        return "No text provided"

    detector = get_detector()
    detected = detector.detect_language_of(cleaned)

    if detected is None:
        return "Could not reliably detect language"

    return detected.name.title()