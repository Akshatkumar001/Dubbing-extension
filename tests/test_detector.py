from language_detector.cli import main
from language_detector.detector import detect_text_language


def test_empty_and_whitespace_input():
    assert detect_text_language("") == "No text provided"
    assert detect_text_language("   \n\t  ") == "No text provided"


def test_detect_english():
    result = detect_text_language("This is a sample sentence written in English.")
    assert result == "English"


def test_detect_spanish():
    result = detect_text_language("Hola, ¿cómo estás? Espero que tengas un buen día.")
    assert result == "Spanish"


def test_cli_with_argument(capsys):
    exit_code = main(["Bonjour tout le monde"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.strip() == "French"