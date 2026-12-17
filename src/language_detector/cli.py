import argparse
import sys

from .detector import detect_text_language


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detect-lang",
        description="Detect the language of text passed via argument or interactive prompt.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to analyze. If omitted, prompts interactively.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.text is not None:
        text = args.text
    else:
        try:
            text = input("Enter text to detect language: ")
        except EOFError:
            print("No text provided", file=sys.stderr)
            return 1

    result = detect_text_language(text)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())