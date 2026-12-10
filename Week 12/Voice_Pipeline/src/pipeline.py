"""The full voice pipeline:  speech -> text -> processing -> reply text -> speech.

Examples (run from the project folder):
    python src/pipeline.py --input outputs/demo_en_question.wav --language en
    python src/pipeline.py --input my_recording.wav --language ur
    python src/pipeline.py --demo          (creates its own test questions first)
"""
import argparse
import json
import time

import config  # sets HF_HOME first

from speech_models import MMSTTS, WhisperSTT, load_audio
from text_processing import reply

DEMO_QUESTIONS = {
    "en": "Hello, what time is it right now?",
    "ur": "کیا آپ مجھے وقت بتا سکتے ہیں؟",
}


def run(input_path, language, stt, tts):
    timings = {}

    start = time.perf_counter()
    audio = load_audio(input_path)
    transcript = stt.transcribe(audio, language)
    timings["speech_to_text"] = time.perf_counter() - start

    start = time.perf_counter()
    processed = reply(transcript, language)
    timings["text_processing"] = time.perf_counter() - start

    start = time.perf_counter()
    output_path = config.OUTPUTS_DIR / f"reply_{language}_{input_path.stem}.wav"
    seconds = tts.speak_to_file(processed["reply"], output_path)
    timings["text_to_speech"] = time.perf_counter() - start

    result = {
        "input": str(input_path),
        "input_seconds": round(len(audio) / config.SAMPLE_RATE, 2),
        "transcript": transcript,
        **processed,
        "reply_audio": str(output_path),
        "reply_seconds": round(seconds, 2),
        "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
    }

    print(f"\n[{language}] {input_path.name}")
    print("  1. heard:      ", transcript)
    print("  2. intent:     ", processed["intent"])
    print("  3. reply:      ", processed["reply"])
    print("  4. spoken to:  ", output_path.name)
    print("  timings (s):   ", result["timings_seconds"])
    return result


def main():
    parser = argparse.ArgumentParser(description="Speech -> text -> reply -> speech")
    parser.add_argument("--input", help="a WAV or FLAC file with speech")
    parser.add_argument("--language", choices=["en", "ur"], default="en")
    parser.add_argument("--demo", action="store_true", help="make demo questions with TTS and run them")
    args = parser.parse_args()

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    stt = WhisperSTT()

    if args.demo:
        results = []
        for language, question in DEMO_QUESTIONS.items():
            tts = MMSTTS(language)
            question_path = config.OUTPUTS_DIR / f"demo_{language}_question.wav"
            tts.speak_to_file(question, question_path)          # make a test recording
            results.append(run(question_path, language, stt, tts))
        (config.OUTPUTS_DIR / "demo_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nSaved:", config.OUTPUTS_DIR / "demo_results.json")
        return

    if not args.input:
        parser.error("give --input FILE, or use --demo")

    from pathlib import Path
    run(Path(args.input), args.language, stt, MMSTTS(args.language))


if __name__ == "__main__":
    main()
