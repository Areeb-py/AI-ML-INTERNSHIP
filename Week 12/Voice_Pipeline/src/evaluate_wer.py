"""Measure speech-recognition quality (WER) on small test sets.

English: 73 real LibriSpeech recordings, Whisper-small vs wav2vec2.
Urdu:    10 sentences spoken by the Urdu TTS voice, then transcribed by Whisper.
"""
import io
import json
import re
import time

import config  # sets HF_HOME first

import jiwer
import librosa
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset
from transformers import WhisperTokenizer

from speech_models import MMSTTS, Wav2Vec2STT, WhisperSTT


def normalise(text):
    """Simple normalisation: lower case, no punctuation (Latin or Urdu), single spaces."""
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Standard normalisation from the Whisper paper. For English it also unifies
# spellings such as 'Mr.' / 'mister', numbers and British/American forms;
# for other languages it only removes punctuation, symbols and extra spaces.
_TOKENIZER = WhisperTokenizer.from_pretrained(config.WHISPER_MODEL)


def standard_normalise(text, language):
    if language == "en":
        return _TOKENIZER.normalize(text)
    return _TOKENIZER.basic_normalize(text)


def load_english():
    name, subset, split = config.LIBRISPEECH
    ds = load_dataset(name, subset, split=split).cast_column("audio", Audio(decode=False))
    items = []
    for row in ds:
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != config.SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=rate, target_sr=config.SAMPLE_RATE)
        items.append({"audio": audio, "reference": row["text"]})
    return items


def score(name, model, items, language):
    simple_refs, simple_hyps, refs, hyps, rows = [], [], [], [], []
    audio_seconds, compute_seconds = 0.0, 0.0

    for index, item in enumerate(items, 1):
        start = time.perf_counter()
        text = model.transcribe(item["audio"], language)
        compute_seconds += time.perf_counter() - start
        audio_seconds += len(item["audio"]) / config.SAMPLE_RATE

        simple_refs.append(normalise(item["reference"]))
        simple_hyps.append(normalise(text))
        reference = standard_normalise(item["reference"], language)
        hypothesis = standard_normalise(text, language)
        refs.append(reference)
        hyps.append(hypothesis)
        rows.append({"model": name, "language": language, "reference": item["reference"],
                     "hypothesis": text, "wer": jiwer.wer(reference, hypothesis)})
        if index % 20 == 0:
            print(f"  {name}: {index}/{len(items)}")

    result = {
        "utterances": len(items),
        "wer": jiwer.wer(refs, hyps),                       # pooled over all words
        "cer": jiwer.cer(refs, hyps),
        "wer_simple_normalisation": jiwer.wer(simple_refs, simple_hyps),
        "audio_minutes": round(audio_seconds / 60, 2),
        "real_time_factor": round(compute_seconds / audio_seconds, 3),
    }
    print(f"{name:<24} WER {result['wer']:.3f}   CER {result['cer']:.3f}   "
          f"(simple normalisation WER {result['wer_simple_normalisation']:.3f})   RTF {result['real_time_factor']}")
    return result, rows


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    whisper = WhisperSTT()
    results, all_rows = {}, []

    print("English: LibriSpeech (real human speech)")
    english = load_english()
    for name, model in [("Whisper-small", whisper), ("wav2vec2-base-960h", Wav2Vec2STT())]:
        results[f"English - {name}"], rows = score(name, model, english, "en")
        all_rows += rows

    print("\nUrdu: TTS round trip (synthetic speech)")
    tts = MMSTTS("ur")
    urdu = []
    for sentence in config.URDU_SENTENCES:
        waveform = tts.speak(sentence)
        audio = librosa.resample(waveform, orig_sr=tts.sample_rate, target_sr=config.SAMPLE_RATE)
        urdu.append({"audio": audio, "reference": sentence})
    results["Urdu - Whisper-small (TTS round trip)"], rows = score("Whisper-small (ur)", whisper, urdu, "ur")
    all_rows += rows

    config.RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(config.OUTPUTS_DIR / "transcripts.csv", index=False, encoding="utf-8-sig")

    print("\nWorst English sentences for Whisper:")
    worst = sorted([r for r in all_rows if r["model"] == "Whisper-small"], key=lambda r: -r["wer"])[:3]
    for r in worst:
        print(f"  WER {r['wer']:.2f}\n    ref: {r['reference']}\n    hyp: {r['hypothesis']}")

    print("\nSaved:", config.RESULTS_JSON)
    print("Saved:", config.OUTPUTS_DIR / "transcripts.csv")


if __name__ == "__main__":
    main()
