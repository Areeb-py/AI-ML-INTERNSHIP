"""Shared helpers for the Week 12 practice scripts.

Import this first: it makes Hugging Face store models on D: (in the
repository's .cache folder) instead of the nearly full C: drive.
"""
import io
import os
import sys
from pathlib import Path

# Print Urdu text without crashing on Windows consoles that default to cp1252
sys.stdout.reconfigure(encoding="utf-8")

WEEK_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(WEEK_DIR.parent / ".cache" / "huggingface"))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

OUTPUT_DIR = WEEK_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

WHISPER_MODEL = "openai/whisper-small"
WAV2VEC2_MODEL = "facebook/wav2vec2-base-960h"
TTS_MODELS = {
    "en": "facebook/mms-tts-eng",
    "ur": "facebook/mms-tts-urd-script_arabic",
}


def load_librispeech_samples(count=3):
    """A few real English recordings with their correct transcripts (tiny download).

    The audio is decoded with soundfile instead of the datasets library's own
    decoder, which would need FFmpeg installed.
    """
    import librosa
    import soundfile as sf
    from datasets import Audio, load_dataset

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    ds = ds.cast_column("audio", Audio(decode=False))

    samples = []
    for item in ds.select(range(min(count, len(ds)))):
        audio, rate = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32")
        if rate != 16000:
            audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
        samples.append({"audio": audio, "rate": 16000, "text": item["text"]})
    return samples
