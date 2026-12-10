import os
import sys
from pathlib import Path

# Print Urdu text without crashing on Windows consoles that default to cp1252
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO = PROJECT_ROOT.parents[1]

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Hugging Face models are stored on D:, shared with the other weeks
os.environ.setdefault("HF_HOME", str(REPO / ".cache" / "huggingface"))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SAMPLE_RATE = 16000                     # what both STT models expect

WHISPER_MODEL = "openai/whisper-small"  # multilingual: English and Urdu
WAV2VEC2_MODEL = "facebook/wav2vec2-base-960h"   # English only, used for comparison

TTS_MODELS = {
    "en": "facebook/mms-tts-eng",
    "ur": "facebook/mms-tts-urd-script_arabic",
}

WHISPER_LANGUAGE = {"en": "english", "ur": "urdu"}

# English test set: 73 LibriSpeech recordings with human transcripts
LIBRISPEECH = ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation")

# Urdu test sentences. No free labelled Urdu speech is small enough to download
# here, so they are spoken by the Urdu TTS voice and then transcribed (a round trip).
URDU_SENTENCES = [
    "آج موسم بہت اچھا ہے۔",
    "میں روزانہ صبح چائے پیتا ہوں۔",
    "پاکستان کا دارالحکومت اسلام آباد ہے۔",
    "براہ کرم دروازہ بند کر دیں۔",
    "کیا آپ مجھے وقت بتا سکتے ہیں؟",
    "مجھے کتابیں پڑھنا پسند ہے۔",
    "ہم کل لاہور جائیں گے۔",
    "یہ کمپیوٹر بہت تیز چلتا ہے۔",
    "بچے پارک میں کھیل رہے ہیں۔",
    "شکریہ، آپ کا دن اچھا گزرے۔",
]

RESULTS_JSON = OUTPUTS_DIR / "wer_results.json"
