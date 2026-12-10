# Voice Pipeline — Week 12

A speech pipeline that listens, understands and answers in **English or Urdu**:

```text
speech (.wav) --Whisper-small--> text --rules--> reply text --MMS-TTS--> reply speech (.wav)
```

Speech recognition quality is measured with Word Error Rate (WER) on 73 real English recordings (Whisper vs wav2vec2) and on 10 Urdu sentences (a text-to-speech → speech-to-text round trip).

## Models

| Role | Model | Size |
|---|---|---:|
| Speech-to-text (English + Urdu) | `openai/whisper-small` | 242M parameters |
| Speech-to-text (English, for comparison) | `facebook/wav2vec2-base-960h` | 95M parameters |
| Text-to-speech (English) | `facebook/mms-tts-eng` | 36M parameters |
| Text-to-speech (Urdu) | `facebook/mms-tts-urd-script_arabic` | 36M parameters |

## Setup

```powershell
python -m pip install -r requirements.txt
```

Models (about 1.5 GB in total) download on first use into the repository's `.cache` folder.

## Run

From the project folder:

```powershell
python src/pipeline.py --demo
python src/evaluate_wer.py
python src/pipeline.py --input my_question.wav --language en
python src/pipeline.py --input urdu_question.wav --language ur
```

| Command | What it does |
|---|---|
| `pipeline.py --demo` | Speaks a test question in each language with TTS, then runs it through the whole pipeline |
| `pipeline.py --input FILE` | Runs the pipeline on your own WAV/FLAC recording |
| `evaluate_wer.py` | WER, CER and speed on the English and Urdu test sets (about 15 minutes on a CPU) |
| `text_processing.py` | Run directly to test the intent rules without audio |

The middle step recognises four intents (time, date, thanks, greeting) from keywords in either language and echoes anything else.

## Results

| Test | Recordings | WER | CER | Real-time factor |
|---|---:|---:|---:|---:|
| English – Whisper-small | 73 | 6.2% | 2.6% | 0.79 |
| English – wav2vec2-base-960h | 73 | 5.5% | 1.7% | 0.15 |
| Urdu – Whisper-small (TTS round trip) | 10 | 36.2% | 14.1% | 1.66 |

- English: both models are accurate on clean audiobook speech; most of Whisper's errors are invented character names (e.g. "Kaliko" → "Calico").
- Urdu: character errors are much lower than word errors because many words are only slightly misspelled; the round trip uses synthetic speech, so it is not a test on real Urdu speakers.
- WER is computed after Whisper's standard text normalisation; `wer_results.json` also stores the simple-normalisation WER.

Demo (from `outputs/demo_results.json`):

```text
[en] heard: Hello what time is it right now?    -> intent: time -> reply: It is 2:33 PM.
[ur] heard: کیا آپ مجیو وقت بتر سکتے ہیں؟        -> intent: time -> reply: اس وقت ۱۴:۳۳ بجے ہیں۔
```

## Project structure

```text
Voice_Pipeline/
├── outputs/     demo and reply audio, wer_results.json, transcripts.csv, logs
└── src/
    ├── config.py
    ├── speech_models.py
    ├── text_processing.py
    ├── pipeline.py
    └── evaluate_wer.py
```

## Notes

- Urdu text prints correctly only if the console font supports it; the JSON and CSV outputs are always correct UTF-8.
- MP3 or M4A recordings must be converted to WAV first.
