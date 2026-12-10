# Week 12 – Speech AI: STT and TTS

## Overview

This week focused on speech: turning audio into text (speech-to-text) and text into audio (text-to-speech), in English and Urdu.

The basics of digital audio and speech features were explored first, then CTC decoding and the WER metric were implemented by hand, two speech-recognition models were compared, and finally a complete voice pipeline was built and evaluated.

## Topics Covered

- Digital audio: sample rate, amplitude, frequency, the Nyquist limit and aliasing.
- Spectrograms, mel spectrograms and MFCCs.
- Speech recognition with CTC (wav2vec2).
- Speech recognition with an encoder-decoder Transformer (Whisper).
- Word and character error rate (WER, CER) and text normalisation.
- Text-to-speech: acoustic models, vocoders and end-to-end VITS (MMS-TTS).
- Building and timing a speech → text → reply → speech pipeline.

## Practice Files

| File | What it covers |
|---|---|
| `speech_common.py` | Helper: model storage on D:, UTF-8 output for Urdu, and loading LibriSpeech test recordings. |
| `audio_basics.py` | Generating tones, a chord and a chirp; writing WAV files; aliasing demonstrated. |
| `spectrograms_mfcc.py` | Waveform → spectrogram → mel spectrogram → MFCCs for a real recording, plotted. |
| `ctc_decoding.py` | Greedy CTC decoding with blanks, and the CTC loss for right and wrong texts. |
| `wer_metric.py` | WER by edit distance, checked against the `jiwer` library; CER. |
| `stt_models.py` | wav2vec2 and Whisper transcribing the same recordings. |
| `tts_mms.py` | English and Urdu speech generated with MMS-TTS. |

Generated audio and plots are saved in `outputs/`.

## Practical Project – Voice Pipeline

A speech-to-text → text processing → text-to-speech pipeline in English and Urdu, with WER measured on small test sets. See `Voice_Pipeline/README.md` for setup and run order.

### Project Workflow

1. Loading audio and resampling to 16 kHz.
2. Transcribing with Whisper-small in the chosen language.
3. Detecting the intent and composing a reply in the same language.
4. Speaking the reply with the MMS-TTS voice for that language.
5. Measuring WER on 73 English recordings (Whisper vs wav2vec2) and an Urdu round trip.

### Results

| Test | WER | CER |
|---|---:|---:|
| English – Whisper-small | 6.2% | 2.6% |
| English – wav2vec2 | 5.5% | 1.7% |
| Urdu – Whisper-small (round trip) | 36.2% | 14.1% |

## Tools & Libraries

- Python
- PyTorch
- Hugging Face Transformers and Datasets
- Librosa
- SoundFile
- jiwer

## Key Learning Outcomes

- Understood how sound becomes numbers and why 16 kHz suffices for speech.
- Learned how spectrograms and mel features turn audio into model inputs.
- Implemented CTC decoding and understood how CTC avoids frame-level labels.
- Compared a CTC model with an encoder-decoder model on accuracy and speed.
- Learned how WER is computed and why text normalisation matters.
- Generated speech in English and Urdu with an end-to-end TTS model.
- Built a working bilingual voice pipeline and found a real bug by testing it end to end.

## Weekly Summary

Learned the full speech stack from audio samples to Transformers. Both recognisers transcribe clean English with about 6% WER; Whisper also handles Urdu, where a TTS round trip gives 36% WER but only 14% CER. The bilingual voice pipeline understands and answers spoken questions in both languages on a CPU.
