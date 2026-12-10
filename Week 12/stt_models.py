"""Speech-to-text with two different model families on the same recordings.

wav2vec2  - an encoder trained with CTC: one letter prediction per audio frame.
Whisper   - an encoder-decoder (like seq2seq in Week 10) that writes the text
            token by token, trained on 680,000 hours of audio in ~100 languages.
"""
import time

import jiwer
import torch

from speech_common import WAV2VEC2_MODEL, WHISPER_MODEL, load_librispeech_samples
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

samples = load_librispeech_samples(3)

# ---------------------------------------------------------------- wav2vec2
processor = Wav2Vec2Processor.from_pretrained(WAV2VEC2_MODEL)
w2v = Wav2Vec2ForCTC.from_pretrained(WAV2VEC2_MODEL).eval()

# ---------------------------------------------------------------- Whisper
whisper_processor = WhisperProcessor.from_pretrained(WHISPER_MODEL)
whisper = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL).eval()

for number, sample in enumerate(samples, 1):
    audio, reference = sample["audio"], sample["text"]
    seconds = len(audio) / sample["rate"]
    print(f"\n=== Recording {number} ({seconds:.1f} s)")
    print("Reference:", reference)

    # wav2vec2: raw waveform in, letter scores for every 20 ms frame out
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    start = time.perf_counter()
    with torch.no_grad():
        logits = w2v(inputs.input_values).logits            # (1, frames, 32 symbols)
    ids = logits.argmax(dim=-1)                              # greedy CTC
    w2v_text = processor.batch_decode(ids)[0]
    w2v_time = time.perf_counter() - start
    print(f"wav2vec2:  {w2v_text}")
    print(f"           frames={logits.shape[1]}  WER={jiwer.wer(reference.lower(), w2v_text.lower()):.3f}  "
          f"time={w2v_time:.2f}s")

    # Whisper: 80-band log-mel spectrogram in, text tokens generated one at a time
    features = whisper_processor(audio, sampling_rate=16000, return_tensors="pt").input_features
    start = time.perf_counter()
    with torch.no_grad():
        tokens = whisper.generate(features, language="en", task="transcribe")
    whisper_text = whisper_processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    whisper_time = time.perf_counter() - start
    normalised = jiwer.RemovePunctuation()(whisper_text.lower())
    print(f"Whisper:   {whisper_text}")
    print(f"           input={tuple(features.shape)}  WER={jiwer.wer(reference.lower(), normalised):.3f}  "
          f"time={whisper_time:.2f}s")

print("\nwav2vec2 outputs only capital letters and no punctuation; Whisper writes")
print("normal punctuated text, so it is normalised (lower case, no punctuation) before scoring.")
