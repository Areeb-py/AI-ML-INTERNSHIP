"""Thin wrappers around the speech models so the other scripts stay short."""
import config  # sets HF_HOME first

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import (
    AutoTokenizer,
    VitsModel,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


def load_audio(path):
    """Read a WAV/FLAC file, mix it to mono and resample it to 16 kHz."""
    audio, rate = sf.read(str(path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != config.SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=config.SAMPLE_RATE)
    return audio


class WhisperSTT:
    """Encoder-decoder speech recognition; handles English and Urdu."""

    def __init__(self, name=config.WHISPER_MODEL):
        self.processor = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name).eval()

    def transcribe(self, audio, language="en"):
        features = self.processor(audio, sampling_rate=config.SAMPLE_RATE,
                                  return_tensors="pt").input_features
        with torch.no_grad():
            tokens = self.model.generate(
                features,
                language=config.WHISPER_LANGUAGE[language],
                task="transcribe",
            )
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


class Wav2Vec2STT:
    """CTC speech recognition; English only."""

    def __init__(self, name=config.WAV2VEC2_MODEL):
        self.processor = Wav2Vec2Processor.from_pretrained(name)
        self.model = Wav2Vec2ForCTC.from_pretrained(name).eval()

    def transcribe(self, audio, language="en"):
        values = self.processor(audio, sampling_rate=config.SAMPLE_RATE,
                                return_tensors="pt").input_values
        with torch.no_grad():
            ids = self.model(values).logits.argmax(dim=-1)
        return self.processor.batch_decode(ids)[0].strip()


class MMSTTS:
    """End-to-end text-to-speech (VITS) for one language."""

    def __init__(self, language):
        name = config.TTS_MODELS[language]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = VitsModel.from_pretrained(name).eval()
        self.sample_rate = self.model.config.sampling_rate

    def speak(self, text, seed=0):
        inputs = self.tokenizer(text, return_tensors="pt")
        torch.manual_seed(seed)
        with torch.no_grad():
            waveform = self.model(**inputs).waveform[0].numpy()
        return waveform.astype(np.float32)

    def speak_to_file(self, text, path):
        waveform = self.speak(text)
        sf.write(str(path), waveform, self.sample_rate)
        return len(waveform) / self.sample_rate
