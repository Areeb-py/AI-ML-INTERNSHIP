"""From waveform to the features speech models actually use.

waveform -> spectrogram (which frequencies, when) -> mel spectrogram
(frequencies spaced like human hearing) -> MFCCs (a compact summary).
"""
import matplotlib
matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from speech_common import OUTPUT_DIR, load_librispeech_samples

sample = load_librispeech_samples(1)[0]
audio, rate = sample["audio"], sample["rate"]

print("Transcript:", sample["text"])
print(f"Duration: {len(audio) / rate:.2f} s  ({len(audio)} samples at {rate} Hz)")

# Short-Time Fourier Transform: cut the audio into short overlapping windows
# (25 ms, every 10 ms) and measure the frequencies inside each window.
n_fft, hop = 400, 160                       # 400 samples = 25 ms, 160 = 10 ms
stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
spectrogram_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
print("\nSpectrogram:", spectrogram_db.shape, "(frequency bins, time frames)")

# Mel spectrogram: group frequencies into 80 bands spaced like human hearing
# (fine detail at low pitches, coarse at high pitches). Whisper uses exactly this.
mel = librosa.feature.melspectrogram(y=audio, sr=rate, n_fft=n_fft, hop_length=hop, n_mels=80)
mel_db = librosa.power_to_db(mel, ref=np.max)
print("Mel spectrogram:", mel_db.shape, "(80 mel bands, time frames)")

# MFCCs: a further-compressed description of the spectrum's shape (13 numbers per frame)
mfcc = librosa.feature.mfcc(y=audio, sr=rate, n_mfcc=13, n_fft=n_fft, hop_length=hop)
print("MFCCs:", mfcc.shape, "(13 coefficients, time frames)")
print(f"Frames per second: {rate / hop:.0f}")

figure, axes = plt.subplots(4, 1, figsize=(11, 11))
librosa.display.waveshow(audio, sr=rate, ax=axes[0])
axes[0].set_title("Waveform")
librosa.display.specshow(spectrogram_db, sr=rate, hop_length=hop, x_axis="time", y_axis="hz", ax=axes[1])
axes[1].set_title("Spectrogram (dB)")
librosa.display.specshow(mel_db, sr=rate, hop_length=hop, x_axis="time", y_axis="mel", ax=axes[2])
axes[2].set_title("Mel spectrogram, 80 bands (dB)")
librosa.display.specshow(mfcc, sr=rate, hop_length=hop, x_axis="time", ax=axes[3])
axes[3].set_title("MFCCs (13 coefficients)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "speech_features.png", dpi=120)
print("\nSaved speech_features.png")
