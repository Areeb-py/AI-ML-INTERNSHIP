"""Digital audio basics: sampling, amplitude, frequency, and aliasing."""
import numpy as np
import soundfile as sf

from speech_common import OUTPUT_DIR

# Sound is air pressure changing over time. A microphone measures it
# thousands of times per second: the SAMPLE RATE.
sample_rate = 16000          # 16,000 measurements per second (standard for speech)
duration = 2.0               # seconds

t = np.arange(int(sample_rate * duration)) / sample_rate

# A pure tone: a sine wave. 440 Hz is the musical note A.
tone = 0.5 * np.sin(2 * np.pi * 440 * t)

print("Samples:", len(tone), "=", sample_rate, "per second x", duration, "seconds")
print("First 5 samples:", np.round(tone[:5], 4))
print("Value range:", round(tone.min(), 3), "to", round(tone.max(), 3), "(amplitude = loudness)")

# A chord: several frequencies added together
chord = 0.3 * (np.sin(2 * np.pi * 262 * t) + np.sin(2 * np.pi * 330 * t) + np.sin(2 * np.pi * 392 * t))

# A chirp: the frequency rises from 200 Hz to 4,000 Hz
chirp = 0.5 * np.sin(2 * np.pi * (200 * t + (4000 - 200) / (2 * duration) * t ** 2))

for name, signal in [("tone_440hz", tone), ("chord", chord), ("chirp", chirp)]:
    sf.write(OUTPUT_DIR / f"{name}.wav", signal, sample_rate)
print("\nSaved tone_440hz.wav, chord.wav and chirp.wav - open them to listen")

# Reading audio back gives the samples and the sample rate
loaded, rate = sf.read(OUTPUT_DIR / "tone_440hz.wav")
print("Read back:", loaded.shape, "samples at", rate, "Hz")

# NYQUIST: a sample rate can only capture frequencies up to HALF of it.
# Sampling a 7,000 Hz tone at 8,000 Hz makes it appear as a false 1,000 Hz tone (aliasing).
low_rate = 8000
t_low = np.arange(low_rate) / low_rate
high_tone = np.sin(2 * np.pi * 7000 * t_low)
spectrum = np.abs(np.fft.rfft(high_tone))
apparent = np.argmax(spectrum) * low_rate / len(high_tone)
print(f"\nNyquist limit at {low_rate} Hz sampling: {low_rate // 2} Hz")
print(f"A real 7000 Hz tone sampled at {low_rate} Hz looks like: {apparent:.0f} Hz  (aliasing)")

# Why 16 kHz for speech? Most speech information is below 8 kHz.
print("\nCommon sample rates: 8 kHz (telephone), 16 kHz (speech AI), 44.1 kHz (music CDs)")
