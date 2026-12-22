"""PCM16 silence contract shared by the onboard bridge and Brain, before AGC."""
import math

RMS_PCM16 = 0.0008 * 32768
PEAK_PCM16 = 0.002 * 32768


def speech_gate(samples, sr, min_rms=RMS_PCM16):
    import numpy as np

    x = samples - float(np.mean(samples))
    alpha = 1.0 / (1.0 + 2 * math.pi * 80 / sr)
    try:
        from scipy.signal import lfilter
        x = lfilter([alpha, -alpha], [1., -alpha], x).astype(np.float32)
    except ImportError:
        y = prev = 0.
        for i, value in enumerate(x.tolist()):
            y = alpha * (y + value - prev)
            prev, x[i] = value, y
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    return x, rms, peak, rms * 32768 < min_rms or peak * 32768 < PEAK_PCM16
