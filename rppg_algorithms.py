import numpy as np
from scipy.signal import butter, filtfilt, detrend

TARGET_FS = 30.0


class RPPGAlgorithms:
    @staticmethod
    def butter_bandpass(low, high, fs, order=4):
        ny = 0.5 * fs
        low_n, high_n = low / ny, high / ny
        b, a = butter(order, [low_n, high_n], btype='band')
        return b, a

    @staticmethod
    def bandpass_filter(data, fs, min_bpm=40, max_bpm=200):
        detrended = detrend(data)
        b, a = RPPGAlgorithms.butter_bandpass(min_bpm / 60, max_bpm / 60, fs)
        return filtfilt(b, a, detrended)

    @staticmethod
    def estimate_hr_fft(signal, fs, min_bpm=40, max_bpm=200):
        N = len(signal)
        # Zero-pad 8x: a 10 s window otherwise gives 0.1 Hz (6 BPM) bins.
        nfft = 8 * N
        freqs = np.fft.rfftfreq(nfft, d=1 / fs)
        ps = np.abs(np.fft.rfft(signal * np.hamming(N), n=nfft)) ** 2

        min_hz, max_hz = min_bpm / 60.0, max_bpm / 60.0
        idx = np.where((freqs >= min_hz) & (freqs <= max_hz))[0]
        if idx.size == 0:
            return None

        return freqs[idx[np.argmax(ps[idx])]] * 60.0

    @staticmethod
    def resample_signal(timestamps, signal, target_fs=TARGET_FS):
        """Refits the jittery webcam samples onto an even target_fs time grid."""
        timestamps = np.asarray(timestamps) - timestamps[0]
        even_times = np.arange(0, timestamps[-1], 1.0 / target_fs)
        return np.interp(even_times, timestamps, signal)

    @staticmethod
    def process_green(rgb_buffer, timestamps):
        """Green method. Returns (bpm, filtered_signal)."""
        green = np.array([x[1] for x in rgb_buffer])
        green = RPPGAlgorithms.resample_signal(timestamps, green)
        green = (green - np.mean(green)) / (np.std(green) + 1e-6)

        filtered = RPPGAlgorithms.bandpass_filter(green, TARGET_FS)
        return RPPGAlgorithms.estimate_hr_fft(filtered, TARGET_FS), filtered

    @staticmethod
    def process_chrom(rgb_buffer, timestamps):
        """CHROM (de Haan & Jeanne, 2013). Returns (bpm, filtered_signal)."""
        data = np.array(rgb_buffer)  # columns are B, G, R
        # Normalize each channel by its mean so the projection cancels
        # intensity/specular changes that hit all channels equally.
        norm = data / (data.mean(axis=0) + 1e-6)
        Bn, Gn, Rn = norm[:, 0], norm[:, 1], norm[:, 2]

        X = 3 * Rn - 2 * Gn
        Y = 1.5 * Rn + Gn - 1.5 * Bn

        # Filter first, then compute alpha on the pulse band only.
        Xf = RPPGAlgorithms.bandpass_filter(RPPGAlgorithms.resample_signal(timestamps, X), TARGET_FS)
        Yf = RPPGAlgorithms.bandpass_filter(RPPGAlgorithms.resample_signal(timestamps, Y), TARGET_FS)
        alpha = np.std(Xf) / (np.std(Yf) + 1e-6)
        S = Xf - alpha * Yf

        return RPPGAlgorithms.estimate_hr_fft(S, TARGET_FS), S


if __name__ == "__main__":
    # Self-check: synthetic 72 BPM pulse, jittery timestamps, strong common-mode lighting flicker.
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(1 / 36, 1 / 26, 300))
    pulse = np.sin(2 * np.pi * 1.2 * t)
    light = 1 + 0.03 * np.sin(2 * np.pi * 1.6 * t)  # 96 BPM flicker, same on all channels
    base = np.array([100.0, 120.0, 170.0])  # B, G, R skin tone
    signature = np.array([0.33, 0.77, 0.53]) * 0.005  # pulse strength per channel
    clean = base * (1 + signature * pulse[:, None])
    flickering = clean * light[:, None] + rng.normal(0, 0.05, (len(t), 3))

    bpm_c, _ = RPPGAlgorithms.process_chrom(flickering, t)  # CHROM must reject the flicker
    assert abs(bpm_c - 72) < 2, bpm_c
    bpm_g, _ = RPPGAlgorithms.process_green(clean, t)
    assert abs(bpm_g - 72) < 2, bpm_g
    print(f"OK  CHROM={bpm_c:.1f}  GREEN={bpm_g:.1f}  (truth 72)")
