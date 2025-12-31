# dothi.py
# ==========================================================
# VẼ ĐỒ THỊ PHÂN TÍCH TÁCH GIỌNG NÓI
# ==========================================================

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def load_audio(path):
    y, sr = librosa.load(path, sr=16000)
    return y, sr

def plot_waveform(y, sr, title):
    t = np.linspace(0, len(y) / sr, len(y))
    plt.plot(t, y, linewidth=0.8)
    plt.title(title)
    plt.xlabel("Thời gian (giây)")
    plt.ylabel("Biên độ")
    plt.grid(alpha=0.3)

def plot_spectrogram(y, sr, title):
    # ví dụ: spectrogram cho thấy năng lượng theo tần số
    S = librosa.stft(y, n_fft=1024, hop_length=256)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)

    librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=256,
        x_axis="time",
        y_axis="hz"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)

def plot_pca(y, sr):
    # ví dụ: MFCC là vân tay giọng nói
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20).T
    mfcc = StandardScaler().fit_transform(mfcc)

    Xp = PCA(n_components=2).fit_transform(mfcc)

    plt.figure(figsize=(6, 6))
    plt.scatter(Xp[:, 0], Xp[:, 1], s=5, alpha=0.6)
    plt.title("PCA 2D – Không gian đặc trưng MFCC")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_all(original, spk1, spk2):
    y, sr = load_audio(original)
    y1, _ = load_audio(spk1)
    y2, _ = load_audio(spk2)

    # ===== WAVEFORM =====
    plt.figure(figsize=(14, 7))
    plt.subplot(3, 1, 1)
    plot_waveform(y, sr, "Âm thanh gốc")

    plt.subplot(3, 1, 2)
    plot_waveform(y1, sr, "Speaker A – Sau khi tách")

    plt.subplot(3, 1, 3)
    plot_waveform(y2, sr, "Speaker B – Sau khi tách")
    plt.tight_layout()
    plt.show()

    # ===== SPECTROGRAM =====
    plt.figure(figsize=(14, 7))
    plt.subplot(3, 1, 1)
    plot_spectrogram(y, sr, "Spectrogram – Âm thanh gốc")

    plt.subplot(3, 1, 2)
    plot_spectrogram(y1, sr, "Spectrogram – Speaker A")

    plt.subplot(3, 1, 3)
    plot_spectrogram(y2, sr, "Spectrogram – Speaker B")
    plt.tight_layout()
    plt.show()

    # ===== PCA =====
    plot_pca(y, sr)
