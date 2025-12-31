import os
import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
import webrtcvad

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import SpectralClustering
from sklearn.neural_network import MLPClassifier

from scipy.ndimage import median_filter
import warnings

warnings.filterwarnings("ignore")

# =========================
# CẤU HÌNH HỆ THỐNG
# =========================
OUTPUT_DIR = "output"
TMP_WAV = "tmp.wav"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOG TIỆN DỤNG
# =========================
def log(msg):
    return f"• {msg}"

# =========================
# ĐỌC WAV CHO VAD
# =========================
def read_wave(path):
    with open(path, 'rb') as wf:
        wf.seek(44)  # Bỏ header WAV
        data = wf.read()
    return data

# =========================
# CẮT FRAME ÂM THANH
# =========================
def frame_generator(frame_duration_ms, audio, sample_rate):
    n = int(sample_rate * frame_duration_ms / 1000.0 * 2)
    offset = 0
    while offset + n < len(audio):
        yield audio[offset:offset + n]
        offset += n

# =========================
# VAD – LỌC VÙNG CÓ GIỌNG NÓI
# =========================
def vad_collector(sample_rate, frame_duration_ms, padding_duration_ms, vad, frames):
    num_padding_frames = int(padding_duration_ms / frame_duration_ms)
    ring_buffer = []
    triggered = False
    voiced_frames = []

    for frame in frames:
        is_speech = vad.is_speech(frame, sample_rate)

        if not triggered:
            ring_buffer.append((frame, is_speech))
            if len(ring_buffer) > num_padding_frames:
                ring_buffer.pop(0)

            if sum(f[1] for f in ring_buffer) > 0.8 * len(ring_buffer):
                triggered = True
                for f, _ in ring_buffer:
                    voiced_frames.append(f)
                ring_buffer = []
        else:
            voiced_frames.append(frame)
            ring_buffer.append((frame, is_speech))

            if len(ring_buffer) > num_padding_frames:
                ring_buffer.pop(0)

            if sum(f[1] for f in ring_buffer) < 0.1 * len(ring_buffer):
                triggered = False
                yield b"".join(voiced_frames)
                ring_buffer = []
                voiced_frames = []

    if voiced_frames:
        yield b"".join(voiced_frames)

# ======================================================
# TRÍCH XUẤT ĐẶC TRƯNG GIỌNG NÓI (TỐI ƯU TIẾNG VIỆT)
# ======================================================
def extract_deep_features(y, sr):
    """
    Speaker-Oriented Feature Extraction
    Mỗi frame ~32ms
    """

    # 1. MFCC – VÂN TAY GIỌNG
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    # 2. ĐỘNG HỌC GIỌNG
    delta_1 = librosa.feature.delta(mfcc)
    delta_2 = librosa.feature.delta(mfcc, order=2)

    # 3. CAO ĐỘ – THANH ĐIỆU TIẾNG VIỆT
    f0, _, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7")
    )
    f0 = np.nan_to_num(f0)

    # 4. NĂNG LƯỢNG – CƯỜNG ĐỘ NÓI
    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)

    # 5. HÌNH DẠNG PHỔ – MÀU GIỌNG
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    # 6. TƯƠNG PHẢN PHỔ – GIỌNG MŨI / GIỌNG DÀY
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    # 7. HARMONIC – MÀU THANH QUẢN
    harmonic = librosa.effects.harmonic(y)
    tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)

    # 8. ĐỒNG BỘ SỐ FRAME
    min_len = min(
        mfcc.shape[1],
        rms.shape[1],
        len(f0)
    )

    def cut(x):
        return x[:, :min_len]

    # 9. GHÉP TOÀN BỘ ĐẶC TRƯNG
    features = np.concatenate([
        cut(mfcc),
        cut(delta_1),
        cut(delta_2),
        f0[:min_len][None, :],
        cut(rms),
        cut(zcr),
        cut(centroid),
        cut(bandwidth),
        cut(rolloff),
        cut(contrast),
        cut(tonnetz)
    ], axis=0)

    return features.T

# ======================================================
# GÁN ÂM ĐUÔI AN TOÀN – TRÁNH LẤN GIỌNG
# ======================================================
def safe_tail_extension(labels, extension_frames=15):
    new_labels = labels.copy()
    n = len(labels)

    for i in range(n - 1):
        cur = new_labels[i]
        if cur == -1:
            continue

        for k in range(1, extension_frames + 1):
            if i + k >= n:
                break

            nxt = labels[i + k]

            if nxt == -1:
                new_labels[i + k] = cur
            elif nxt != cur:
                break

    return new_labels

# ======================================================
# PIPELINE DIARIZATION CHÍNH
# ======================================================
def diarization(audio_path):
    logs = []

    try:
        logs.append(log("Bắt đầu xử lý giọng nói tiếng Việt..."))

        # 1. LOAD + KHỬ NHIỄU
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        y_clean = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.8)
        sf.write(TMP_WAV, y_clean, sr, subtype="PCM_16")

        # 2. VAD
        vad = webrtcvad.Vad(1)
        frames = frame_generator(30, read_wave(TMP_WAV), sr)
        segments = list(vad_collector(sr, 30, 500, vad, frames))

        if not segments:
            return {"status": "one", "logs": logs + [log("Không phát hiện giọng nói.")]}

        voiced = np.frombuffer(b"".join(segments), dtype=np.int16).astype(np.float32) / 32768

        # 3. FEATURE + PCA
        X = extract_deep_features(voiced, sr)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        Xp = PCA(n_components=0.95).fit_transform(Xs)

        # 4. CLUSTER KHỞI TẠO
        init_labels = SpectralClustering(
            n_clusters=2,
            affinity="nearest_neighbors",
            random_state=42
        ).fit_predict(Xp)

        # 5. NEURAL REFINEMENT
        logs.append(log("Huấn luyện Neural Network..."))
        clf = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=600, random_state=42)
        clf.fit(Xs, init_labels)

        # 6. PHÂN LOẠI TOÀN BỘ FILE
        X_full = extract_deep_features(y, sr)
        X_full = scaler.transform(X_full)

        probs = clf.predict_proba(X_full)
        labels = clf.predict(X_full)
        labels[np.max(probs, axis=1) < 0.60] = -1

        # 7. LÀM MỊN & GIỮ ÂM ĐUÔI
        labels = median_filter(labels, size=17)
        labels = safe_tail_extension(labels)
        labels = median_filter(labels, size=5)

        # 8. GHI FILE KẾT QUẢ
        a1 = np.zeros_like(y)
        a2 = np.zeros_like(y)
        hop = 512

        for i, lb in enumerate(labels):
            s, e = i * hop, i * hop + hop
            if e > len(y):
                break
            if lb == 0:
                a1[s:e] = y[s:e]
            elif lb == 1:
                a2[s:e] = y[s:e]

        p1 = f"{OUTPUT_DIR}/Speaker_1.wav"
        p2 = f"{OUTPUT_DIR}/Speaker_2.wav"

        sf.write(p1, a1, sr)
        sf.write(p2, a2, sr)

        logs.append(log("Hoàn tất tách giọng nói."))

        return {
            "status": "ok",
            "input_file": audio_path,
            "files": [p1, p2],
            "logs": logs
        }

    except Exception as e:
        logs.append(log(f"Lỗi: {e}"))
        raise e
