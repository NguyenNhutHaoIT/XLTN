import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import threading
import pygame
import os
import soundfile as sf
import librosa
import numpy as np

from be import diarization
from dothi import plot_all

# --- CẤU HÌNH THEME ---
THEME = {
    "bg": "#0D0D0D",
    "panel": "#1A1A1A",
    "primary": "#7C4DFF",
    "secondary": "#00E5FF",
    "text": "#FFFFFF",
    "subtext": "#B0B0B0",
    "track_bg": "#2C2C2C"
}

class StudioPlayer(tk.Frame):
    """Trình phát nhạc + waveform chạy theo thời gian"""

    def __init__(self, parent, file_path, label, color):
        super().__init__(parent, bg=THEME["track_bg"], pady=5, padx=5)
        self.file_path = file_path
        self.duration = self.get_len(file_path)
        self.playing = False
        self.color = color
        self.pack(fill="x", pady=6, padx=10)

        # Load audio cho waveform
        self.y, self.sr = librosa.load(file_path, sr=44100, mono=True)

        header = tk.Frame(self, bg=THEME["track_bg"])
        header.pack(fill="x", pady=(0, 5))

        tk.Label(header, text="█", fg=color, bg=THEME["track_bg"]).pack(side="left", padx=(5, 5))
        tk.Label(header, text=label, fg="white", bg=THEME["track_bg"],
                 font=("Segoe UI", 10, "bold")).pack(side="left")

        btns = tk.Frame(header, bg=THEME["track_bg"])
        btns.pack(side="right")

        self.btn_play = tk.Button(
            btns, text="▶", command=self.toggle_play,
            bg=color, fg="black", font=("Arial", 10, "bold"),
            relief="flat", width=4
        )
        self.btn_play.pack(side="left", padx=2)

        tk.Button(
            btns, text="⏹", command=self.stop,
            bg="#333", fg="white", font=("Arial", 10),
            relief="flat", width=4
        ).pack(side="left", padx=2)

        # ===== WAVEFORM =====
        self.canvas = tk.Canvas(self, height=60, bg="#111", highlightthickness=0)
        self.canvas.pack(fill="x", padx=5, pady=4)
        self.draw_waveform()

        seek_frame = tk.Frame(self, bg=THEME["track_bg"])
        seek_frame.pack(fill="x", padx=5)

        self.var_seek = tk.DoubleVar()
        self.slider = ttk.Scale(
            seek_frame, from_=0, to=self.duration,
            orient="horizontal", variable=self.var_seek,
            command=self.on_seek
        )
        self.slider.pack(side="left", fill="x", expand=True)

        self.lbl_time = tk.Label(
            seek_frame,
            text=f"00:00 / {self.fmt(self.duration)}",
            fg=THEME["subtext"], bg=THEME["track_bg"],
            font=("Consolas", 9)
        )
        self.lbl_time.pack(side="right", padx=(10, 0))

    def get_len(self, path):
        try:
            return sf.info(path).duration
        except:
            return 0

    def fmt(self, s):
        m, s = divmod(int(s), 60)
        return f"{m:02d}:{s:02d}"

    # ===== DRAW WAVEFORM =====
    def draw_waveform(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width() or 800
        h = 60
        mid = h // 2

        samples = self.y[:: max(1, len(self.y) // w)]
        samples = samples / (np.max(np.abs(samples)) + 1e-6)

        for i, v in enumerate(samples[:w]):
            x = i
            y1 = mid - v * mid
            y2 = mid + v * mid
            self.canvas.create_line(x, y1, x, y2, fill="#555")

        self.playhead = self.canvas.create_line(0, 0, 0, h, fill=self.color, width=2)

    def toggle_play(self):
        if not self.playing:
            pygame.mixer.music.load(self.file_path)
            pygame.mixer.music.play(start=self.var_seek.get())
            self.playing = True
            self.btn_play.config(text="⏸")
            self.monitor_playback()
        else:
            pygame.mixer.music.pause()
            self.playing = False
            self.btn_play.config(text="▶")

    def stop(self):
        pygame.mixer.music.stop()
        self.playing = False
        self.btn_play.config(text="▶")
        self.var_seek.set(0)
        self.canvas.coords(self.playhead, 0, 0, 0, 60)
        self.lbl_time.config(text=f"00:00 / {self.fmt(self.duration)}")

    def on_seek(self, val):
        if self.playing:
            pygame.mixer.music.play(start=float(val))

    def monitor_playback(self):
        if not self.playing:
            return

        pos = pygame.mixer.music.get_pos()
        if pos >= 0:
            curr = pos / 1000
            self.var_seek.set(curr)
            self.lbl_time.config(text=f"{self.fmt(curr)} / {self.fmt(self.duration)}")

            w = self.canvas.winfo_width()
            x = int((curr / self.duration) * w)
            self.canvas.coords(self.playhead, x, 0, x, 60)

        if pygame.mixer.music.get_busy():
            self.after(40, self.monitor_playback)
        else:
            self.stop()




class App:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Audio Separator - WAV Edition")
        self.root.geometry("900x850")
        self.root.configure(bg=THEME["bg"])

        pygame.mixer.init(frequency=44100)

        self.audio_path = None
        self.result = None     # <<< THÊM (lưu kết quả tách)

        tk.Label(
            root, text="NEURAL VOICE SEPARATION",
            fg=THEME["primary"], bg=THEME["bg"],
            font=("Segoe UI", 22, "bold")
        ).pack(pady=20)

        ctrl_frame = tk.Frame(root, bg=THEME["bg"])
        ctrl_frame.pack(pady=10)

        self.btn_open = tk.Button(
            ctrl_frame, text="📂 OPEN AUDIO",
            command=self.open_file,
            bg="#333", fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=20, pady=10
        )
        self.btn_open.pack(side="left", padx=10)

        self.btn_run = tk.Button(
            ctrl_frame, text="🚀 START AI PROCESS",
            command=self.process,
            bg=THEME["primary"], fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=20, pady=10
        )
        self.btn_run.pack(side="left", padx=10)

        # >>> NÚT ĐỒ THỊ (THÊM)
        self.btn_plot = tk.Button(
            ctrl_frame, text="📊 PLOT GRAPH",
            command=self.show_plot,
            bg="#444", fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=20, pady=10
        )
        self.btn_plot.pack(side="left", padx=10)

        self.log_area = scrolledtext.ScrolledText(
            root, height=10, bg="#111", fg="#0f0",
            font=("Consolas", 9), relief="flat"
        )
        self.log_area.pack(fill="x", padx=20, pady=15)

        tk.Label(
            root, text="OUTPUT TRACKS:",
            fg=THEME["subtext"], bg=THEME["bg"],
            font=("Segoe UI", 10, "bold"),
            anchor="w"
        ).pack(fill="x", padx=20)

        self.output_frame = tk.Frame(root, bg=THEME["bg"])
        self.output_frame.pack(fill="both", expand=True, padx=10)

    def log(self, txt):
        self.log_area.insert(tk.END, ">> " + txt + "\n")
        self.log_area.see(tk.END)

    def open_file(self):
        f = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.mp3 *.m4a *.flac")]
        )
        if f:
            self.audio_path = f
            self.result = None    # ví dụ: reset khi chọn file mới
            self.log(f"Loaded: {os.path.basename(f)}")

            for w in self.output_frame.winfo_children():
                w.destroy()

    def process(self):
        if not self.audio_path:
            return

        self.btn_run.config(state="disabled", text="PROCESSING...")
        pygame.mixer.music.stop()

        for w in self.output_frame.winfo_children():
            w.destroy()

        threading.Thread(target=self.run_thread, daemon=True).start()

    def run_thread(self):
        try:
            self.result = diarization(self.audio_path)

            for l in self.result["logs"]:
                self.log(l.replace("• ", ""))

            if self.result["status"] == "one":
                StudioPlayer(
                    self.output_frame,
                    self.audio_path,
                    "ORIGINAL / SINGLE VOICE",
                    THEME["secondary"]
                )
            else:
                StudioPlayer(self.output_frame, self.audio_path,
                              "ORIGINAL MIX (INPUT)", "#555")
                StudioPlayer(self.output_frame, self.result["files"][0],
                              "SPEAKER A (ISOLATED)", THEME["secondary"])
                StudioPlayer(self.output_frame, self.result["files"][1],
                              "SPEAKER B (ISOLATED)", THEME["primary"])

        except Exception as e:
            self.log(f"Error: {e}")
            messagebox.showerror("Error", str(e))
        finally:
            self.btn_run.config(state="normal", text="🚀 START AI PROCESS")

    def show_plot(self):
        # ví dụ: chỉ vẽ khi đã tách xong
        if not self.result or self.result["status"] != "ok":
            messagebox.showinfo("Info", "Chưa có kết quả để vẽ đồ thị.")
            return

        plot_all(
            self.audio_path,
            self.result["files"][0],
            self.result["files"][1]
        )      