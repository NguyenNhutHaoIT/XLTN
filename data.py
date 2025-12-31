import pyttsx3
from pydub import AudioSegment
import os

# =========================
# KHỞI TẠO TTS
# =========================
engine = pyttsx3.init()

voices = engine.getProperty('voices')

# Thử tách giọng nam / nữ
voice_male = None
voice_female = None

for v in voices:
    name = v.name.lower()
    if "male" in name or "nam" in name:
        voice_male = v.id
    if "female" in name or "nu" in name or "woman" in name:
        voice_female = v.id

# Nếu hệ thống không phân biệt được thì lấy 2 giọng khác nhau
if voice_male is None or voice_female is None:
    voice_male = voices[0].id
    voice_female = voices[1].id

# =========================
# NỘI DUNG HỘI THOẠI (20 CÂU)
# =========================
dialogue = [
    ("male", "Bạn nghĩ trí tuệ nhân tạo đang thay đổi thế giới như thế nào?"),
    ("female", "Mình nghĩ AI đang ảnh hưởng rất mạnh đến giáo dục và y tế."),
    ("male", "Đúng vậy, đặc biệt là trong việc phân tích dữ liệu lớn."),
    ("female", "AI giúp con người đưa ra quyết định nhanh và chính xác hơn."),
    ("male", "Nhưng nhiều người lo ngại AI sẽ thay thế con người."),
    ("female", "Theo mình, AI chỉ hỗ trợ chứ không thay thế hoàn toàn."),
    ("male", "Trong lập trình, AI đang giúp sinh viên học tốt hơn."),
    ("female", "Các hệ thống chatbot là ví dụ rất rõ ràng."),
    ("male", "Bạn có nghĩ AI có thể sáng tạo không?"),
    ("female", "AI có thể tạo nội dung, nhưng cảm xúc vẫn là của con người."),
    ("male", "Ở Việt Nam, AI đang được ứng dụng ngày càng nhiều."),
    ("female", "Đặc biệt trong nhận dạng khuôn mặt và giọng nói."),
    ("male", "Xử lý tiếng nói là một lĩnh vực rất thú vị."),
    ("female", "Nó giúp máy tính hiểu được con người."),
    ("male", "Các trợ lý ảo đang ngày càng thông minh."),
    ("female", "Nhưng vẫn cần cải thiện khả năng hiểu ngữ cảnh."),
    ("male", "Trong tương lai, AI sẽ gắn liền với cuộc sống."),
    ("female", "Điều quan trọng là sử dụng AI một cách có trách nhiệm."),
    ("male", "Mình hoàn toàn đồng ý với quan điểm đó."),
    ("female", "AI nên phục vụ con người, không phải ngược lại.")
]

# =========================
# TẠO FILE WAV RIÊNG CHO TỪNG CÂU
# =========================
temp_files = []

for i, (speaker, text) in enumerate(dialogue):
    filename = f"temp_{i}.wav"

    if speaker == "male":
        engine.setProperty('voice', voice_male)
    else:
        engine.setProperty('voice', voice_female)

    engine.save_to_file(text, filename)
    engine.runAndWait()

    temp_files.append(filename)

# =========================
# GHÉP THÀNH 1 FILE input.wav
# =========================
final_audio = AudioSegment.silent(duration=500)

for f in temp_files:
    audio = AudioSegment.from_wav(f)
    final_audio += audio + AudioSegment.silent(duration=300)

final_audio.export("input.wav", format="wav")

# =========================
# DỌN FILE TẠM
# =========================
for f in temp_files:
    os.remove(f)

print("✅ Đã tạo xong file input.wav (2 giọng nói luân phiên)")
