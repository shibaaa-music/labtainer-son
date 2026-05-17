import numpy as np
import cv2
import os
from thuvien_stego import doc_frame_gray

os.makedirs("video", exist_ok=True)
# Đọc video sạch
clean_frame = doc_frame_gray("video/clean.mp4")
h, w = clean_frame.shape

stego_frame = np.zeros_like(clean_frame, dtype=np.float32)

# Nhúng tin bằng LSB Matching trên hệ số AC(4,4)
for i in range(0, h, 8):
    for j in range(0, w, 8):
        block = clean_frame[i:i+8, j:j+8]
        dct = cv2.dct(np.float32(block))
        
        # Mô phỏng nhúng bit ngẫu nhiên (0 hoặc 1) vào LSB của AC(4,4)
        bit_giau = np.random.randint(0, 2)
        ac_val = int(np.round(dct[4, 4]))
        
        # Kỹ thuật LSB Replacement gây ra hiệu ứng Step-effect
        if ac_val % 2 != bit_giau:
            if ac_val > 0: ac_val -= 1
            else: ac_val += 1
            
        dct[4, 4] = ac_val
        stego_frame[i:i+8, j:j+8] = cv2.idct(dct)

stego_frame = np.clip(stego_frame, 0, 255).astype(np.uint8)
cv2.imwrite("video/evidence.png", stego_frame)
print("[+] Đã tạo file video/evidence.png có chứa dữ liệu ẩn để làm bài Lab.")
