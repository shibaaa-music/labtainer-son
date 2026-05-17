# can_thiep_drift.py
import numpy as np
import cv2
import os
from thuvien_drift import doc_chuoi_frame, tim_vector_chuyen_dong, bu_tru_chuyen_dong, luu_anh, tinh_psnr

print("[*] BẮT ĐẦU MÔ PHỎNG DRIFT ERROR")
frames = doc_chuoi_frame("video/foreman.mp4", 5)

# BƯỚC 1: Encode video gốc (Lưu lại Vectors và Residuals của chuỗi 5 frame)
print("[1] Đang mã hóa chuỗi 5 frames...")
mvs_list = []
residual_list = []
for i in range(1, 5):
    mvs = tim_vector_chuyen_dong(frames[i-1], frames[i])
    predicted = bu_tru_chuyen_dong(frames[i-1], mvs)
    residual = cv2.subtract(frames[i], predicted)
    mvs_list.append(mvs)
    residual_list.append(residual)

# BƯỚC 2: Gây lỗi vào I-Frame (Giả lập việc giấu tin làm hỏng block)
print("[2] Can thiệp thô bạo vào I-Frame (Frame 0)...")
frame0_loi = frames[0].copy()
# Cố tình vẽ một hình vuông đen xì (làm hỏng hệ số DC) ở giữa mặt nhân vật
cv2.rectangle(frame0_loi, (120, 120), (140, 140), 0, -1)
luu_anh("ketqua/frame0_bi_loi.png", frame0_loi)

# BƯỚC 3: Giải mã chuỗi P-Frame dựa trên I-Frame BỊ LỖI
print("[3] Đang giải mã video...")
frames_reconstructed = [frame0_loi]

for i in range(1, 5):
    # Dùng frame LỖI trước đó để nội suy frame tiếp theo (Lây lan)
    ref_frame = frames_reconstructed[i-1]
    predicted = bu_tru_chuyen_dong(ref_frame, mvs_list[i-1])
    reconstructed = cv2.add(predicted, residual_list[i-1])
    
    frames_reconstructed.append(reconstructed)
    luu_anh(f"ketqua/frame{i}_drift.png", reconstructed)
    
    psnr_val = tinh_psnr(frames[i], reconstructed)
    print(f"    -> Frame {i} (P-Frame) | PSNR: {psnr_val:.2f} dB")

print("\n[!] QUAN SÁT HIỆN TƯỢNG:")
print("- Mở ảnh frame1_drift.png đến frame4_drift.png.")
print("- Bạn sẽ thấy cục nhiễu đen ban đầu bị 'kéo lê' theo hướng chuyển động của khuôn mặt.")
print("- Đây chính là Drift Error - Kẻ thù số 1 của video steganography!")
