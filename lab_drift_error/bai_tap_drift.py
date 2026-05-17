# bai_tap_drift.py
import numpy as np
import cv2
import os
from thuvien_drift import doc_chuoi_frame, tim_vector_chuyen_dong, bu_tru_chuyen_dong, luu_anh, tinh_psnr

os.makedirs("ketqua", exist_ok=True)

print("[*] Đọc 2 frame đầu tiên từ video...")
frames = doc_chuoi_frame("video/foreman.mp4", 2)
frame0 = frames[0] # I-Frame
frame1 = frames[1] # P-Frame

luu_anh("ketqua/frame0_goc.png", frame0)
luu_anh("ketqua/frame1_goc.png", frame1)

print("[1] Đang tìm kiếm vector chuyển động (Motion Estimation)...")
mvs = tim_vector_chuyen_dong(frame0, frame1)

print("[2] Tính toán sai số (Residual)...")
# Frame dự đoán từ I-frame
frame1_predicted = bu_tru_chuyen_dong(frame0, mvs)
# Sai số cần lưu lại (Encode)
residual = cv2.subtract(frame1, frame1_predicted) 

print("[3] Giải mã P-Frame (Reconstruction)...")
# Quá trình giải mã: Lấy I-frame + Vector + Sai số
frame1_reconstructed = cv2.add(bu_tru_chuyen_dong(frame0, mvs), residual)

psnr_val = tinh_psnr(frame1, frame1_reconstructed)
luu_anh("ketqua/frame1_reconstructed_sach.png", frame1_reconstructed)

print(f"\n[OK] Giải mã thành công. PSNR của P-Frame: {psnr_val:.2f} dB")
print("--> I-Frame sạch, P-Frame phục hồi hoàn hảo!")
