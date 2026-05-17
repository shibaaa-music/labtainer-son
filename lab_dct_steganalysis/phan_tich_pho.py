import os
import numpy as np
from thuvien_stego import doc_frame_gray, trich_xuat_he_so_ac, ve_bieu_do_histogram

os.makedirs("ketqua", exist_ok=True)

print("[1] Đang đọc chứng cứ và bản đối chiếu...")
frame_clean = doc_frame_gray("video/clean.mp4")
frame_stego = doc_frame_gray("video/evidence.png")

print("[2] Đang trích xuất toàn bộ hệ số AC Mid-band (4,4)...")
ac_clean = trich_xuat_he_so_ac(frame_clean, u=4, v=4)
ac_stego = trich_xuat_he_so_ac(frame_stego, u=4, v=4)

print(f"    -> Đã trích xuất {len(ac_clean)} hệ số từ mỗi frame.")

print("[3] Vẽ biểu đồ phân bố (Histogram)...")
ve_bieu_do_histogram(ac_clean, ac_stego, "ketqua/histogram_so_sanh.png")

print("\n[OK] Đã lưu biểu đồ tại: ketqua/histogram_so_sanh.png")
print("[!] HÃY MỞ ẢNH LÊN VÀ QUAN SÁT HIỆN TƯỢNG BẬC THANG (STEP-EFFECT)")
