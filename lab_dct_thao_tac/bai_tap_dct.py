# bai_tap_dct.py
import numpy as np
import matplotlib.pyplot as plt
from thuvien_dct import doc_frame_tu_video, chia_block_8x8, dct_2d

# 1. Đọc frame đầu tiên của video
print("[1] Đang trích xuất frame từ video...")
try:
    frame = doc_frame_tu_video("video/foreman.mp4", index_frame=0)
    print(f"    Kích thước frame (đã crop chia hết cho 8): {frame.shape}")
except Exception as e:
    print(e)
    exit()

# 2. Chia block 8x8
blocks = chia_block_8x8(frame)
print(f"[2] Tổng số block 8x8 thu được: {len(blocks)}")

# Lấy một block ở giữa màn hình để phân tích (ví dụ block thứ 100)
# Mỗi phần tử trong blocks là (y, x, ma_tran_block)
y, x, block_mau = blocks[100] 

# 3. Áp dụng DCT
dct_block = dct_2d(block_mau)

# 4. In kết quả ra terminal
np.set_printoptions(precision=1, suppress=True)
print(f"\n--- PHÂN TÍCH BLOCK TẠI TỌA ĐỘ ({y}, {x}) ---")
print("1. Ma trận Pixel (Không gian gốc):")
print(block_mau)

print("\n2. Ma trận Hệ số DCT (Không gian tần số):")
print(dct_block)

print(f"\n[*] Hệ số DC (Góc trên trái [0,0]): {dct_block[0, 0]:.2f}")
print(f"[*] Các hệ số còn lại là hệ số AC.")

# 5. Trực quan hóa bằng biểu đồ
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.imshow(block_mau, cmap="gray", vmin=0, vmax=255)
ax1.set_title("Block Pixel 8x8")

# Hiển thị log của DCT để dễ quan sát sự phân bố năng lượng
c = ax2.imshow(np.log(np.abs(dct_block) + 1), cmap="hot")
ax2.set_title("Biểu đồ nhiệt hệ số DCT")
fig.colorbar(c, ax=ax2)

import os
os.makedirs("ketqua", exist_ok=True)
plt.savefig("ketqua/truc_quan_dct.png")
print("\n[OK] Đã lưu biểu đồ phân tích tại: ketqua/truc_quan_dct.png")
