import cv2
import numpy as np
import matplotlib.pyplot as plt

def doc_frame_gray(path):
    """Đọc frame đầu tiên và crop cho chia hết cho 8"""
    cap = cv2.VideoCapture(path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        frame = cv2.imread(path) # Fallback nếu file là ảnh
    if len(frame.shape) == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape
    return frame[:h - h%8, :w - w%8]

def trich_xuat_he_so_ac(frame, u=4, v=4):
    """
    Biến đổi DCT toàn bộ ảnh và thu thập hệ số AC tại tọa độ (u,v) của mọi block.
    Trả về mảng 1 chiều chứa các giá trị AC (đã làm tròn thành số nguyên).
    """
    h, w = frame.shape
    ac_list = []
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = frame[i:i+8, j:j+8]
            dct_block = cv2.dct(np.float32(block))
            # Quantize (làm tròn) để dễ thống kê phổ
            ac_val = np.round(dct_block[u, v])
            ac_list.append(ac_val)
    return np.array(ac_list)

def ve_bieu_do_histogram(ac_clean, ac_stego, output_path):
    """Vẽ đối chiếu 2 biểu đồ phân bố"""
    plt.figure(figsize=(12, 5))
    
    # Giới hạn trục x để nhìn rõ đỉnh trung tâm của phân bố Laplace
    bins = np.arange(-20, 20, 1) 
    
    plt.subplot(1, 2, 1)
    plt.hist(ac_clean, bins=bins, color='#3498db', edgecolor='black', alpha=0.7)
    plt.title("Phân bố AC (Video Sạch)")
    plt.xlabel("Giá trị hệ số AC(4,4)")
    plt.ylabel("Tần suất (Số block)")
    plt.grid(axis='y', alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.hist(ac_stego, bins=bins, color='#e74c3c', edgecolor='black', alpha=0.7)
    plt.title("Phân bố AC (Video Nghi vấn - Có giấu tin)")
    plt.xlabel("Giá trị hệ số AC(4,4)")
    plt.grid(axis='y', alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
