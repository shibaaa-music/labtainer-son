# thuvien_drift.py
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio

def doc_chuoi_frame(duong_dan_video, so_luong=5):
    """Đọc n frame đầu tiên từ video, resize về 256x256 và chuyển sang ảnh xám để xử lý nhanh"""
    cap = cv2.VideoCapture(duong_dan_video)
    frames = []
    for _ in range(so_luong):
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (256, 256))
        frames.append(gray)
    cap.release()
    return frames

def tim_vector_chuyen_dong(ref_frame, target_frame, block_size=16, search_range=8):
    """Mô phỏng Block Matching: Tìm vector chuyển động (Motion Vectors) cho P-Frame"""
    h, w = ref_frame.shape
    mvs = np.zeros((h//block_size, w//block_size, 2), dtype=int)
    
    # Thêm viền (pad) để tránh lỗi out-of-bounds khi tìm kiếm ở rìa ảnh
    ref_padded = cv2.copyMakeBorder(ref_frame, search_range, search_range, search_range, search_range, cv2.BORDER_REPLICATE)
    
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = target_frame[y:y+block_size, x:x+block_size]
            
            # Vùng tìm kiếm trên frame tham chiếu
            search_area = ref_padded[y : y + block_size + 2*search_range, 
                                     x : x + block_size + 2*search_range]
            
            # Dùng cv2.matchTemplate để tìm block giống nhất (SAD - Sum of Absolute Differences)
            res = cv2.matchTemplate(search_area, block, cv2.TM_SQDIFF)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
            
            # Tính toán vector (dx, dy)
            dx = min_loc[0] - search_range
            dy = min_loc[1] - search_range
            mvs[y//block_size, x//block_size] = [dx, dy]
            
    return mvs

def bu_tru_chuyen_dong(ref_frame, mvs, block_size=16):
    """Mô phỏng Motion Compensation: Tạo lại P-Frame dựa vào I-Frame và Motion Vectors"""
    h, w = ref_frame.shape
    predicted_frame = np.zeros_like(ref_frame)
    ref_padded = cv2.copyMakeBorder(ref_frame, block_size, block_size, block_size, block_size, cv2.BORDER_REPLICATE)
    
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            dx, dy = mvs[y//block_size, x//block_size]
            
            # Tọa độ trên ref_padded
            ref_y = y + block_size + dy
            ref_x = x + block_size + dx
            
            predicted_frame[y:y+block_size, x:x+block_size] = ref_padded[ref_y:ref_y+block_size, ref_x:ref_x+block_size]
            
    return predicted_frame

def luu_anh(duong_dan, anh):
    cv2.imwrite(duong_dan, anh)

def tinh_psnr(anh_goc, anh_thu):
    return peak_signal_noise_ratio(anh_goc, anh_thu, data_range=255)
