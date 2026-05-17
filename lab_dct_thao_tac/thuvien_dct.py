# thuvien_dct.py
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def doc_frame_tu_video(duong_dan_video, index_frame=0):
    """Đọc một frame từ video và chuyển về ảnh xám (chuẩn bị cho DCT)"""
    cap = cv2.VideoCapture(duong_dan_video)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {duong_dan_video}. Hãy kiểm tra lại thư mục 'video/'.")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, index_frame)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError("Không thể đọc frame từ video.")
        
    # Chuyển sang kênh xám (Y/Luminance)
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Cắt (crop) frame sao cho kích thước chia hết cho 8
    h, w = frame_gray.shape
    h = h - (h % 8)
    w = w - (w % 8)
    return frame_gray[:h, :w]

def luu_anh(duong_dan, anh):
    cv2.imwrite(duong_dan, anh)

def chia_block_8x8(anh):
    """Chia ảnh thành các block 8x8, trả về danh sách chứa tọa độ và block"""
    h, w = anh.shape
    blocks_voi_toado = []
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = anh[i:i+8, j:j+8]
            blocks_voi_toado.append((i, j, block))
    return blocks_voi_toado

def ghep_block_8x8(blocks_voi_toado, shape_goc):
    """Ghép các block 8x8 lại thành ảnh hoàn chỉnh"""
    anh_moi = np.zeros(shape_goc, dtype=np.float32)
    for i, j, block in blocks_voi_toado:
        anh_moi[i:i+8, j:j+8] = block
    return anh_moi

def dct_2d(block):
    """Biến đổi DCT 2D. (Yêu cầu input là float32)"""
    return cv2.dct(np.float32(block))

def idct_2d(block_dct):
    """Biến đổi ngược IDCT 2D."""
    return cv2.idct(block_dct)

def tinh_psnr(anh_goc, anh_thu):
    return peak_signal_noise_ratio(anh_goc, anh_thu, data_range=255)

def tinh_ssim(anh_goc, anh_thu):
    return structural_similarity(anh_goc, anh_thu, data_range=255)
