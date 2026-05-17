# can_thiep_dc_ac.py
import numpy as np
from thuvien_dct import (
    doc_frame_tu_video, luu_anh, chia_block_8x8, 
    ghep_block_8x8, dct_2d, idct_2d, tinh_psnr, tinh_ssim
)

def thu_nghiem_can_thiep(anh_goc, tang_DC, tang_AC):
    """
    Thực hiện DCT toàn bộ ảnh, thay đổi hệ số, rồi IDCT về ảnh gốc.
    """
    blocks = chia_block_8x8(anh_goc)
    blocks_moi = []
    
    for i, j, block in blocks:
        # Bước 1: Chuyển sang DCT
        dct_block = dct_2d(block)
        
        # Bước 2: Can thiệp hệ số (Mô phỏng nhúng tin thô bạo)
        dct_block[0, 0] += tang_DC  # Thay đổi hệ số DC
        dct_block[4, 4] += tang_AC  # Thay đổi 1 hệ số AC (Mid-band)
        
        # Bước 3: Giải mã ngược (IDCT)
        block_phuc_hoi = idct_2d(dct_block)
        blocks_moi.append((i, j, block_phuc_hoi))
        
    # Ghép lại thành ảnh
    anh_moi = ghep_block_8x8(blocks_moi, anh_goc.shape)
    # Cắt gọt các giá trị tràn ngưỡng pixel (0-255)
    anh_moi = np.clip(anh_moi, 0, 255).astype(np.uint8)
    
    return anh_moi

if __name__ == "__main__":
    print("[*] Đọc frame mẫu từ video...")
    anh_goc = doc_frame_tu_video("video/foreman.mp4", index_frame=0)
    luu_anh("ketqua/frame_goc.png", anh_goc)

    # Kịch bản 1: Chỉ can thiệp hệ số DC (Tăng DC lên 100)
    print("\n[1] Đang can thiệp thô bạo vào hệ số DC (+100)...")
    anh_loi_DC = thu_nghiem_can_thiep(anh_goc, tang_DC=100, tang_AC=0)
    luu_anh("ketqua/frame_loi_DC.png", anh_loi_DC)
    
    psnr_dc = tinh_psnr(anh_goc, anh_loi_DC)
    ssim_dc = tinh_ssim(anh_goc, anh_loi_DC)
    print(f"    -> Chất lượng giảm sút: PSNR = {psnr_dc:.2f} dB | SSIM = {ssim_dc:.4f}")

    # Kịch bản 2: Chỉ can thiệp hệ số AC (Tăng AC[4,4] lên 100)
    print("\n[2] Đang can thiệp thô bạo vào hệ số AC Mid-band (+100)...")
    anh_loi_AC = thu_nghiem_can_thiep(anh_goc, tang_DC=0, tang_AC=100)
    luu_anh("ketqua/frame_loi_AC.png", anh_loi_AC)
    
    psnr_ac = tinh_psnr(anh_goc, anh_loi_AC)
    ssim_ac = tinh_ssim(anh_goc, anh_loi_AC)
    print(f"    -> Chất lượng giảm sút: PSNR = {psnr_ac:.2f} dB | SSIM = {ssim_ac:.4f}")
    
    print("\n[HOÀN THÀNH] Mở thư mục 'ketqua' để xem các ảnh lỗi.")
    print("Gợi ý: Ảnh lỗi DC sẽ bị thay đổi độ sáng dạng ô vuông.")
    print("       Ảnh lỗi AC sẽ xuất hiện các dải nhiễu sọc caro.")
