import numpy as np
from thuvien_stego import doc_frame_gray, trich_xuat_he_so_ac

def tinh_chi_so_bat_thuong(ac_array):
    """
    Đếm tần suất các giá trị AC, tính tổng độ chênh lệch giữa các cặp giá trị (2i, 2i+1).
    Nếu có giấu tin LSB, các cặp này sẽ có tần suất bằng nhau -> Độ chênh lệch tiến về 0.
    """
    # Lấy tần suất trong khoảng từ -10 đến 10
    bins = np.arange(-10, 11, 1)
    hist, _ = np.histogram(ac_array, bins=bins)
    
    tong_chenh_lech = 0
    # DUYỆT CÁC CẶP GIÁ TRỊ (Kỹ thuật PoV - Pairs of Values)
    # TODO: Sinh viên cần hoàn thiện công thức tính chênh lệch ở đây
    for i in range(0, len(hist)-1, 2):
        # CODE GỐC BỊ LỖI CỐ Ý ĐỂ SINH VIÊN SỬA
        chenh_lech = 0 # Thay đổi dòng này thành: abs(hist[i] - hist[i+1])
        tong_chenh_lech += chenh_lech
        
    return tong_chenh_lech

if __name__ == "__main__":
    frame = doc_frame_gray("video/evidence.png")
    ac_arr = trich_xuat_he_so_ac(frame)
    
    diem_bat_thuong = tinh_chi_so_bat_thuong(ac_arr)
    print(f"\n[*] ĐIỂM CHÊNH LỆCH CẶP LSB: {diem_bat_thuong}")
    print("[*] (Gợi ý: Điểm càng nhỏ, tức là các cặp giá trị càng bằng nhau, khả năng giấu tin càng cao!)")
