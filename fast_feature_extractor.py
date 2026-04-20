def extract_fast_features(url):
    """
    Trích xuất các đặc trưng có thể tính toán ngay lập tức trên máy cục bộ
    để tối ưu thời gian so với XGBoost truyền thống.
    """
    return [
        len(url),                   # Độ dài URL
        url.count('.'),             # Số dấu chấm
        url.count('-'),             # Số dấu gạch ngang
        1 if "@" in url else 0,     # Có ký tự nhạy cảm không
        url.count('/'),             # Số thư mục con
        1 if "https" in url else 0  # Giao thức bảo mật
    ]