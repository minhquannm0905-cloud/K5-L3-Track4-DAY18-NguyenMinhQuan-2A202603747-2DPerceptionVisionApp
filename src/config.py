from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
KAGGLE = ROOT / "data" / "kaggle"
PROCESSED = ROOT / "data" / "processed"
MODEL = ROOT / "models" / "final.pt"
THRESHOLD = ROOT / "models" / "threshold.json"
CLASSES = ("metal", "glass", "paper", "plastic", "clothes")
LABELS = {
    "metal": "Kim loại",
    "glass": "Thủy tinh",
    "paper": "Giấy sạch",
    "plastic": "Nhựa",
    "clothes": "Quần áo",
}
ADVICE = {
    "metal": "Làm rỗng vật dụng nếu cần và kiểm tra nơi thu gom kim loại tại địa phương.",
    "glass": "Để thủy tinh riêng, bọc an toàn nếu bị vỡ và kiểm tra nơi thu gom tại địa phương.",
    "paper": "Giữ giấy khô, sạch và tách riêng nếu nơi thu gom chấp nhận.",
    "plastic": "Làm sạch vật dụng nếu cần và kiểm tra loại nhựa được nơi thu gom chấp nhận.",
    "clothes": "Ưu tiên dùng lại hoặc quyên góp nếu còn tốt; kiểm tra điểm thu gom dệt may nếu đã hỏng.",
}
