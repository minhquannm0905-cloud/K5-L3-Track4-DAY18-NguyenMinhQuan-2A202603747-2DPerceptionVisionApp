"""Single-object recycling guidance, backed by the fine-tuned checkpoint."""
from __future__ import annotations

import json
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.config import ADVICE, LABELS, MODEL, THRESHOLD


st.set_page_config(page_title="Phân loại rác tại bàn", page_icon="♻️", layout="centered")
st.title("♻️ Phân loại rác tại bàn")
st.caption("Chụp một vật trên nền rõ. App gợi ý cách xử lý; hãy kiểm tra quy định thu gom tại địa phương.")
st.info("Phạm vi model: kim loại, thủy tinh, giấy, nhựa, quần áo. Với vật khác, kết quả có thể sai dù mức tin cậy cao.")

if not MODEL.is_file() or not THRESHOLD.is_file():
    st.info("App đang chờ checkpoint đã fine-tune và ngưỡng validation. Xem hướng dẫn trong PROJECT.md.")
    st.stop()


@st.cache_resource(max_entries=1)
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


threshold = json.loads(THRESHOLD.read_text(encoding="utf-8"))["threshold"]
source = st.segmented_control("Nguồn ảnh", ["Tải ảnh lên", "Chụp bằng camera"], default="Tải ảnh lên", key="source")
upload = (st.file_uploader("Chọn ảnh JPG hoặc PNG", type=["jpg", "jpeg", "png"], key="upload")
          if source == "Tải ảnh lên" else st.camera_input("Chụp một vật", key="photo"))

if upload is not None:
    try:
        image = Image.open(upload).convert("RGB")
        if image.width < 64 or image.height < 64:
            st.warning("Ảnh quá nhỏ; hãy dùng ảnh ít nhất 64 × 64 pixel.")
            st.stop()
    except (UnidentifiedImageError, OSError):
        st.error("Không đọc được ảnh. Hãy thử tệp JPG hoặc PNG khác.")
        st.stop()
    result = load_model(str(MODEL)).predict(image, imgsz=224, verbose=False)[0]
    if result.probs is None:
        st.error("Checkpoint không phải model phân loại ảnh.")
        st.stop()
    label = result.names[result.probs.top1]
    confidence = float(result.probs.top1conf)
    image_col, result_col = st.columns(2)
    image_col.image(image, caption="Ảnh đầu vào", alt="Vật người dùng muốn phân loại", width="stretch")
    with result_col.container(border=True):
        st.metric("Nhãn dự đoán", LABELS.get(label, label))
        st.progress(min(1.0, max(0.0, confidence)), text=f"Mức tin cậy của model: {confidence:.0%}")
        if confidence < threshold:
            top2 = [f"{LABELS.get(result.names[i], result.names[i])} ({float(result.probs.data[i]):.0%})"
                    for i in result.probs.top5[:2]]
            st.warning(f"Hai khả năng cao nhất: {' hoặc '.join(top2)}. Hãy chụp rõ hơn hoặc tự kiểm tra vật liệu.",
                       title="Chưa đủ chắc chắn để gợi ý")
        else:
            st.success(ADVICE.get(label, "Hãy kiểm tra vật liệu và quy định thu gom tại địa phương."),
                       title=f"Gợi ý: {LABELS.get(label, label)}")
        st.caption(f"Ngưỡng chốt trên tập validation: {threshold:.0%}. Kết quả chỉ áp dụng cho một vật chính trong ảnh.")
