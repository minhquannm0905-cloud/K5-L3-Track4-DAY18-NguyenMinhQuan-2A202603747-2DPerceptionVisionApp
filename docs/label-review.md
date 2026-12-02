# Rà nhãn test trước khi đo

Đã xem 75 ảnh test trong năm bảng tại `docs/review_test/` **trước khi chạy dự đoán test**. Có một ảnh nhãn gốc không phù hợp:

| Ảnh | Nhãn Kaggle | Nhãn sau rà | Căn cứ |
|---|---|---|---|
| `plastic/plastic_1263.jpg` | plastic | glass | Chai dầu thủy tinh; xem bảng `docs/review_test/plastic.jpg`, ô số 06. |

Thay đổi đã ghi ở `docs/label-corrections.csv` và áp dụng bằng `python -m src.apply_label_review`. Các ảnh còn lại phù hợp với nhãn ở mức có thể kiểm tra từ ảnh. Một số vật trong suốt có thể khó phân biệt vật liệu chỉ bằng hình; đây là giới hạn của việc rà bằng ảnh.

Sau khi soát: train 349 ảnh, validation 76 ảnh, test 75 ảnh. Test có metal 15, glass 16, paper 15, plastic 14, clothes 15. Nhãn test sau rà được đánh dấu `contact_sheet_reviewed` trong `docs/split-manifest.csv`.
