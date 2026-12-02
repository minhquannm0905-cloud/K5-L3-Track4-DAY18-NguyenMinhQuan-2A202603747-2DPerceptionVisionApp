# Phân loại rác tại bàn

## 1. Ý tưởng

App giúp người dùng phân loại một vật trước khi bỏ hoặc tái sử dụng. Năm nhóm là kim loại, thủy tinh, giấy, nhựa và quần áo; app gợi ý cách xử lý và từ chối đưa gợi ý khi model chưa đủ chắc chắn. Mục tiêu "dùng được", chốt trước khi đo test: **macro F1 ≥ 0.85** trên test giữ riêng, và với ngưỡng chọn trên validation, **≥ 90% gợi ý được chấp nhận là đúng** trong khi app vẫn trả lời **≥ 75% ảnh** (coverage). Người dùng chấp nhận bị hỏi lại thỉnh thoảng hơn là nhận gợi ý sai. Vật ngoài năm nhóm không thuộc phạm vi model.

## 2. Dữ liệu (data card)

Toàn bộ ảnh gốc lấy từ [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2/) của sumn2u, thư mục `original` trong bản tải về. Chọn năm lớp metal (930 ảnh), glass (1736), paper (1336), plastic (1597), clothes (1892); tổng 7491 ảnh trước khi lấy mẫu. Trang Kaggle hiện ghi giấy phép MIT; chưa xác nhận phiên bản tệp đã tải. Phần thực hiện ở lab là chọn lớp, lấy tối đa 100 ảnh mỗi lớp, loại bản sao byte trùng và gom ảnh có dHash gần nhau theo split. Bộ dùng thực tế có 349 ảnh train, 76 validation, 75 test; xem `docs/split-manifest.csv` và `docs/data-summary.json`. Nhãn ban đầu kế thừa từ Kaggle; đã rà 75 ảnh test qua `docs/review_test/` và sửa một ảnh chai dầu từ plastic sang glass trước khi đo, ghi tại `docs/label-review.md`. Chỉ nhãn test được rà từng ảnh; nhãn train/val vẫn là nhãn Kaggle chưa soát. Chia train/val/test theo nhóm dHash (khoảng cách Hamming ≤ 4) để ảnh gần trùng nằm chung một split, rồi mới để Ultralytics augmentation lúc train. Không có ảnh tự chụp và không có ảnh người; việc chỉ dùng dữ liệu công khai là giới hạn so với yêu cầu tự chuẩn bị dữ liệu trong rubric.

## 3. Model và train

Fine-tune `yolo26n-cls.pt` (YOLO classification bản nano, pretrained ImageNet) bằng Ultralytics 8.4.225, PyTorch 2.15 CPU, Python 3.11.15 trên laptop Windows không GPU. Chọn bản nano vì chỉ có CPU và 349 ảnh train; model lớn hơn dễ overfit và train chậm. Ảnh 224 pixel (kích thước gốc của backbone), batch 16, tối đa 20 epoch, `patience=5`, `seed=42`, optimizer `auto`, augmentation mặc định của Ultralytics cho classification (RandAugment, random erasing 0.4, lật ngang 0.5, scale 0.5, translate 0.1). Train dừng sớm ở epoch 13; checkpoint tốt nhất là epoch 8 với top-1 accuracy trên val 0.895, được chép sang `models/final.pt` (3.2 MB). Tổng thời gian theo cột `time` của log khoảng 10 phút. Log từng epoch: `docs/train-log.csv`; lệnh: `python -m src.train --epochs 20 --imgsz 224`.

## 4. Đo trung thực

Kết quả test: Macro F1 = 0.837

Đo một lần trên 75 ảnh test đã rà nhãn (metal 15, glass 16, paper 15, plastic 14, clothes 15), sau khi đã chốt checkpoint và ngưỡng 0.75 trên val. Accuracy = 0.840 (12 lỗi). Ở ngưỡng 0.75, app trả lời 65/75 ảnh (coverage = 0.867) và 60/65 gợi ý đúng (accepted accuracy = 0.923); 7 trong 12 lỗi bị ngưỡng chặn lại. So với mục tiêu ở mục 1: macro F1 thấp hơn mục tiêu 0.013 (0.837 so với 0.85), accepted accuracy và coverage đạt. Với một bản demo, mức này chấp nhận được, vì phần lỗi còn lại phần lớn bị ngưỡng chặn trước khi tới người dùng. F1 theo lớp: clothes 0.90, metal 0.87, glass 0.87, plastic 0.80, paper 0.74; paper là lớp yếu nhất (recall 0.67). Log: `docs/test-metrics.json` (kèm confusion matrix), `docs/test-metrics.txt`, từng dự đoán ở `docs/test-predictions.csv`. `src.evaluate` từ chối đo test lần hai nếu không có `--force`.

Ngưỡng: quy tắc ban đầu (accepted accuracy ≥ 0.85 trên val) cho ngưỡng 0.50 và coverage 99% trên val, tức app gần như không bao giờ từ chối. Sau khi xem val và **trước khi chạy test**, đổi quy tắc thành accepted accuracy ≥ 0.95 với coverage lớn nhất, được ngưỡng 0.75 (val: coverage 0.855, accepted accuracy 0.954). Bảng quét ngưỡng ở `docs/val-metrics.json`.

Phân tích lỗi (ảnh có chú thích ở `docs/errors/`, tổng hợp `docs/errors/all-errors.jpg`). Năm lỗi app thật sự đưa gợi ý sai:

![12 lỗi trên test; chữ đỏ là lỗi app vẫn đưa gợi ý, chữ đen là lỗi bị ngưỡng chặn](docs/errors/all-errors.jpg)

- `01_metal_as_plastic.jpg` (0.93): ảnh chụp sát vành lon sơn màu đỏ, không thấy toàn bộ vật; mảng màu đỏ bóng giống nắp nhựa. Ảnh cận cảnh mất hình dạng, mà hình dạng là manh mối chính.
- `02_paper_as_clothes.jpg` (0.88): tờ giấy trắng có sọc mờ trên nền trắng; vân sọc giống vải. Model dựa nhiều vào texture.
- `03_glass_as_plastic.jpg` (0.84): chai dầu hướng dương bằng thủy tinh. Đây chính là ảnh `plastic_1263` đã sửa nhãn plastic → glass khi rà test. Model đoán đúng nhãn Kaggle gốc, cho thấy train có thể chứa nhãn nhiễu tương tự (chai dầu được gán plastic) và nhựa/thủy tinh trong suốt khó tách bằng hình.
- `04_paper_as_metal.jpg` (0.84): gáy sách cũ chụp cận, các mép giấy xếp lớp có màu nâu ánh kim trên nền đen, giống bề mặt kim loại gợn.
- `05_plastic_as_glass.jpg` (0.76, vừa qua ngưỡng): cốc nhựa đỏ bị bóp méo, bề mặt bóng phản quang.

Bảy lỗi bị ngưỡng chặn có cùng kiểu: vật trong suốt (cốc thủy tinh trên nền ô vuông PNG, đĩa petri có thể là nhựa hoặc thủy tinh), giấy vo hoặc gấp trông như vải hoặc nhựa, chồng báo nhiều màu, hũ thủy tinh hoa văn. Giới hạn của phép đo: test chỉ có 75 ảnh nên mỗi lỗi đổi accuracy 1.3 điểm (khoảng tin cậy rộng); test cùng nguồn Kaggle với train, nên không đo được ảnh chụp từ camera thật của người dùng; dHash không bắt được ảnh cùng vật khác góc; ngưỡng được chọn trên chỉ 76 ảnh val.

## 5. App

Giao diện Streamlit ở `src/app.py` nhận ảnh tải lên hoặc chụp từ camera. App chạy model đã fine-tune, hiển thị nhãn và mức tin cậy. Khi confidence ≥ ngưỡng 0.75 (đọc từ `models/threshold.json`), app đưa gợi ý xử lý cho vật liệu đó; khi thấp hơn, app không gợi ý mà báo hai khả năng cao nhất và yêu cầu người dùng tự kiểm tra. Đây là quyết định dựa trên model: trên test, cơ chế này chặn 7/12 lỗi, đổi lại app không trả lời 10/75 ảnh.

Demo: `docs/demo/01-chap-nhan-dung.png` (chai thủy tinh, 100%, có gợi ý), `docs/demo/02-tu-choi.png` (giấy vo, 48%, app từ chối và đưa hai khả năng), `docs/demo/03-goi-y-sai.png` (lỗi thật: lon kim loại chụp sát bị gợi ý là nhựa với 93%). Ảnh demo lấy từ tập test.

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh hai quy tắc chọn ngưỡng, cả hai chọn trên val. Quy tắc cũ (≥ 0.85) cho ngưỡng 0.50; quy tắc mới (≥ 0.95) cho ngưỡng 0.75 và được chốt. Bảng quét ngưỡng trong `docs/test-metrics.json` (chỉ để mô tả, không dùng để chọn) cho thấy ở ngưỡng 0.50 test có coverage 0.973 và accepted accuracy 0.863, còn ở 0.75 là 0.867 và 0.923. Ngưỡng cao hơn đổi khoảng 10% ảnh bị hỏi lại lấy 6 điểm accuracy trên các gợi ý được đưa ra.

## 7. Hạn chế và bước tiếp

Classifier chỉ xử lý một vật chính trong mỗi ảnh, không tách nhiều vật chồng nhau và không nhận diện các loại rác ngoài năm nhãn: vật ngoài phạm vi vẫn có thể nhận confidence cao. Model dựa nhiều vào texture và màu nên dễ sai với ảnh chụp sát, giấy có vân, và vật trong suốt. Test từ cùng bộ Kaggle không chứng minh hiệu quả trên ảnh chụp mới; nhãn train/val chưa được rà và có dấu hiệu nhiễu (chai dầu thủy tinh). Hướng dẫn tái chế phụ thuộc địa phương. Nếu có thêm một tuần: tự chụp 20–30 ảnh mỗi lớp ở nhà và lớp học làm tập test thứ hai (chia theo buổi chụp) để đo domain shift; rà nhãn train/val; dùng toàn bộ ảnh `original` thay vì 100 ảnh mỗi lớp; thêm lớp "khác" hoặc ảnh ngoài phạm vi để đo khả năng từ chối.

## 8. Cách chạy lại

Xem [PROJECT.md](PROJECT.md) để chuẩn bị môi trường. Cài: `python -m pip install -r requirements.txt` (Python 3.11–3.13). Tải [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2/), giải nén, rồi chạy từ gốc repo:

```sh
python -m src.prepare_data --kaggle-root "<thư mục archive>/original"
python -m src.make_review_sheets
python -m src.apply_label_review
python -m src.train --epochs 20 --imgsz 224
python -m src.evaluate --split val
python -m src.evaluate --split test
python -m src.export_errors
python -m streamlit run src/app.py
```

`apply_label_review` áp đúng correction đã ghi ở `docs/label-corrections.csv`. Để chỉ chạy app với model đã nộp, không cần dữ liệu: cài thư viện rồi chạy dòng cuối; app dùng `models/final.pt` và `models/threshold.json` có sẵn trong repo. Train lại trên CPU có thể cho số khác một chút; số trong báo cáo lấy từ checkpoint đã nộp và các file log trong `docs/`.
