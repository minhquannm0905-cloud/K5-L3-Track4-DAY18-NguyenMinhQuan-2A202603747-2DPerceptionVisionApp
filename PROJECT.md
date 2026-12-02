# Sản phẩm: Phân loại rác tại bàn

Người dùng chụp **một vật chính**. App phân loại `metal`, `glass`, `paper`, `plastic` hoặc `clothes`, rồi gợi ý cách xử lý. Nếu độ tin cậy thấp hơn ngưỡng được chọn trên validation, app yêu cầu người dùng tự kiểm tra. Vật ngoài năm loại có thể bị gán nhầm kể cả khi model tự tin. Quy định tái chế khác nhau theo địa phương nên thông báo của app luôn nhắc kiểm tra nơi thu gom.

## 1. Nguồn dữ liệu

Nguồn công khai: [Garbage Classification V2 trên Kaggle](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2/). Trang dataset hiện ghi giấy phép **MIT**; kiểm tra lại phiên bản bạn tải và ghi trong data card. Chỉ dùng năm thư mục `metal`, `glass`, `paper`, `plastic`, `clothes` từ **bản `original`**. Trên máy hiện tại: `C:\Users\minhq\Downloads\archive\original` (metal 930, glass 1736, paper 1336, plastic 1597, clothes 1892 ảnh). Dùng tham số `--kaggle-root` để đọc trực tiếp thư mục này; trên máy khác có thể đặt năm lớp trong `data/kaggle/` và dùng mặc định. Không trộn `standardized_256` hoặc `standardized_384`, vì chúng là bản resize của cùng ảnh gốc. `data/kaggle/` bị Git bỏ qua; ghi phiên bản dataset đã tải, nguồn và giấy phép vào data card. Không lấy giấy phép của repo code làm giấy phép của ảnh.

Phần thực hiện trong lab là chọn 5 lớp, lấy mẫu có cùng giới hạn số ảnh mỗi lớp, loại bản sao byte trùng, gom ảnh có dHash gần nhau vào cùng split và rà nhãn. Nhãn ban đầu **kế thừa từ Kaggle**, chưa được xác nhận thủ công. Ghi rõ số ảnh thực dùng và các nhãn đã sửa sau khi soát trong `REPORT.md`; không gọi bộ ảnh này là ảnh tự chụp. Chỉ ghi công soát nhãn khi đã thực hiện thật.

Giữ định nghĩa nhãn nhất quán với ảnh Kaggle. Với giấy hoặc nhựa nhiều lớp không rõ loại, ghi lại trường hợp khó và quyết định nhãn. Các lớp không chọn (battery, biological, cardboard, shoes, trash) không nằm trong phạm vi model. Việc chỉ dùng dataset công khai làm giảm mức đáp ứng tiêu chí tự tạo dữ liệu của lab; báo cáo phải nói rõ điều này.

## 2. Môi trường

Cần Python 3.11–3.13 và mạng cho lần cài thư viện/tải model gốc. Máy hiện có Python 3.11.15 tại đường dẫn dưới đây. Trên Windows, nên tạo venv ở đường dẫn ngắn ngoài repo:

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
$BasePython = 'C:\Users\minhq\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\python.exe'
& $BasePython -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
```

Trên máy khác, thay `$BasePython` bằng Python 3.11–3.13 sẵn có. Model gốc `yolo26n-cls.pt` sẽ được Ultralytics tải ở lần train đầu tiên. Xem [tài liệu dataset classification](https://docs.ultralytics.com/datasets/classify/) và [tài liệu Streamlit](https://docs.streamlit.io/).

## 3. Chia dữ liệu, train, đo

Chạy từ gốc repo. Script giới hạn mặc định 100 ảnh Kaggle mỗi lớp để giữ thời gian train hợp lý, rồi chia các nhóm ảnh gần trùng thành train/val/test theo tỷ lệ xấp xỉ 70/15/15. `docs/split-manifest.csv` ghi nguồn, nhãn kế thừa, nhóm và split của từng ảnh; `docs/data-summary.json` ghi số lượng. Kết quả lần này là 349 train, 76 val, 75 test. Đã rà bảng ảnh test và sửa một nhãn sai trước khi đo; xem `docs/label-review.md` và `docs/label-corrections.csv`. Khi tái tạo, tạo bảng rà, xem ảnh test và áp dụng đúng các correction đã ghi. Sau khi chốt test, không chuyển ảnh hoặc đổi nhãn dựa trên dự đoán model. dHash chỉ phát hiện một phần ảnh gần trùng; ảnh cùng vật khác góc có thể vẫn rơi vào hai split. Test cùng nguồn Kaggle không đo được khả năng dùng trên ảnh chụp ngoài đời.

```powershell
& $LabPython -m src.prepare_data --kaggle-root 'C:\Users\minhq\Downloads\archive\original'
& $LabPython -m src.make_review_sheets
& $LabPython -m src.apply_label_review
& $LabPython -m src.train --epochs 20 --imgsz 224
& $LabPython -m src.evaluate --split val
& $LabPython -m src.evaluate --split test
& $LabPython -m src.export_errors
& $LabPython -m streamlit run src/app.py
```

`src.evaluate --split val` chọn ngưỡng thấp nhất từ 0.50 đến 0.95 mà các dự đoán được chấp nhận đạt accuracy ít nhất 0.95 trên val (`TARGET_ACCEPTED_ACCURACY`). Nếu không có ngưỡng nào đạt, chọn 1.0 và app sẽ từ chối gần như mọi ảnh. Quy tắc ban đầu là 0.85, nhưng cho ngưỡng 0.50 và gần như không từ chối ảnh nào; đã đổi sang 0.95 trên val trước khi đo test (xem REPORT mục 4). `src.evaluate --split test` không chạy lần hai nếu không có `--force`. `src.export_errors` xuất ảnh lỗi test có chú thích vào `docs/errors/`. Sau khi chọn model/ngưỡng, chỉ chạy test một lần để báo cáo kết quả cuối; đừng điều chỉnh theo test.

Đầu ra cần giữ khi nộp: `docs/split-manifest.csv`, `docs/data-summary.json`, `models/final.pt`, `models/threshold.json`, `docs/train-log.csv`, `docs/val-metrics.json`, `docs/test-metrics.json`, `docs/test-predictions.csv`. Ghi ảnh lỗi thực trong `docs/errors/` và demo trong `docs/demo/`. `data/processed/` có thể tái tạo từ bộ Kaggle tải riêng, nên bị Git bỏ qua. Nếu ảnh hoặc weights quá lớn hoặc không được phép chia sẻ công khai, lưu ngoài repo và ghi link cùng vị trí tải trong `REPORT.md`.

## 4. Giới hạn cần kiểm tra

- Mỗi ảnh chỉ có một vật chính. Đây là classification, không đếm nhiều vật trong một ảnh.
- Ảnh thuộc các lớp ngoài năm nhóm có thể được model gán sai; ngưỡng tin cậy không bảo đảm phát hiện được mọi ảnh ngoài phạm vi.
- Test chỉ lấy từ cùng nguồn Kaggle, nên chưa đại diện cho ảnh mới từ camera ở địa phương.
- Đọc các dòng `correct=False` trong `docs/test-predictions.csv`, chọn ít nhất ba lỗi thật nếu có và phân tích nguyên nhân kèm ảnh.
- `accuracy` và `macro_f1` tính trên **toàn bộ** test, kể cả ảnh app sẽ từ chối do độ tin cậy thấp. `coverage` và `accepted_accuracy` đo phần app dám đưa gợi ý; nếu không có ảnh được chấp nhận, `accepted_accuracy` là `null`.
