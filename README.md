# Báo cáo Bài tập - UET.AI2010 (Buổi 8: AI hoạt động như thế nào?)

- **Họ và tên:** Nguyễn Bảo Hân
- **MSSV:** 26022829
- **Lớp:** AI 4
- **Môn học:** Giới thiệu về Trí tuệ nhân tạo 

---

## 1. Mục tiêu bài tập
1. Chạy thử và kiểm nghiệm mã nguồn thực hành các thuật toán từ hệ chuyên gia đến học máy và học sâu trên các bộ dữ liệu (`iris.csv`, `diem_thi.csv`, `khach_hang.csv`, `make_moons`, `digits`).
2. So sánh độ chính xác (`Accuracy`) giữa **k-NN** và **MLP** trên tập kiểm tra.
3. Trả lời các câu hỏi thảo luận về sự khác biệt giữa Hệ chuyên gia, Học máy và Học sâu.

---

## 2. Kết quả thực nghiệm (Chạy mã nguồn)

### 2.1. So sánh độ chính xác giữa k-NN và MLP (trên tập dữ liệu hoa Iris)
| Mô hình | Mô tả cấu hình | Accuracy (Tập kiểm tra) |
| :--- | :--- | :---: |
| **k-NN** (`04_knn_scratch.py`) | Tự cài đặt bằng NumPy, `k=5`, chia train/test 70/30 | **0.978** (97.8%) |
| **MLP** (`sklearn`) | 2 lớp ẩn `(16, 8)`, chuẩn hóa `StandardScaler`, chia train/test 70/30 | **0.956** (95.6%) |

*Nhận xét:* Trên tập dữ liệu nhỏ và sạch như Iris (150 mẫu, 4 đặc trưng), cả k-NN và MLP đều đạt độ chính xác rất cao. Với cùng cách chia dữ liệu (`random_state=42`), k-NN (k=5) nhỉnh hơn một chút (0.978 so với 0.956 — trong đó MLP nhầm 2 mẫu `virginica` sang `versicolor`). Khi đánh giá bằng kiểm tra chéo 5 phần (5-fold cross-validation), độ chính xác trung bình của Cây quyết định (0.960), k-NN (0.960) và MLP (0.967) gần tương đương nhau.

### 2.2. Kết quả chạy một số bài toán tiêu biểu khác trong `code/`
- **Hồi quy tuyến tính (`01_linreg.py` - `diem_thi.csv`):**
  - Hệ số hồi quy: `[0.88, -0.27]`, hệ số chặn (intercept): `1.6`
  - RMSE: `0.71` | R²: `0.897`
  - Dự đoán điểm với 6 giờ học, vắng 1 buổi: `6.6`
- **So sánh mô hình trên dữ liệu phi tuyến (`11_moons.py` - `make_moons`):**
  - Logistic Regression: `train=0.854`, `test=0.908`
  - k-NN (k=5): `train=0.929`, `test=0.950`
  - Cây quyết định (depth=4): `train=0.904`, `test=0.908`
  - MLP (16, 16): `train=0.925`, `test=0.942`
- **Nhận dạng chữ số viết tay (`12_digits.py` - `digits`):**
  - 1797 mẫu, 64 đặc trưng, 10 lớp (0–9)
  - Train accuracy: `1.0` | Test accuracy: `0.976`
- **Điều chuẩn mạng nơ-ron (`14_regularization.py` - `make_moons` nhiễu 0.35):**
  - Không điều chuẩn (`alpha=0.0`): `train=0.906`, `test=0.850`
  - Weight decay (`alpha=1.0`): `train=0.883`, `test=0.858`
  - Early stopping: `train=0.778`, `test=0.800`

*(Ghi chú: Bạn có thể dán thêm kết quả thực tế in ra từ Terminal của máy bạn hoặc ảnh chụp màn hình chạy code vào mục này nếu giảng viên yêu cầu.)*

---

## 3. Trả lời câu hỏi thảo luận

### Câu 1: Khi nào nên dùng hệ chuyên gia thay vì học máy?
Nên ưu tiên sử dụng **hệ chuyên gia** khi:
- Tri thức và luật nghiệp vụ đã **rõ ràng, ổn định** trong một phạm vi hẹp.
- **Ít dữ liệu** huấn luyện (hoặc không có dữ liệu gán nhãn).
- Đòi hỏi **khả năng giải thích minh bạch** (cần chỉ ra chính xác luật nào đã dẫn đến kết luận, ví dụ: chẩn đoán lỗi thiết bị, tư vấn thuế, quy trình y tế theo phác đồ cố định).
- Cần kiểm soát chặt chẽ hành vi của hệ thống.

### Câu 2: Vì sao học sâu (Deep Learning) cần rất nhiều dữ liệu và năng lực tính toán lớn?
- **Nhiều tham số:** Mạng nơ-ron sâu có từ hàng triệu đến hàng tỷ trọng số (`w`, `b`) cần học. Nếu ít dữ liệu, mô hình rất dễ bị **quá khớp (overfitting)** — học thuộc lòng dữ liệu huấn luyện nhưng dự đoán kém trên dữ liệu mới.
- **Tự học đặc trưng:** Thay vì dựa vào đặc trưng do con người thiết kế sẵn, học sâu tự rút trích đặc trưng từ dữ liệu thô (ảnh, âm thanh, văn bản), do đó cần số lượng lớn ví dụ đa dạng để khái quát hóa tốt.
- **Tính toán nặng:** Quá trình huấn luyện đòi hỏi thực hiện lượng lớn phép nhân ma trận lặp đi lặp lại qua nhiều lớp và nhiều epoch, nên cần GPU/TPU để tính toán song song và rút ngắn thời gian.

### Câu 3: So sánh sự khác biệt giữa Hệ chuyên gia, Học máy và Học sâu
| Tiêu chí | Hệ chuyên gia | Học máy (ML) | Học sâu (DL) |
| :--- | :--- | :--- | :--- |
| **Nguồn tri thức** | Luật NẾU–THÌ do chuyên gia viết | Tự rút quy luật từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô (nhiều lớp ẩn) |
| **Dữ liệu cần thiết** | Ít | Vừa phải | Rất nhiều |
| **Khả năng giải thích** | Rõ ràng, dễ truy vết | Trung bình | Khó (hộp đen) |
| **Chi phí cập nhật** | Sửa luật thủ công | Huấn luyện lại mô hình | Huấn luyện lại, tốn tài nguyên (GPU/TPU) |
| **Phù hợp với** | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, nhãn đủ | Ảnh, tiếng nói, ngôn ngữ tự nhiên |

---

## 4. Cách chạy lại mã nguồn
Mở Terminal tại thư mục gốc (nơi chứa `README.md`, `code/`, `data/`):
```bash
pip install numpy pandas scikit-learn matplotlib
python code/01_linreg.py
python code/04_knn_scratch.py
python code/11_moons.py
python code/12_digits.py
python code/14_regularization.py
