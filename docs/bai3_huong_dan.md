# Hướng dẫn Bài 3 — Dữ liệu ảnh

## 1. Bài toán và dữ liệu

- **Bài toán:** phân loại 10 nhóm sản phẩm thời trang phổ biến nhất từ ảnh (`articleType`).
- **Dữ liệu công khai:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) — khoảng 44.4 nghìn ảnh kèm `styles.csv`.
- **Notebook:** `notebooks/03_image.ipynb`.
- **Mã nguồn:** `modules/image_pipeline.py`.

## 2. Chạy trên Google Colab

1. Mở notebook bằng link Colab trong README (hoặc upload `notebooks/03_image.ipynb`).
2. Chọn **Runtime → Change runtime type → T4 GPU** (khuyến nghị mạnh); CPU vẫn chạy được nhưng chậm hơn.
3. Chọn **Runtime → Run all**.

Notebook tự động:
- clone repo `https://github.com/matchatonari/261-ML` vào `/content/261-ML`;
- cài `requirements.txt` (torch, torchvision, seaborn, kagglehub, …);
- tải dataset Kaggle vào `/content/261-ML/data/image/`;
- chạy EDA, lọc Top 10 nhãn, trích đặc trưng, huấn luyện và in bảng so sánh.

**Chạy nhanh (1 epoch fine-tune):** thêm cell sau trước khi Run all:

```python
import os
os.environ["NOTEBOOK_FAST"] = "1"
```

## 3. Pipeline

1. **EDA:** đối chiếu `styles.csv` với ảnh thực tế, kiểm tra kích thước, tỉ lệ khung hình, kênh màu, ảnh hỏng, phân bố nhãn.
2. **Lọc nhãn:** giữ Top 10 `articleType` phổ biến (25.465 ảnh).
3. **Chia dữ liệu:** stratified 70/15/15 → 17.825 train / 3.820 validation / 3.820 test.
4. **Tiền xử lý:** RGB, resize 224×224, chuẩn hóa ImageNet; augmentation cho tập train.
5. **Nhóm truyền thống:** ResNet18 đóng băng → vector 512 chiều → Logistic Regression, Random Forest, SVM (RBF).
6. **Nhóm học sâu:** fine-tune ResNet18 đầu cuối 8 epoch (Dropout 0,3; AdamW; ReduceLROnPlateau).
7. **Chỉ số:** Val/Test Accuracy, Macro F1, Weighted F1, thời gian huấn luyện và suy luận.

## 4. Đầu ra

| Đường dẫn | Nội dung |
|---|---|
| `features/image/X_train_resnet18.npy` | Đặc trưng ResNet18 tập train |
| `features/image/X_val_resnet18.npy` | Đặc trưng ResNet18 tập validation |
| `features/image/X_test_resnet18.npy` | Đặc trưng ResNet18 tập test |
| `features/image/y_*.npy`, `label_classes.npy` | Nhãn và tên lớp |
| `reports/image/eda_image_analysis.png` | Hình EDA kích thước ảnh |
| `reports/image/label_distribution.png` | Phân bố 10 nhãn |
| `reports/image/image_experiment_summary.png` | Learning curve, so sánh mô hình, confusion matrix |
| `reports/image/image_model_comparison.csv` | Bảng kết quả để sinh báo cáo |

Sinh lại bảng LaTeX cho báo cáo:

```sh
python build_bai3_tables.py
```

## 5. Kết quả tham khảo

| Nhóm | Mô hình | Val Acc | Test Acc | Macro F1 |
|---|---|---|---|---|
| Truyền thống | Logistic Regression | 0,9060 | 0,9060 | 0,9034 |
| Truyền thống | Random Forest (200 cây) | 0,8984 | 0,8976 | 0,8921 |
| Truyền thống | SVM (RBF) | 0,9309 | 0,9309 | 0,9277 |
| Học sâu | Fine-tuned ResNet18 (Epoch 7) | 0,9518 | — | — |

## 6. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| Hết RAM khi trích đặc trưng | dùng GPU, giảm `TOP_K` xuống 5 |
| Tải dataset chậm/gián đoạn | chạy lại cell tải dữ liệu; `kagglehub` dùng cache |
| `CUDA out of memory` | giảm batch size trong cell fine-tune |
| `Kernel died` | **Runtime → Restart session** rồi Run all |
