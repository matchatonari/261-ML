# 261-ML — Bài tập lớn môn Học máy

**Môn học:** Học máy — **Mã môn học:** 261-ML  
**Học kỳ I, năm học 2026–2027**  
**Khoa Khoa học và Kỹ thuật Máy tính — Trường Đại học Bách Khoa, ĐHQG-HCM**

- **Giảng viên hướng dẫn (GVHD):** Trương Vĩnh Lân
- **Nhóm thực hiện:** Nhóm 10

| STT | Họ và tên | MSSV | Email | Phụ trách |
|---|---|---|---|---|
| 1 | Hồ Gia Bảo | 2352089 | bao.hogia2005@hcmut.edu.vn | Bài 1 — dữ liệu dạng bảng |
| 2 | Lương Đức Huy | 2352384 | 2352384@hcmut.edu.vn | Bài 2 — dữ liệu văn bản |
| 3 | Bùi Phan Khánh Duy | 2352170 | 2352170@hcmut.edu.vn | Bài 3 — dữ liệu ảnh |

> Email của 2 thành viên đang dùng địa chỉ email trường theo MSSV; cập nhật lại nếu nhóm dùng email khác.

## Mục tiêu của bài tập lớn

- Hiểu và áp dụng đầy đủ **pipeline học máy truyền thống**: EDA, tiền xử lý, trích xuất đặc trưng, huấn luyện và đánh giá.
- Thiết kế pipeline **có thể cấu hình** ở từng khâu (điền khuyết, chuẩn hóa, mã hóa danh mục, giảm chiều, lựa chọn thuật toán) thay vì một kịch bản cứng.
- Triển khai trên **cả ba loại dữ liệu** của đề bài: dạng bảng, văn bản và ảnh.
- So sánh nhiều cấu hình/mô hình bằng chỉ số phù hợp với dữ liệu mất cân bằng (F1, Recall, ROC-AUC, Average Precision), giải thích nguyên nhân chênh lệch.
- Mở rộng so sánh với **pipeline học sâu** (MLP, DistilBERT, ResNet18) để thấy rõ đánh đổi giữa độ chính xác và chi phí tính toán.
- Rèn luyện kỹ năng tổ chức mã nguồn, viết notebook Colab chạy **Runtime → Run all**, viết báo cáo khoa học và công bố trên GitHub.

## Sản phẩm và liên kết

| Sản phẩm | Đường dẫn |
|---|---|
| **Báo cáo PDF tổng hợp (3 bài)** | [reports/bao_cao_tong_hop.pdf](reports/bao_cao_tong_hop.pdf) |
| Báo cáo Word (cùng nội dung) | [reports/final_docx/bao_cao_tong_hop.docx](reports/final_docx/bao_cao_tong_hop.docx) |
| Mã nguồn LaTeX của báo cáo | [reports/final_latex/main.tex](reports/final_latex/main.tex) |
| Báo cáo chi tiết Bài 1 | [reports/tabular/bao_cao_bai1.pdf](reports/tabular/bao_cao_bai1.pdf) |
| Kho mã nguồn GitHub | https://github.com/matchatonari/261-ML |

### Google Colab Notebook

| Bài | Notebook | Mở trực tiếp trên Colab |
|---|---|---|
| Bài 1 — dữ liệu bảng | `notebooks/01_tabular.ipynb` | [Mở Colab](https://colab.research.google.com/github/matchatonari/261-ML/blob/main/notebooks/01_tabular.ipynb) |
| Bài 2 — dữ liệu văn bản | `notebooks/02_text.ipynb` | [Mở Colab](https://colab.research.google.com/github/matchatonari/261-ML/blob/main/notebooks/02_text.ipynb) |
| Bài 3 — dữ liệu ảnh | `notebooks/03_image.ipynb` | [Mở Colab](https://colab.research.google.com/github/matchatonari/261-ML/blob/main/notebooks/03_image.ipynb) |

## Ba bài toán và kết quả chính

| Bài | Dữ liệu công khai | Cách tiếp cận | Kết quả chính |
|---|---|---|---|
| **Bài 1** — E-commerce Customer Churn | [Kaggle: ankitverma2010/ecommerce-customer-churn-analysis-and-prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) | Logistic Regression, SVM, Random Forest, PCA tùy chọn; mở rộng MLP | RandomForest: **F1 = 0,8807**, ROC-AUC = 0,9840; MLP (64, 32): F1 = 0,8655 |
| **Bài 2** — Women's E-Commerce Clothing Reviews | [Kaggle: nicapotato/womens-ecommerce-clothing-reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) | TF-IDF, DistilBERT embeddings; Logistic Regression, LinearSVC, Naive Bayes; fine-tune DistilBERT | Fine-tuned DistilBERT: **Accuracy = 0,9159**, F1 = 0,9160; DistilBERT + LR: F1 = 0,8891 |
| **Bài 3** — Fashion Product Images (Small) | [Kaggle: paramaggarwal/fashion-product-images-small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) | ResNet18 feature extraction + LR/RF/SVM; fine-tune ResNet18 | SVM (RBF): **Test Accuracy = 0,9309**, Macro F1 = 0,9277; fine-tuned ResNet18: Val Accuracy = 0,9518 |

## Hướng dẫn chạy notebook trên Google Colab

Cả ba notebook đều **tự clone mã nguồn, tự cài thư viện và tự tải dữ liệu công khai**; không cần mount Google Drive hay upload file thủ công.

1. Mở notebook bằng một trong các link Colab ở trên (hoặc **File → Upload notebook**).
2. Chọn **Runtime → Change runtime type**:
   - Bài 1: **CPU**.
   - Bài 2: **T4 GPU** khuyến nghị (CPU vẫn chạy được nhưng chậm hơn).
   - Bài 3: **T4 GPU** khuyến nghị; CPU vẫn chạy được (notebook tự đóng băng bớt tầng và giảm epoch).
3. Chọn **Runtime → Run all**. Nếu Colab hỏi “Notebook is not authored by Google”, bấm **Run anyway**.
4. Cell đầu tiên sẽ:
   - `git clone` repo `matchatonari/261-ML` vào `/content/261-ML`;
   - `pip install -r requirements-tabular.txt` (Bài 1) hoặc `requirements.txt` (Bài 2, 3);
   - tải dữ liệu Kaggle vào `/content/261-ML/data/...`.
5. Kết quả được ghi vào `reports/` và `features/`; Bài 1 tự tải `bai1_outputs.zip` về máy.

**Chạy nhanh để thử (1 epoch thay vì cấu hình đầy đủ):** thêm một cell trước khi Run all:

```python
import os
os.environ["NOTEBOOK_FAST"] = "1"
```

**Thời gian tham khảo:** Bài 1 khoảng 5–10 phút (CPU); Bài 2 khoảng 20–30 phút (GPU) / 60–90 phút (CPU); Bài 3 khoảng 40–60 phút (GPU).

## Chạy trên máy cá nhân

Yêu cầu Python 3.12+.

```sh
python -m pip install -r requirements.txt          # Bài 2, 3
python -m pip install -r requirements-tabular-dev.txt  # Bài 1 + công cụ kiểm tra
```

Chạy Bài 1 bằng dòng lệnh:

```sh
python -m modules.tabular_experiments
python check_tabular.py
python check_tabular_download.py
python build_tabular_submission.py
```

Chạy Bài 2 và Bài 3: mở notebook bằng Jupyter và **Run all** (notebook tự dùng repo local).

Sinh lại bảng số liệu và báo cáo:

```sh
python build_bai2_tables.py
python build_bai3_tables.py
uv run --with python-docx python build_bao_cao.py
cd reports/final_latex && xelatex main.tex && xelatex main.tex
```

## Cấu trúc thư mục

```text
261-ML/
├── notebooks/                  # Giao diện Google Colab của 3 bài
│   ├── 01_tabular.ipynb
│   ├── 02_text.ipynb
│   └── 03_image.ipynb
├── modules/                    # Mã nguồn Python dùng lại
│   ├── tabular_experiments.py  # Tải dữ liệu, làm sạch, EDA, pipeline, CV, test
│   ├── tabular_view.py         # Hiển thị bảng/biểu đồ, đóng gói kết quả
│   ├── text_pipeline.py        # EDA văn bản, TF-IDF/DistilBERT, ML + fine-tune
│   └── image_pipeline.py       # Tiện ích xử lý ảnh
├── features/                   # Đặc trưng đã trích xuất
│   ├── tabular/                # X_train.npy, X_test.npy, y_*.npy, metadata.json
│   ├── text_*.npy              # Sinh ra khi chạy notebook 02
│   └── image/                  # Sinh ra khi chạy notebook 03
├── reports/
│   ├── bao_cao_tong_hop.pdf    # Báo cáo nộp chính (3 bài)
│   ├── final_latex/            # Mã nguồn LaTeX + logo + bảng phân công
│   ├── final_docx/             # Bản Word cùng nội dung
│   ├── tabular/                # Hình, CSV, PDF và LaTeX của Bài 1
│   ├── text/                   # Bảng kết quả Bài 2
│   └── image/                  # Hình, CSV, bảng kết quả Bài 3
├── docs/                       # Hướng dẫn chạy, biên bản kiểm chứng, kết quả thô
├── data/                       # Dữ liệu tải tự động (không commit)
├── requirements.txt            # Thư viện cho Bài 2, 3
├── requirements-tabular.txt    # Thư viện cho Bài 1
├── requirements-tabular-dev.txt
├── build_bao_cao.py            # Sinh bảng phân công + thông tin nhóm
├── build_bao_cao_docx.py       # Sinh báo cáo DOCX
├── build_bai2_tables.py        # Sinh bảng kết quả Bài 2
├── build_bai3_tables.py        # Sinh bảng kết quả Bài 3 từ CSV
├── build_colab_notebooks.py    # Sinh lại notebook 02, 03
├── check_tabular*.py           # Kiểm chứng Bài 1
└── build_tabular_submission.py # Đóng gói sản phẩm Bài 1
```

## Yêu cầu thư viện

| Tệp | Dùng cho |
|---|---|
| `requirements.txt` | pandas, numpy, scikit-learn, matplotlib, seaborn, torch, torchvision, transformers, pillow, kagglehub |
| `requirements-tabular.txt` | numpy, pandas, scikit-learn, matplotlib, openpyxl, ipython, ipykernel |
| `requirements-tabular-dev.txt` | thêm nbformat, ruff để kiểm tra và đóng gói |

Danh sách phiên bản thực tế của lần chạy Bài 1 được lưu tại `reports/tabular/versions.json`.

## Dữ liệu và khả năng tái lập

- Dữ liệu được tải trực tiếp từ Kaggle API (nguồn công khai, không cần tài khoản):
  - Bài 1: `ankitverma2010/ecommerce-customer-churn-analysis-and-prediction`
  - Bài 2: `nicapotato/womens-ecommerce-clothing-reviews`
  - Bài 3: `paramaggarwal/fashion-product-images-small`
- Toàn bộ thí nghiệm dùng `SEED = 42`; các bước học tham số nằm trong `sklearn.pipeline.Pipeline` và chỉ `fit` trên tập huấn luyện để tránh rò rỉ dữ liệu.
- Bài 1 lưu mã SHA-256 của dữ liệu gốc trong `reports/tabular/audit.json` và `features/tabular/metadata.json`.
- Các kiểm chứng tự động: `python check_tabular.py` (chống rò rỉ, danh mục lạ, khớp chỉ số) và `python check_tabular_download.py` (tải dữ liệu và phục hồi cache lỗi).

## Ghi chú

- `data/` và các file zip kết quả được `.gitignore`; đặc trưng `.npy` của Bài 1 được commit trong `features/tabular/`, còn đặc trưng Bài 2/3 được sinh lại khi chạy notebook.
- Báo cáo được sinh từ `reports/final_latex/`; sửa thông tin thành viên/tỉ lệ đóng góp trong `build_bao_cao.py` rồi chạy lại script.
- Bảng kết quả Bài 3 được cập nhật tự động từ `reports/image/image_model_comparison.csv` sau khi chạy lại `notebooks/03_image.ipynb`.
