# Hướng dẫn Bài 2 — Dữ liệu văn bản

## 1. Bài toán và dữ liệu

- **Bài toán:** phân loại nhị phân dự đoán một nhận xét sản phẩm thời trang có được khách khuyến nghị hay không (`Recommended IND`).
- **Dữ liệu công khai:** [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) — khoảng 23.486 nhận xét.
- **Notebook:** `notebooks/02_text.ipynb`.
- **Mã nguồn:** `modules/text_pipeline.py`.

## 2. Chạy trên Google Colab

1. Mở notebook bằng link Colab trong README (hoặc upload `notebooks/02_text.ipynb`).
2. Chọn **Runtime → Change runtime type → T4 GPU** (khuyến nghị); CPU vẫn chạy được nhưng chậm hơn.
3. Chọn **Runtime → Run all**.

Notebook tự động:
- clone repo `https://github.com/matchatonari/261-ML` vào `/content/261-ML`;
- cài `requirements.txt` (torch, transformers, nltk, kagglehub, …);
- tải NLTK corpora (`wordnet`, `stopwords`, `punkt`, `punkt_tab`, …);
- tải dữ liệu Kaggle vào `/content/261-ML/data/text/`;
- chạy EDA, trích đặc trưng, huấn luyện và in bảng so sánh.

**Chạy nhanh (1 epoch fine-tune):** thêm cell sau trước khi Run all:

```python
import os
os.environ["NOTEBOOK_FAST"] = "1"
```

## 3. Pipeline

1. **Tiền xử lý:** chữ thường, bỏ ký tự nhiễu, tách từ, bỏ stopword, lemmatization WordNet, mở rộng viết tắt.
2. **Đặc trưng truyền thống:** TF-IDF 3.000 chiều trên văn bản đã làm sạch.
3. **Đặc trưng học sâu:** vector `[CLS]` 768 chiều của `distilbert-base-uncased` trên văn bản gốc.
4. **Mô hình:** Logistic Regression, LinearSVC, ComplementNB/GaussianNB và fine-tune DistilBERT đầu cuối.
5. **Chỉ số:** Accuracy và F1-score.

## 4. Đầu ra

| Đường dẫn | Nội dung |
|---|---|
| `features/text_tfidf_features.npy` | Ma trận TF-IDF |
| `features/text_bert_features.npy` | Embedding DistilBERT |
| `features/text_labels.npy` | Nhãn tương ứng |
| `reports/eda_text_analysis.png` | Hình EDA văn bản |
| `reports/text/ket_qua_bai2.csv`, `.tex` | Bảng kết quả Bài 2 |

## 5. Kết quả tham khảo

| Đặc trưng | Mô hình | Accuracy | F1 |
|---|---|---|---|
| TF-IDF | Logistic Regression | 0,8828 | 0,8731 |
| TF-IDF | LinearSVC | 0,8825 | 0,8784 |
| TF-IDF | ComplementNB | 0,8545 | 0,8643 |
| DistilBERT | Logistic Regression | 0,8931 | 0,8891 |
| DistilBERT | LinearSVC | 0,8911 | 0,8882 |
| DistilBERT | GaussianNB | 0,7673 | 0,7911 |
| Fine-tuned DistilBERT | PyTorch | 0,9159 | 0,9160 |

## 6. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Kernel died` khi tạo kernel | **Runtime → Restart session** rồi Run all |
| Hết RAM khi fine-tune | dùng GPU, hoặc đặt `NOTEBOOK_FAST=1` |
| `kagglehub` bị rate limit | chạy lại cell tải dữ liệu sau vài phút |
| Thiếu NLTK `punkt_tab` | chạy lại cell cài NLTK trong notebook |
