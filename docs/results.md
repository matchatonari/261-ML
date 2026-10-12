# TF-IDF preprocessed text + BERT raw text (without nltk)

Approach	Classifier	Accuracy	F1-Score
0	TF-IDF	LOGISTIC	0.887613	0.878554
1	BERT Embedding	LOGISTIC	0.893133	0.889136
2	TF-IDF	SVM	0.887613	0.884039
3	BERT Embedding	SVM	0.891146	0.888244
4	TF-IDF	NAIVE_BAYES	0.479355	0.520467
5	BERT Embedding	NAIVE_BAYES	0.767278	0.791083
6	End-to-End Fine-Tuned BERT	PyTorch Neural Net	0.903952	0.908338

## With nltk
 	Approach	Classifier	Accuracy	F1-Score
0	TF-IDF	LOGISTIC	0.882756	0.873129
1	BERT Embedding	LOGISTIC	0.893133	0.889136
2	TF-IDF	SVM	0.882535	0.878351
3	BERT Embedding	SVM	0.891146	0.888244
4	TF-IDF	NAIVE_BAYES	0.386840	0.409043
5	BERT Embedding	NAIVE_BAYES	0.767278	0.791083
6	End-to-End Fine-Tuned BERT	PyTorch Neural Net	0.915875	0.915975

## ComplementNB + GaussianNB
 	Feature	Model	Accuracy	F1-Score
0	TF-IDF	LOGISTIC	0.882756	0.873129
1	TF-IDF	SVM	0.882535	0.878351
2	TF-IDF	NAIVE_BAYES	0.854493	0.864270
3	DistilBERT-Embed	LOGISTIC	0.893133	0.889136
4	DistilBERT-Embed	SVM	0.891146	0.888244
5	DistilBERT-Embed	NAIVE_BAYES	0.767278	0.791083
6	nan	nan	0.915875	0.915975

Hiện tượng Naive Bayes giảm độ chính xác khi tiền xử lý văn bản càng sâu (lemmatization, POS tagging, xóa từ dừng) là một vấn đề kinh điển trong NLP. Hiện tượng này xuất phát từ 3 nguyên nhân cốt lõi dưới đây:

---

### 1. Thủ phạm chính: Sử dụng `GaussianNB` thay vì `MultinomialNB`

Trong pipeline hiện tại, mô hình đang dùng là `GaussianNB()`.

* **`GaussianNB`** giả định dữ liệu đầu vào tuân theo phân phối chuẩn (Gaussian distribution).
* **Văn bản & TF-IDF** tuân theo phân phối tần suất rời rạc (Multinomial distribution).

Khi tiền xử lý sâu (đưa từ về dạng gốc), cấu trúc ma trận TF-IDF thay đổi: độ thưa (sparsity) giảm xuống, giá trị TF-IDF tập trung dày hơn ở các từ gốc. Điều này làm `GaussianNB` tính sai độ lệch chuẩn ($\sigma$) và trung bình ($\mu$), dẫn đến xác suất $P(x_i \mid C)$ bị lệch hoàn toàn.

---

### 2. Bản chất giả định độc lập & Xác suất tích lũy của Naive Bayes

Naive Bayes phân loại dựa trên phép nhân xác suất liên tiếp:

$$P(C \mid w_1, w_2, \dots, w_n) \propto P(C) \prod_{i=1}^{n} P(w_i \mid C)$$

* **Khi chưa Lemmatize:** Các dạng từ như *disappointed*, *disappointing*, *disappoints* là các tính từ/động từ độc lập trong từ điển. Khi một bài review có nhiều từ này, Naive Bayes nhân xác suất $P(\text{disappointed} \mid 0) \times P(\text{disappointing} \mid 0)$, tạo ra một lực đẩy xác suất rất mạnh về Nhãn 0.
* **Khi đã Lemmatize sâu:** Tất cả gộp thành 1 từ duy nhất là *disappoint*. Lực đẩy xác suất lũy thừa này bị biến mất, khiến Naive Bayes mất đi các "bằng chứng" xác suất cộng dồn.

Trong khi đó, **Logistic Regression** và **LinearSVC** lại hoạt động tốt hơn hẳn sau khi xử lý sâu vì chúng giải quyết được vấn đề đa cộng tuyến (multicollinearity) giữa các biến thể của từ.

---

### 3. Mất sắc thái cảm xúc đặc thù của dạng từ (Word Forms)

Trong phân tích cảm xúc (Sentiment Analysis):

* Từ gốc **"fit"** (động từ) có thể mang tính trung tính trong nhiều ngữ cảnh.
* Dạng biến thể **"fitting"** (tính từ) hoặc **"fitted"** lại mang sắc thái khen ngợi độ vừa vặn mạnh hơn rất nhiều.
* Từ gốc **"disappoint"** khác hẳn sắc thái tiêu cực cực độ của tính từ **"disappointed"**.

Việc gộp tất cả về từ gốc (Lemma) vô tình làm phẳng (flatten) và nhạt đi sắc thái biểu cảm mà Naive Bayes vốn dựa vào để tính toán tần suất lớp.

---

### Cách khắc phục trong `modules/text_pipeline.py`

Chỉ cần đổi `GaussianNB` sang **`MultinomialNB`** hoặc **`ComplementNB`** (mô hình Naive Bayes tối ưu riêng cho dữ liệu lệch nhãn và TF-IDF), bạn sẽ thấy hiệu năng của Naive Bayes tăng vọt kể cả khi tiền xử lý sâu:

Mở file `modules/text_pipeline.py` và sửa lại `models_config` trong hàm `train_eval_ml_models`:

```python
from sklearn.naive_bayes import MultinomialNB, ComplementNB

def train_eval_ml_models(features_dict, y_train, y_test, model_dir=DEFAULT_MODEL_DIR):
    os.makedirs(model_dir, exist_ok=True)
    results = []
    
    # ⚡ Thay GaussianNB bằng MultinomialNB hoặc ComplementNB
    models_config = {
        'LOGISTIC': lambda: LogisticRegression(max_iter=1000), 
        'SVM': lambda: LinearSVC(dual='auto', max_iter=2000), 
        'NAIVE_BAYES': lambda: ComplementNB() # 👈 Dùng ComplementNB tốt nhất cho TF-IDF lệch nhãn
    }
    
    # ... (giữ nguyên phần còn lại của hàm)

```

**Lưu ý:** Khi đổi thuật toán, nhớ xóa cache cũ bằng lệnh `rm -rf models/*` để hàm nạp mô hình Naive Bayes mới.