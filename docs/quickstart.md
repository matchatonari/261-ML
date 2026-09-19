Lựa chọn **Bộ gợi ý 2: Mảng Thương mại điện tử & Khách hàng (E-Commerce & Retail)** là một hướng đi rất phù hợp với thực tế doanh nghiệp, dữ liệu dễ khai thác và thuận tiện để viết báo cáo.

Dưới đây là thiết kế chi tiết từng bài tập, mã nguồn mẫu tải dữ liệu tự động trên Google Colab và kịch bản triển khai đáp ứng trọn vẹn yêu cầu bài tập lớn.

---

### 1. Tổng quan kế hoạch chọn Tập dữ liệu (Datasets)

| Bài tập | Tập dữ liệu đề xuất trên Kaggle | Đặc điểm kỹ thuật đáp ứng đề bài |
| --- | --- | --- |
| **Bài 1: Tabular** | **[E-Commerce Customer Churn Analysis and Prediction](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction?utm_source=gemini)** | • **Missing values**: Có ở các cột `Tenure`, `WarehouseToHome`, `HourSpendOnApp`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`.

<br>

<br>• **Categorical values**: `PreferredLoginDevice`, `CityTier`, `PreferredPaymentMode`, `Gender`, `PreferedOrderCat`, `MaritalStatus`.

 |
| **Bài 2: Text** | **[Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews?utm_source=gemini)** | • Đa dạng văn bản nhận xét (`Review Text`).<br>

<br>• Đa dạng nhãn: Phân loại đa lớp theo mức đánh giá (`Rating`: 1-5 sao) hoặc phân loại nhị phân (`Recommended IND`: 0/1).

 |
| **Bài 3: Image** | **[Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small?utm_source=gemini)** | • Hơn 42,000 ảnh sản phẩm thương mại điện tử với độ phân giải gọn nhẹ ($80 \times 60$ px hoặc $224 \times 224$ px), chạy rất nhanh trên Colab GPU.

<br>

<br>• Đa dạng lớp phân loại (`articleType`, `baseColour`, `season`). |

---

### 2. Kịch bản triển khai & Mã nguồn chi tiết từng bài

#### Tải dữ liệu tự động trên Colab (Không dùng Google Drive)

Đề bài yêu cầu không mount Google Drive cá nhân mà tự động tải dữ liệu từ nguồn công khai. Bạn cài đặt thư viện `kagglehub` để tải trực tiếp trong notebook:

```python
!pip install kagglehub scikit-learn pandas numpy matplotlib seaborn torch torchvision transformers -q

import kagglehub

# Tải dữ liệu tự động
path_tabular = kagglehub.dataset_download("ankitverma2010/ecommerce-customer-churn-analysis-and-prediction")
path_text = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
path_image = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")

print("Tabular Path:", path_tabular)
print("Text Path:", path_text)
print("Image Path:", path_image)

```

---

#### Bài 1: Pipeline dữ liệu bảng (Tabular - Customer Churn)

Cần xây dựng pipeline truyền thống linh hoạt cho phép thay đổi cấu hình từng bước:

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# 1. Đọc dữ liệu & Tách features/target
df = pd.read_excel(f"{path_tabular}/E Commerce Dataset.xlsx", sheet_name="E Comm")
X = df.drop(columns=['CustomerID', 'Churn'])
y = df['Churn']

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Xây dựng Pipeline có thể cấu hình linh hoạt (Ví dụ Cấu hình A)
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)), # Hoặc SimpleImputer(strategy='median')
    ('scaler', StandardScaler())             # Hoặc MinMaxScaler(feature_range=(0, 1))
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
])

# Pipeline hoàn chỉnh kết hợp Giảm số chiều (PCA) và Mô hình phân loại
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('pca', PCA(n_components=0.95)), # Giữ lại 95% phương sai
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Huấn luyện
pipeline.fit(X_train, y_train)
print("Test Score:", pipeline.score(X_test, y_test))

```

---

#### Bài 2: Pipeline văn bản (Text - Product Reviews)

Cần kết hợp phương pháp trích xuất đặc trưng truyền thống (TF-IDF) và hiện đại (Transformer Embeddings), sau đó lưu file `.npy` / `.h5`:

```python
import os
import torch
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModel

# 1. Tải & Tiền xử lý dữ liệu cơ bản
df_text = pd.read_csv(f"{path_text}/Womens Clothing E-Commerce Reviews.csv")
df_text = df_text.dropna(subset=['Review Text'])
texts = df_text['Review Text'].tolist()[:2000] # Lấy mẫu để chạy nhanh trên thử nghiệm
labels = df_text['Recommended IND'].values[:2000]

# 2a. Trích xuất đặc trưng truyền thống: TF-IDF
tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
X_tfidf = tfidf.fit_transform(texts).toarray()

# 2b. Trích xuất đặc trưng hiện đại: DistilBERT Embeddings
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
model = AutoModel.from_pretrained('distilbert-base-uncased').to(device)

def extract_bert_embeddings(text_list, batch_size=32):
    model.eval()
    embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            # Lấy vector [CLS] đại diện cho câu
            cls_embeds = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_embeds)
    return np.vstack(embeddings)

X_bert = extract_bert_embeddings(texts)

# 3. Lưu file npy đúng yêu cầu đề bài
os.makedirs("features", exist_ok=True)
np.save("features/text_tfidf_features.npy", X_tfidf)
np.save("features/text_bert_features.npy", X_bert)
np.save("features/text_labels.npy", labels)

print("Đã trích xuất và lưu đặc trưng văn bản thành công vào thư mục features/!")

```

---

#### Bài 3: Pipeline hình ảnh (Image - Fashion Products)

Cần trích xuất đặc trưng bằng mô hình học sâu huấn luyện trước (Pretrained CNN/ViT) và lưu thành file `.npy` / `.h5` trước khi đưa vào mô hình truyền thống:

```python
import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np

# 1. Đọc danh sách ảnh
df_img = pd.read_csv(f"{path_image}/styles.csv", on_bad_lines='skip')
df_img = df_img.dropna(subset=['articleType']).head(3000) # Lấy 3000 mẫu đại diện

# Transform chuẩn cho ResNet
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Khởi tạo mô hình Pretrained ResNet50 làm Feature Extractor
resnet = models.resnet50(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1]) # Bỏ lớp FC cuối
resnet.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
resnet.to(device)

# 3. Trích xuất đặc trưng ảnh
image_features = []
valid_indices = []

img_dir = f"{path_image}/images"
for idx, row in df_img.iterrows():
    img_path = os.path.join(img_dir, f"{row['id']}.jpg")
    if os.path.exists(img_path):
        try:
            image = Image.open(img_path).convert('RGB')
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = resnet(tensor).squeeze().cpu().numpy()
            image_features.append(feat)
            valid_indices.append(idx)
        except Exception:
            continue

X_img_features = np.array(image_features)
y_img_labels = df_img.loc[valid_indices, 'articleType'].values

# 4. Lưu file npy
np.save("features/image_resnet_features.npy", X_img_features)
np.save("features/image_labels.npy", y_img_labels)

print(f"Đã trích xuất xong {X_img_features.shape[0]} vector đặc trưng ảnh vào features/!")

```

---

### 3. Cấu trúc Repository GitHub chuẩn điểm tối đa (+5% Bonus)

Đề bài tặng **+5% điểm thưởng** khi công bố mã nguồn trên GitHub với cấu trúc thư mục rõ ràng và file `README.md` đầy đủ thông tin.

```text
my-ml-assignment/
├── notebooks/
│   ├── 01_tabular_pipeline.ipynb
│   ├── 02_text_pipeline.ipynb
│   └── 03_image_pipeline.ipynb
├── modules/
│   ├── preprocessing.py
│   └── feature_extraction.py
├── features/            # Nơi lưu file .npy / .h5 trích xuất
│   ├── text_tfidf_features.npy
│   ├── text_bert_features.npy
│   └── image_resnet_features.npy
├── reports/
│   └── ML_Assignment_Report.pdf
├── .gitignore
├── requirements.txt
└── README.md

```

#### File `README.md` mẫu đạt chuẩn rubric:

> ## ĐỒ ÁN MÔN HỌC: HỌC MÁY (MACHINE LEARNING)
> 
> 
> **Học kỳ I - Năm học 2026-2027** | **Trường Đại học Bách Khoa, ĐHQG-HCM**
> * **Giảng viên hướng dẫn**: [Tên Giảng Viên]
> * **Nhóm thực hiện**: [Tên Nhóm]
> * Nguyễn Văn A - MSSV: 22xxxxx - Email: a.nguyen@hcmut.edu.vn (Đóng góp: 33.3%)
> * Trần Thị B - MSSV: 22xxxxx - Email: b.tran@hcmut.edu.vn (Đóng góp: 33.3%)
> * Lê Văn C - MSSV: 22xxxxx - Email: c.le@hcmut.edu.vn (Đóng góp: 33.4%)
> 
> 
> 
> 
> ### Mục tiêu dự án
> 
> 
> Xây dựng pipeline học máy truyền thống và học sâu trên 3 loại dữ liệu trong mảng Thương mại điện tử:
> 1. **Dữ liệu bảng (Tabular)**: Dự đoán nguy cơ rời bỏ dịch vụ của khách hàng (Customer Churn).
> 2. **Dữ liệu văn bản (Text)**: Phân loại nhận xét đánh giá sản phẩm (Product Review Sentiment).
> 3. **Dữ liệu hình ảnh (Image)**: Phân loại danh mục sản phẩm thời trang (Fashion Category Classification).
> 
> 
> ### Hướng dẫn chạy Notebook
> 
> 
> Mở trực tiếp Notebook trên Google Colab qua các liên kết bên dưới và chọn `Runtime -> Run all`:
> * [suspicious link removed]
> * [suspicious link removed]
> * [suspicious link removed]
> 
> 

---

### 4. Lời khuyên lấy điểm tối đa phần Mở rộng (+5% Deep Learning)

* **Đối với Bài 2**: Viết thêm 1 đoạn code fine-tune toàn bộ mô hình DistilBERT (End-to-End) thay vì chỉ lấy embedding cố định. So sánh F1-score giữa: `DistilBERT + Logistic Regression` vs `Fine-tuned DistilBERT`.


* **Đối với Bài 3**: Viết thêm 1 mạng CNN tự dựng đơn giản hoặc fine-tune ResNet50 (End-to-End). So sánh Accuracy giữa: `ResNet Features + SVM` vs `Fine-tuned ResNet`.



---

Để giúp bạn bắt tay vào làm nhanh nhất, tôi có thể hỗ trợ tiếp theo:

1. **Viết sẵn template khung báo cáo PDF** (cấu trúc mục EDA, bảng phân công công việc, biểu đồ so sánh mô hình).
2. **Cung cấp mã nguồn EDA hoàn chỉnh bằng Seaborn/Matplotlib** cho 1 trong 3 bài tập trên.
3. **Viết đoạn code Fine-tune Deep Learning End-to-End** để lấy trọn 5% điểm thưởng mở rộng.