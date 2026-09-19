import os
import torch
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModel

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps') # Cho Macbook Apple Silicon
    return torch.device('cpu')

def run_text_pipeline(data_dir, output_dir="features", sample_size=2000):
    os.makedirs(output_dir, exist_ok=True)
    
    csv_path = os.path.join(data_dir, "Womens Clothing E-Commerce Reviews.csv")
    df = pd.read_csv(csv_path).dropna(subset=['Review Text'])
    
    # Lấy sample_size để chạy thử nhanh trên local
    df_sample = df.head(sample_size)
    texts = df_sample['Review Text'].tolist()
    labels = df_sample['Recommended IND'].values

    print(f"--- Đang xử lý {len(texts)} văn bản ---")

    # 1. Trích xuất đặc trưng truyền thống: TF-IDF
    print("1. Trích xuất TF-IDF...")
    tfidf = TfidfVectorizer(max_features=3000, stop_words='english')
    X_tfidf = tfidf.fit_transform(texts).toarray()

    # 2. Trích xuất đặc trưng Deep Learning: DistilBERT Embeddings
    print("2. Trích xuất DistilBERT Embeddings...")
    device = get_device()
    print(f"Sử dụng thiết bị: {device}")

    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    model = AutoModel.from_pretrained('distilbert-base-uncased').to(device)
    model.eval()

    batch_size = 32
    bert_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            # Lấy vector [CLS] đại diện
            cls_embeds = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            bert_embeddings.append(cls_embeds)

    X_bert = np.vstack(bert_embeddings)

    # 3. Lưu file .npy vào thư mục features/
    np.save(os.path.join(output_dir, "text_tfidf_features.npy"), X_tfidf)
    np.save(os.path.join(output_dir, "text_bert_features.npy"), X_bert)
    np.save(os.path.join(output_dir, "text_labels.npy"), labels)
    print(f"-> Đã lưu các đặc trưng văn bản vào '{output_dir}/'")

    # 4. Đánh giá sơ bộ mô hình truyền thống trên 2 loại đặc trưng
    clf_tfidf = LogisticRegression().fit(X_tfidf, labels)
    clf_bert = LogisticRegression().fit(X_bert, labels)

    print("\n--- KẾT QUẢ BÀI 2 (TEXT) ---")
    print(f"Accuracy (TF-IDF + Logistic Regression): {accuracy_score(labels, clf_tfidf.predict(X_tfidf)):.4f}")
    print(f"Accuracy (DistilBERT + Logistic Regression): {accuracy_score(labels, clf_bert.predict(X_bert)):.4f}")

if __name__ == "__main__":
    import kagglehub
    path = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
    run_text_pipeline(path)