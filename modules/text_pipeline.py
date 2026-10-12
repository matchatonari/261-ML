import os
import torch
import joblib
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm  # `tqdm.auto` tự động tối ưu giao diện cho cả Terminal lẫn Jupyter Notebook
from collections import Counter

import re
import nltk
from nltk.corpus import wordnet, stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, GaussianNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel

# -------------------------------------------------------------
# 0. ĐỊNH VỊ THƯ MỤC GỐC DỰ ÁN & THIẾT BỊ
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_FEATURE_DIR = os.path.join(BASE_DIR, "features")
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_REPORT_DIR = os.path.join(BASE_DIR, "reports")

# Bảng mở rộng từ viết tắt tiếng Anh (Contraction Mapping)
CONTRACTION_MAP = {
    "can't": "can not", "won't": "will not", "n't": " not",
    "'s": " is", "'re": " are", "'d": " would", "'ll": " will",
    "'m": " am", "'ve": " have"
}

# ⚡ 1. KHỞI TẠO BÊN NGOÀI HÀM (Chỉ khởi tạo 1 lần duy nhất khi import module)
LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words('english'))

# ⚡ 2. BIÊN DỊCH SẴN REGEX (COMPILED REGEX) ĐỂ XỬ LÝ CHUỖI CỰC NHANH
CONTRACTION_RE = re.compile('(%s)' % '|'.join(map(re.escape, CONTRACTION_MAP.keys())))
ELONGATED_RE = re.compile(r'(.)\1{2,}')
NON_ALPHA_RE = re.compile(r'[^a-z\s]')

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def get_wordnet_pos(treebank_tag):
    """Ánh xạ nhãn POS Tag của NLTK sang chuẩn WordNet POS để Lemmatize chính xác 100%"""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def expand_contractions(text):
    return CONTRACTION_RE.sub(lambda match: CONTRACTION_MAP[match.group(0)], text)

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

def preprocess_text(text):
    """Quy trình Tiền xử lý Văn bản Tối ưu Tốc độ"""
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Mở rộng từ viết tắt bằng Compiled Regex (Nhanh gấp 10 lần loop replace)
    text = expand_contractions(text)
        
    # 3. Giảm từ kéo dài quá đà (loooove -> love)
    text = ELONGATED_RE.sub(r'\1\1', text)
    
    # 4. Loại bỏ số, ký tự đặc biệt
    text = NON_ALPHA_RE.sub(' ', text)
    
    # 5. Tokenize & Filter Stopwords bằng biến toàn cục STOP_WORDS
    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    
    if not tokens:
        return ""
        
    # 6. POS Tagging & Lemmatize
    tagged_tokens = pos_tag(tokens)
    lemmatized_tokens = [
        LEMMATIZER.lemmatize(word, get_wordnet_pos(tag)) 
        for word, tag in tagged_tokens
    ]
    
    return " ".join(lemmatized_tokens)

# -------------------------------------------------------------
# 1B. BÁO CÁO EDA VĂN BẢN CHUYÊN SÂU
# -------------------------------------------------------------
def generate_text_eda(df, text_col='Review Text', label_col='Recommended IND', report_dir=DEFAULT_REPORT_DIR):
    os.makedirs(report_dir, exist_ok=True)
    eda_path = os.path.join(report_dir, "eda_text_analysis.png")
    
    df_eda = df.copy()
    
    # STEP 1: TIỀN XỬ LÝ DỮ LIỆU
    df_eda['cleaned_text'] = Parallel(n_jobs=-1)(
        delayed(preprocess_text)(text) for text in tqdm(df['Review Text'], desc="⚡ Preprocessing Text")
    )
    
    # STEP 2: ĐẾM ĐỘ DÀI VĂN BẢN, SỐ TỪ, SỐ KÝ TỰ
    df_eda['char_count'] = df_eda[text_col].astype(str).apply(len)
    df_eda['word_count'] = df_eda['cleaned_text'].apply(lambda x: len(x.split()))
    df_eda['avg_word_len'] = df_eda['char_count'] / (df_eda[text_col].astype(str).apply(lambda x: len(x.split())) + 1e-5)
    
    # STEP 3: PHÂN PHỐI NHÃN (LABEL DISTRIBUTION)
    label_counts = df_eda[label_col].value_counts(normalize=True) * 100
    
    # STEP 4: TẦN SUẤT & XÁC SUẤT N-GRAM (UNIGRAM, BIGRAM, TRIGRAM)
    def compute_ngram_probs(corpus, ngram_range=(1, 1), top_k=10):
        vec = CountVectorizer(ngram_range=ngram_range)
        X = vec.fit_transform(corpus)
        counts = np.asarray(X.sum(axis=0)).flatten()
        total_ngrams = counts.sum()
        
        words = vec.get_feature_names_out()
        freq_list = sorted(zip(words, counts), key=lambda x: x[1], reverse=True)[:top_k]
        
        # P(ngram) = count(ngram) / total_ngrams
        return [{'ngram': w, 'count': int(c), 'prob': c / total_ngrams} for w, c in freq_list]

    unigram_stats = compute_ngram_probs(df_eda['cleaned_text'], (1, 1), top_k=10)
    bigram_stats = compute_ngram_probs(df_eda['cleaned_text'], (2, 2), top_k=10)
    trigram_stats = compute_ngram_probs(df_eda['cleaned_text'], (3, 3), top_k=5)

    # STEP 5: PHÂN TÍCH CẶP TỪ ĐI CHUNG & XÁC SUẤT ĐIỀU KIỆN P(w2 | w1)
    # P(w2 | w1) = Count(w1, w2) / Count(w1)
    unigram_map = {item['ngram']: item['count'] for item in compute_ngram_probs(df_eda['cleaned_text'], (1, 1), top_k=500)}
    collocations = []
    for bg in bigram_stats:
        w1, w2 = bg['ngram'].split()
        if w1 in unigram_map and unigram_map[w1] > 0:
            cond_prob = bg['count'] / unigram_map[w1]
            collocations.append({
                'pair': bg['ngram'],
                'count': bg['count'],
                'p_bigram': bg['prob'],
                'p_cond_w2_given_w1': cond_prob
            })

    # -------------------------------------------------------------
    # STEP 6: TRƯỜNG TỪ VỰNG ĐỐI SÁNH ĐẶC TRƯNG (LOG-ODDS RATIO)
    # -------------------------------------------------------------
    # min_df=10 để loại bỏ các từ hiếm/gõ sai nhiễu hạt
    vec_diff = CountVectorizer(min_df=10)
    
    # Vector hóa riêng cho từng nhóm nhãn
    X_pos = vec_diff.fit_transform(df_eda[df_eda[label_col] == 1]['cleaned_text'])
    X_neg = vec_diff.transform(df_eda[df_eda[label_col] == 0]['cleaned_text'])
    
    vocab = vec_diff.get_feature_names_out()
    
    # Tính tổng số từ trong từng lớp + Laplace Smoothing (+1)
    counts_pos = np.asarray(X_pos.sum(axis=0)).flatten() + 1
    counts_neg = np.asarray(X_neg.sum(axis=0)).flatten() + 1
    
    p_pos = counts_pos / counts_pos.sum()
    p_neg = counts_neg / counts_neg.sum()
    
    # Tỉ lệ Log-Odds thể hiện mức độ "đặc quyền" của từ cho từng nhãn
    log_odds = np.log2(p_pos / p_neg)
    
    df_vocab_scores = pd.DataFrame({'word': vocab, 'score': log_odds})
    
    # Top 10 từ thể hiện rõ nhất bản chất Nhãn 1 (Score cao nhất)
    top_pos_lexical = df_vocab_scores.sort_values(by='score', ascending=False).head(10)
    
    # Top 10 từ thể hiện rõ nhất bản chất Nhãn 0 (Score thấp nhất - lấy trị tuyệt đối)
    top_neg_lexical = df_vocab_scores.sort_values(by='score', ascending=True).head(10)
    top_neg_lexical['abs_score'] = top_neg_lexical['score'].abs()

    # -------------------------------------------------------------
    # VẼ VÀ LƯU 6 ĐỒ THỊ EDA GRID 2x3
    # -------------------------------------------------------------
    if not os.path.exists(eda_path):
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 1. Phân phối nhãn
        sns.countplot(x=label_col, data=df_eda, ax=axes[0, 0], palette='Set2')
        axes[0, 0].set_title("1. Phân phối nhãn (0 vs 1)")
        
        # 2. Phân phối số từ
        sns.histplot(df_eda['word_count'], bins=25, kde=True, ax=axes[0, 1], color='teal')
        axes[0, 1].set_title("2. Phân phối số từ sau tiền xử lý")
        
        # 3. Top Unigrams & Xác suất P(w)
        u_words = [u['ngram'] for u in unigram_stats]
        u_probs = [u['prob'] for u in unigram_stats]
        axes[0, 2].barh(u_words[::-1], u_probs[::-1], color='skyblue')
        axes[0, 2].set_title("3. Top 10 Unigrams - Xác suất P(w)")
        
        # 4. Top Bigrams & Xác suất P(w1, w2)
        b_words = [b['ngram'] for b in bigram_stats]
        b_probs = [b['prob'] for b in bigram_stats]
        axes[1, 0].barh(b_words[::-1], b_probs[::-1], color='purple')
        axes[1, 0].set_title("4. Cặp từ đi chung - Xác suất P(w1, w2)")
        
        # 5. Trường từ vựng ĐẶC TRƯNG TÍCH CỰC (Nhãn 1)
        axes[1, 1].barh(top_pos_lexical['word'][::-1], top_pos_lexical['score'][::-1], color='forestgreen')
        axes[1, 1].set_title("5. Từ vựng đặc trưng vượt trội Nhãn 1 (Log-Odds)")
        axes[1, 1].set_xlabel("Độ áp đảo (Log-Odds Ratio)")

        # 6. Trường từ vựng ĐẶC TRƯNG TIÊU CỰC (Nhãn 0)
        axes[1, 2].barh(top_neg_lexical['word'][::-1], top_neg_lexical['abs_score'][::-1], color='crimson')
        axes[1, 2].set_title("6. Từ vựng đặc trưng vượt trội Nhãn 0 (Log-Odds)")
        axes[1, 2].set_xlabel("Độ áp đảo (Log-Odds Ratio)")
        
        plt.tight_layout()
        plt.savefig(eda_path)
        plt.close()

    return {
        'total_samples': len(df_eda),
        'avg_char_count': df_eda['char_count'].mean(),
        'avg_word_count': df_eda['word_count'].mean(),
        'avg_word_len': df_eda['avg_word_len'].mean(),
        'label_distribution': label_counts.to_dict(),
        'unigrams': unigram_stats,
        'bigrams': bigram_stats,
        'trigrams': trigram_stats,
        'collocations': collocations,
        'pos_lexical_field': top_pos_lexical.to_dict(orient='records'),
        'neg_lexical_field': top_neg_lexical.to_dict(orient='records'),
        'eda_image_path': eda_path
    }


# -------------------------------------------------------------
# 2. TRÍCH XUẤT ĐẶC TRƯNG & PRE-TOKENIZE DỮ LIỆU
# -------------------------------------------------------------
def extract_or_load_features(X_train_clean, X_test_clean, X_train_raw, X_test_raw, y_train, y_test, 
                            output_dir=DEFAULT_FEATURE_DIR, max_length=128):
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()
    
    tfidf_npy = os.path.join(output_dir, "text_tfidf_features.npy")
    bert_npy = os.path.join(output_dir, "text_bert_features.npy")
    labels_npy = os.path.join(output_dir, "text_labels.npy")

    expected_total = len(X_train_clean) + len(X_test_clean)
    cache_hit = False

    if os.path.exists(tfidf_npy) and os.path.exists(bert_npy) and os.path.exists(labels_npy):
        X_tfidf_all = np.load(tfidf_npy)
        X_bert_all = np.load(bert_npy)
        if len(X_tfidf_all) == expected_total:
            cache_hit = True

    if not cache_hit:
        # A. TF-IDF dùng văn bản ĐÃ LÀM SẠCH (Clean Text)
        tfidf = TfidfVectorizer(max_features=3000)
        X_train_tfidf = tfidf.fit_transform(X_train_clean).toarray()
        X_test_tfidf = tfidf.transform(X_test_clean).toarray()
        X_tfidf_all = np.vstack([X_train_tfidf, X_test_tfidf])

        # B. DistilBERT dùng văn bản GỐC (Raw Text) để giữ ngữ cảnh/ngữ pháp
        tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        bert_base = AutoModel.from_pretrained('distilbert-base-uncased').to(device)
        bert_base.eval()

        def extract_embeds_fast(text_list, batch_size=256):
            encodings = tokenizer(
                [str(t) for t in text_list], 
                padding=True, 
                truncation=True, 
                max_length=max_length, 
                return_tensors="pt"
            )
            ds = TensorDataset(encodings['input_ids'], encodings['attention_mask'])
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=(device.type == 'cuda'))
            
            embeds = []
            with torch.no_grad():
                for batch_ids, batch_mask in tqdm(loader, desc="⚡ Trích xuất DistilBERT Embeddings"):
                    batch_ids = batch_ids.to(device, non_blocking=True)
                    batch_mask = batch_mask.to(device, non_blocking=True)
                    out = bert_base(input_ids=batch_ids, attention_mask=batch_mask)
                    embeds.append(out.last_hidden_state[:, 0, :].cpu().numpy())
            return np.vstack(embeds)

        X_train_bert = extract_embeds_fast(X_train_raw)
        X_test_bert = extract_embeds_fast(X_test_raw)
        X_bert_all = np.vstack([X_train_bert, X_test_bert])

        np.save(tfidf_npy, X_tfidf_all)
        np.save(bert_npy, X_bert_all)
        np.save(labels_npy, np.concatenate([y_train, y_test]))

    split_idx = len(X_train_clean)
    return {
        'X_train_tfidf': X_tfidf_all[:split_idx],
        'X_test_tfidf': X_tfidf_all[split_idx:],
        'X_train_bert': X_bert_all[:split_idx],
        'X_test_bert': X_bert_all[split_idx:],
        'cache_hit': cache_hit
    }


# -------------------------------------------------------------
# 3. MÔ HÌNH DEEP LEARNING FINE-TUNING (CHỈ LƯU CLASSIFIER HEAD)
# -------------------------------------------------------------
class BERTClassifier(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased', num_classes=2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_rep = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_rep))


def train_or_load_fine_tuned_bert(X_train_text, y_train, X_test_text, y_test, 
                                  model_dir=DEFAULT_MODEL_DIR, epochs=2, batch_size=64, max_len=128):
    os.makedirs(model_dir, exist_ok=True)
    device = get_device()
    # Đặt lại tên file để tránh nhầm với file checkpoint cũ bị nặng
    model_path = os.path.join(model_dir, "fine_tuned_bert_head.pth")
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    model = BERTClassifier().to(device)

    # ⚡ Ép kiểu y_train và y_test sang numpy array
    y_train_np = np.array(y_train)
    y_test_np = np.array(y_test)

    if os.path.exists(model_path):
        print(f"⚡ [CACHE HIT] Đang nạp Classifier Head từ {model_path}...")
        # CHỈ LOAD CLASSIFIER HEAD
        classifier_weights = torch.load(model_path, map_location=device, weights_only=True)
        model.classifier.load_state_dict(classifier_weights)
        cache_hit = True
    else:
        cache_hit = False
        
        print("\n⚡ [PRE-TOKENIZING] Đang mã hóa toàn bộ văn bản sang Tensor...")
        train_encodings = tokenizer([str(t) for t in X_train_text], padding='max_length', truncation=True, max_length=max_len, return_tensors="pt")

        train_ds = TensorDataset(
            train_encodings['input_ids'], 
            train_encodings['attention_mask'], 
            torch.tensor(y_train_np, dtype=torch.long)
        )
        
        use_pin = (device.type == 'cuda')
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_pin)

        optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(epochs):
            pbar = tqdm(train_loader, desc=f"🚀 Fine-tuning BERT [Epoch {epoch+1}/{epochs}]")
            for batch_ids, batch_mask, batch_y in pbar:
                optimizer.zero_grad()
                
                input_ids = batch_ids.to(device, non_blocking=True)
                attention_mask = batch_mask.to(device, non_blocking=True)
                targets = batch_y.to(device, non_blocking=True)

                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # CHỈ LƯU TRỌNG SỐ CỦA CLASSIFIER HEAD (FILE CHỈ VÀI KB)
        torch.save(model.classifier.state_dict(), model_path)
        print(f"✅ Đã lưu gọn Classifier Head vào {model_path}")

    # Đánh giá hiệu năng trên tập Test
    test_encodings = tokenizer([str(t) for t in X_test_text], padding='max_length', truncation=True, max_length=max_len, return_tensors="pt")

    test_ds = TensorDataset(
        test_encodings['input_ids'], 
        test_encodings['attention_mask'], 
        torch.tensor(y_test_np, dtype=torch.long)
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model.eval()
    preds, true_labels = [], []
    with torch.no_grad():
        for batch_ids, batch_mask, batch_y in test_loader:
            input_ids = batch_ids.to(device)
            attention_mask = batch_mask.to(device)
            outputs = model(input_ids, attention_mask)
            preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            true_labels.extend(batch_y.numpy())

    return {
        'accuracy': accuracy_score(true_labels, preds),
        'f1_score': f1_score(true_labels, preds, average='weighted'),
        'cache_hit': cache_hit
    }


# -------------------------------------------------------------
# 4. HUẤN LUYỆN MACHINE LEARNING TRUYỀN THỐNG
# -------------------------------------------------------------
def train_eval_ml_models(features_dict, y_train, y_test, model_dir=DEFAULT_MODEL_DIR):
    os.makedirs(model_dir, exist_ok=True)
    results = []

    # Danh sách các tập đặc trưng (TF-IDF và BERT)
    feature_sets = [
        ('TF-IDF', features_dict['X_train_tfidf'], features_dict['X_test_tfidf']),
        ('DistilBERT-Embed', features_dict['X_train_bert'], features_dict['X_test_bert'])
    ]

    for feat_name, X_tr, X_te in feature_sets:
        # Kiểm tra xem dữ liệu có chứa số âm không để chọn đúng biến thể Naive Bayes
        has_negative_values = (X_tr.min() < 0)
        
        models = {
            'LOGISTIC': LogisticRegression(max_iter=1000),
            'SVM': LinearSVC(dual='auto', max_iter=2000),
            'NAIVE_BAYES': GaussianNB() if has_negative_values else ComplementNB()
        }

        for model_name, model in models.items():
            model_file = os.path.join(model_dir, f"{feat_name.lower()}_{model_name.lower()}_model.joblib")

            if os.path.exists(model_file):
                model = joblib.load(model_file)
            else:
                model.fit(X_tr, y_train)
                joblib.dump(model, model_file)

            preds = model.predict(X_te)
            
            results.append({
                'Feature': feat_name,
                'Model': model_name,
                'Accuracy': accuracy_score(y_test, preds),
                'F1-Score': f1_score(y_test, preds, average='weighted')
            })

    return pd.DataFrame(results)