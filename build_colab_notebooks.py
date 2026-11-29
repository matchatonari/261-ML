"""Dựng lại các notebook Colab cho Bài 2 (text) và Bài 3 (image).

Chạy:  python build_colab_notebooks.py
Sinh ra:
  notebooks/02_text.ipynb   - Colab "Run all", tải dữ liệu Kaggle công khai, không mount Drive
  notebooks/03_image.ipynb  - Colab "Run all", tải dataset Fashion Product Images (Kaggle) công khai
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def build_text_notebook() -> dict:
    cells = [
        md(
            """
# Bài 2 · Học máy với dữ liệu văn bản (Women's E-Commerce Clothing Reviews)

**Chạy trên Google Colab:** chọn **Runtime → Run all** (CPU hoặc GPU đều được).

Notebook tự động: cài thư viện, lấy mã nguồn dự án (`modules/`), tải dữ liệu công khai từ Kaggle và chạy toàn bộ pipeline
(EDA văn bản → TF-IDF & DistilBERT embeddings → Logistic Regression / LinearSVC / Naive Bayes → fine-tune DistilBERT head).
Không cần mount Google Drive hay tải file thủ công.

| Bước | Nội dung |
|---|---|
| 1 | Chuẩn bị môi trường: clone repo, cài requirements, tải tài nguyên NLTK |
| 2 | Tải dữ liệu công khai từ Kaggle |
| 3 | EDA văn bản: thống kê từ, n-gram, collocation, trường từ vựng đối sánh |
| 4 | Trích xuất đặc trưng TF-IDF và DistilBERT, lưu `.npy` |
| 5 | Huấn luyện/so sánh mô hình ML truyền thống và fine-tune DistilBERT |
"""
        ),
        code(
            '''
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/matchatonari/261-ML.git"
IN_COLAB = "google.colab" in sys.modules or Path("/content").is_dir()

if IN_COLAB:
    REPO_DIR = Path("/content/261-ML")
    if not (REPO_DIR / "modules" / "text_pipeline.py").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements.txt")])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
else:
    REPO_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))
print("Thư mục làm việc:", REPO_DIR)

import nltk

for pkg in ["wordnet", "stopwords", "omw-1.4", "averaged_perceptron_tagger_eng", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)
'''
        ),
        code(
            '''
import os

import pandas as pd
from IPython.display import Image, display

from modules.text_pipeline import (
    extract_or_load_features,
    generate_text_eda,
    train_eval_ml_models,
    train_or_load_fine_tuned_bert,
)

# Dữ liệu công khai: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
DATA_DIR = REPO_DIR / "data" / "text"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = DATA_DIR / "Womens Clothing E-Commerce Reviews.csv"

if not CSV_PATH.exists():
    import kagglehub

    downloaded = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
    source = next(Path(downloaded).rglob("Womens Clothing E-Commerce Reviews.csv"))
    CSV_PATH.write_bytes(source.read_bytes())

df = pd.read_csv(CSV_PATH).dropna(subset=["Review Text"])
print(f"Đã nạp {len(df)} dòng dữ liệu thô từ {CSV_PATH}")
'''
        ),
        code(
            '''
eda_stats = generate_text_eda(df)

print("==== BÁO CÁO EDA VĂN BẢN & PHÂN TÍCH TỪ VỰNG ====")
print(f"1. Thống kê kích thước: trung bình {eda_stats['avg_word_count']:.1f} từ/bài | {eda_stats['avg_char_count']:.1f} ký tự/bài")
print(f"2. Tỉ lệ nhãn: {eda_stats['label_distribution'][1]:.1f}% tích cực (1) vs {eda_stats['label_distribution'][0]:.1f}% tiêu cực (0)")
print("3. Top unigram:", ", ".join(f"{u['ngram']} ({u['prob'] * 100:.2f}%)" for u in eda_stats["unigrams"][:5]))
print("4. Top bigram:", ", ".join(f"'{b['ngram']}'" for b in eda_stats["bigrams"][:5]))
print("5. Top trigram:", ", ".join(f"'{t['ngram']}'" for t in eda_stats["trigrams"][:3]))

display(Image(filename=eda_stats["eda_image_path"]))
'''
        ),
        code(
            '''
from sklearn.model_selection import train_test_split

from modules.text_pipeline import preprocess_text

# 1. Bản sao dữ liệu sạch cho TF-IDF
df["cleaned_text"] = df["Review Text"].apply(preprocess_text)

# 2. Chia train/test (cùng random_state để khớp nhãn)
X_train_clean, X_test_clean, y_train, y_test = train_test_split(
    df["cleaned_text"], df["Recommended IND"], test_size=0.2, random_state=42, stratify=df["Recommended IND"]
)
X_train_raw, X_test_raw, _, _ = train_test_split(
    df["Review Text"], df["Recommended IND"], test_size=0.2, random_state=42, stratify=df["Recommended IND"]
)

# 3. Trích xuất (hoặc nạp cache) đặc trưng TF-IDF & DistilBERT và lưu .npy
features = extract_or_load_features(X_train_clean, X_test_clean, X_train_raw, X_test_raw, y_train, y_test)

print("CACHE HIT" if features["cache_hit"] else "Đã trích xuất và lưu mới các file .npy vào thư mục features/")
'''
        ),
        code(
            '''
# 1. Các mô hình ML truyền thống
df_results = train_eval_ml_models(features, y_train, y_test)

# 2. Fine-tune DistilBERT đầu cuối (head + embeddings, 2 epoch)
#    NOTEBOOK_FAST=1 (chỉ nên dùng khi thử Run all) giảm còn 1 epoch để tiết kiệm thời gian.
BERT_EPOCHS = 1 if os.environ.get("NOTEBOOK_FAST") == "1" else 2
bert_ft_stats = train_or_load_fine_tuned_bert(X_train_raw, y_train, X_test_raw, y_test, epochs=BERT_EPOCHS)
df_results.loc[len(df_results)] = {
    "Feature": "End-to-End Fine-Tuned BERT",
    "Model": "PyTorch Neural Net",
    "Accuracy": bert_ft_stats["accuracy"],
    "F1-Score": bert_ft_stats["f1_score"],
}

print("==== BẢNG SO SÁNH KẾT QUẢ BÀI 2 ====")
display(df_results.style.highlight_max(subset=["Accuracy", "F1-Score"], color="lightgreen"))
'''
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_image_notebook() -> dict:
    cells = [
        md(
            """
# Bài 3 · Học máy với dữ liệu ảnh (Fashion Product Images)

**Chạy trên Google Colab:** chọn **Runtime → Run all**. Nên dùng **GPU** (Runtime → Change runtime type → T4 GPU), nhưng notebook vẫn chạy được trên CPU (fine-tune sẽ đóng băng các tầng đầu để tăng tốc).

Notebook tự động: cài thư viện, lấy mã nguồn dự án, tải dataset công khai
[`paramaggarwal/fashion-product-images-small`](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) từ Kaggle,
EDA ảnh, trích đặc trưng ResNet18 (lưu `.npy`), so sánh Logistic Regression / SVM / Random Forest / kNN và fine-tune ResNet18.

| Bước | Nội dung |
|---|---|
| 1 | Chuẩn bị môi trường: clone repo, cài requirements |
| 2 | Tải dataset công khai + EDA (kích thước, kênh màu, phân phối nhãn) |
| 3 | Lọc Top-10 nhãn, chia train/val/test |
| 4 | Trích đặc trưng ResNet18 → `features/image/` (`.npy`) |
| 5 | So sánh mô hình ML truyền thống trên đặc trưng ResNet18 |
| 6 | Fine-tune ResNet18 end-to-end và so sánh với pipeline truyền thống |
"""
        ),
        code(
            '''
import os
import random
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/matchatonari/261-ML.git"
IN_COLAB = "google.colab" in sys.modules or Path("/content").is_dir()

if IN_COLAB:
    REPO_DIR = Path("/content/261-ML")
    if not (REPO_DIR / "requirements.txt").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements.txt")])
else:
    REPO_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))

import numpy as np
import pandas as pd
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Thư mục làm việc:", REPO_DIR)
print("Thiết bị:", device, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có")
'''
        ),
        code(
            '''
# Dataset công khai: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
DATA_DIR = REPO_DIR / "data" / "image"
DATA_DIR.mkdir(parents=True, exist_ok=True)
styles_path = DATA_DIR / "styles.csv"
images_dir = DATA_DIR / "images"

if not styles_path.exists() or not images_dir.is_dir():
    import kagglehub

    downloaded = Path(kagglehub.dataset_download("paramaggarwal/fashion-product-images-small"))
    styles_source = next(downloaded.rglob("styles.csv"))
    images_source = styles_source.parent / "images"
    styles_path.write_bytes(styles_source.read_bytes())
    if not images_dir.exists():
        images_dir.symlink_to(images_source, target_is_directory=True)
    print("Đã tải dataset vào", DATA_DIR)

import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

styles_path = DATA_DIR / "styles.csv"
images_dir = DATA_DIR / "images"

# Đọc metadata và chỉ giữ các dòng có file ảnh thực tế
df_raw = pd.read_csv(styles_path, on_bad_lines="skip")
existing = set(os.listdir(images_dir))
df_raw["image_name"] = df_raw["id"].astype(str) + ".jpg"
df_clean = df_raw[df_raw["image_name"].isin(existing)].copy().reset_index(drop=True)
print(f"Số dòng trong metadata: {len(df_raw):,}")
print(f"Số ảnh hợp lệ        : {len(df_clean):,}")

# Kiểm tra kích thước, kênh màu và ảnh hỏng
widths, heights, modes, corrupted = [], [], [], 0
for name in tqdm(df_clean["image_name"], desc="Kiểm tra ảnh"):
    try:
        with Image.open(images_dir / name) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)
            modes.append(img.mode)
    except Exception:
        corrupted += 1
        widths.append(None)
        heights.append(None)
        modes.append("ERROR")

df_clean["width"] = widths
df_clean["height"] = heights
df_clean["aspect_ratio"] = np.round(df_clean["width"] / df_clean["height"], 2)
df_clean["mode"] = modes
df_clean = df_clean[df_clean["mode"] != "ERROR"].reset_index(drop=True)

print(f"\\nẢnh lỗi/hỏng: {corrupted}")
print("Phân bố hệ màu:", df_clean["mode"].value_counts().to_dict())
print(f"Kích thước: rộng {df_clean['width'].min()}–{df_clean['width'].max()}, cao {df_clean['height'].min()}–{df_clean['height'].max()}")
'''
        ),
        code(
            '''
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
axes[0].hist(df_clean["width"].dropna(), bins=30, color="#2b5c8f")
axes[0].set_title("Phân phối chiều rộng ảnh (px)")
axes[1].hist(df_clean["height"].dropna(), bins=30, color="#e07a5f")
axes[1].set_title("Phân phối chiều cao ảnh (px)")
plt.tight_layout()
EDA_PATH = REPO_DIR / "reports" / "image"
EDA_PATH.mkdir(parents=True, exist_ok=True)
plt.savefig(EDA_PATH / "eda_image_analysis.png", dpi=150)
plt.show()

top_labels = df_clean["articleType"].value_counts().head(10)
plt.figure(figsize=(10, 4))
sns.barplot(x=top_labels.values, y=top_labels.index, color="#2b5c8f")
plt.title("10 nhãn articleType phổ biến nhất")
plt.tight_layout()
plt.savefig(EDA_PATH / "label_distribution.png", dpi=150)
plt.show()
'''
        ),
        code(
            '''
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TOP_K = 10
df_valid = df_clean.dropna(subset=["articleType"]).copy()
top_classes = df_valid["articleType"].value_counts().head(TOP_K).index.tolist()
df_filtered = df_valid[df_valid["articleType"].isin(top_classes)].copy().reset_index(drop=True)

le = LabelEncoder()
df_filtered["label"] = le.fit_transform(df_filtered["articleType"])
NUM_CLASSES = len(le.classes_)
print(f"Số mẫu sau lọc Top {TOP_K} lớp: {len(df_filtered):,}")
for idx, cls_name in enumerate(le.classes_):
    print(f"  [{idx}] {cls_name:<15}: {(df_filtered['label'] == idx).sum():,} ảnh")

train_df, temp_df = train_test_split(df_filtered, test_size=0.30, random_state=SEED, stratify=df_filtered["label"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])
train_df, val_df, test_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
print(f"Train {len(train_df):,} | Val {len(val_df):,} | Test {len(test_df):,}")
'''
        ),
        code(
            '''
import time

import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class FashionDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image = Image.open(self.img_dir / self.df.loc[idx, "image_name"]).convert("RGB")
        label = int(self.df.loc[idx, "label"])
        if self.transform:
            image = self.transform(image)
        return image, label


fe_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
NUM_WORKERS = 2 if device.type == "cuda" else 0

resnet_fe = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
resnet_fe.fc = nn.Identity()
resnet_fe = resnet_fe.to(device).eval()


def extract_features(dataloader, model, desc):
    feats, labels = [], []
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc=desc):
            feats.append(model(images.to(device)).cpu().numpy())
            labels.append(targets.numpy())
    return np.vstack(feats), np.concatenate(labels)


FEATURE_DIR = REPO_DIR / "features" / "image"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.time()
loaders = {
    split: DataLoader(FashionDataset(df, images_dir, fe_transform), batch_size=64, shuffle=False, num_workers=NUM_WORKERS)
    for split, df in [("train", train_df), ("val", val_df), ("test", test_df)]
}
X_train_fe, y_train = extract_features(loaders["train"], resnet_fe, "Trích xuất train")
X_val_fe, y_val = extract_features(loaders["val"], resnet_fe, "Trích xuất val")
X_test_fe, y_test = extract_features(loaders["test"], resnet_fe, "Trích xuất test")

np.save(FEATURE_DIR / "X_train_resnet18.npy", X_train_fe)
np.save(FEATURE_DIR / "X_val_resnet18.npy", X_val_fe)
np.save(FEATURE_DIR / "X_test_resnet18.npy", X_test_fe)
np.save(FEATURE_DIR / "y_train.npy", y_train)
np.save(FEATURE_DIR / "y_val.npy", y_val)
np.save(FEATURE_DIR / "y_test.npy", y_test)
np.save(FEATURE_DIR / "label_classes.npy", le.classes_)
print(f"Đã lưu đặc trưng {X_train_fe.shape} vào {FEATURE_DIR} sau {time.time() - t0:.1f}s")
'''
        ),
        code(
            '''
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ml_models = {
    "Logistic Regression": Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED, n_jobs=-1))]
    ),
    "Random Forest (200 trees)": Pipeline(
        [("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))]
    ),
    "SVM (RBF Kernel)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=2.0, random_state=SEED))]),
}

comparison_results = []
for model_name, pipe in ml_models.items():
    t0 = time.time()
    pipe.fit(X_train_fe, y_train)
    train_time = time.time() - t0
    val_pred = pipe.predict(X_val_fe)
    test_pred = pipe.predict(X_test_fe)
    comparison_results.append(
        {
            "Nhóm phương pháp": "Truyền thống (ResNet18 features)",
            "Mô hình": model_name,
            "Val Accuracy": round(accuracy_score(y_val, val_pred), 4),
            "Test Accuracy": round(accuracy_score(y_test, test_pred), 4),
            "Test Macro F1": round(f1_score(y_test, test_pred, average="macro"), 4),
            "Test Weighted F1": round(f1_score(y_test, test_pred, average="weighted"), 4),
            "Train Time (s)": round(train_time, 2),
            "Test Inference (s)": None,
        }
    )
    print(f"Xong {model_name}: Test Acc = {comparison_results[-1]['Test Accuracy']}")

pd.DataFrame(comparison_results)
'''
        ),
        code(
            '''
import copy

train_transform_dl = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

BATCH_SIZE_DL = 64 if device.type == "cuda" else 32
train_loader_dl = DataLoader(FashionDataset(train_df, images_dir, train_transform_dl), batch_size=BATCH_SIZE_DL, shuffle=True, num_workers=NUM_WORKERS)
val_loader_dl = DataLoader(FashionDataset(val_df, images_dir, fe_transform), batch_size=BATCH_SIZE_DL, shuffle=False, num_workers=NUM_WORKERS)
test_loader_dl = DataLoader(FashionDataset(test_df, images_dir, fe_transform), batch_size=BATCH_SIZE_DL, shuffle=False, num_workers=NUM_WORKERS)

dl_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
dl_model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(dl_model.fc.in_features, NUM_CLASSES))

if device.type == "cpu":
    for name, param in dl_model.named_parameters():
        if not any(layer in name for layer in ["layer3", "layer4", "fc"]):
            param.requires_grad = False

dl_model = dl_model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, dl_model.parameters()), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

EPOCHS = 8 if device.type == "cuda" else 3
# NOTEBOOK_FAST=1 (chỉ nên dùng khi thử Run all) giới hạn số epoch để tiết kiệm thời gian.
if os.environ.get("NOTEBOOK_FAST") == "1":
    EPOCHS = 1
best_val_acc, best_wts = 0.0, copy.deepcopy(dl_model.state_dict())
history = {"train_acc": [], "val_acc": []}

t_dl0 = time.time()
for epoch in range(EPOCHS):
    dl_model.train()
    correct, total = 0, 0
    for images, targets in tqdm(train_loader_dl, desc=f"Epoch {epoch + 1}/{EPOCHS} [train]", leave=False):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = dl_model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        correct += (outputs.argmax(1) == targets).sum().item()
        total += targets.size(0)

    dl_model.eval()
    val_correct = val_total = 0
    with torch.no_grad():
        for images, targets in val_loader_dl:
            outputs = dl_model(images.to(device))
            val_correct += (outputs.argmax(1) == targets.to(device)).sum().item()
            val_total += targets.size(0)

    train_acc, val_acc = correct / total, val_correct / val_total
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)
    scheduler.step(val_acc)
    print(f"Epoch {epoch + 1}: train_acc={train_acc:.4f} val_acc={val_acc:.4f}")
    if val_acc > best_val_acc:
        best_val_acc, best_wts = val_acc, copy.deepcopy(dl_model.state_dict())

dl_train_time = time.time() - t_dl0
dl_model.load_state_dict(best_wts)
print(f"Fine-tune xong trong {dl_train_time:.1f}s, val_acc tốt nhất = {best_val_acc:.4f}")
'''
        ),
        code(
            '''
from sklearn.metrics import classification_report, confusion_matrix

dl_model.eval()
preds = []
t0 = time.time()
with torch.no_grad():
    for images, _ in test_loader_dl:
        preds.extend(dl_model(images.to(device)).argmax(1).cpu().numpy())
dl_inf_time = time.time() - t0

comparison_results.append(
    {
        "Nhóm phương pháp": "Học sâu (End-to-End Fine-tuning)",
        "Mô hình": "Fine-tuned ResNet18 (CNN)",
        "Val Accuracy": round(best_val_acc, 4),
        "Test Accuracy": round(accuracy_score(y_test, preds), 4),
        "Test Macro F1": round(f1_score(y_test, preds, average="macro"), 4),
        "Test Weighted F1": round(f1_score(y_test, preds, average="weighted"), 4),
        "Train Time (s)": round(dl_train_time, 2),
        "Test Inference (s)": round(dl_inf_time, 3),
    }
)

df_final_comparison = pd.DataFrame(comparison_results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("==== SO SÁNH TỔNG THỂ: HỌC MÁY TRUYỀN THỐNG vs HỌC SÂU ====")
display(df_final_comparison)
print(classification_report(y_test, preds, target_names=le.classes_, digits=4))

fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
axes[0].plot(range(1, len(history["train_acc"]) + 1), history["train_acc"], "o-", label="Train")
axes[0].plot(range(1, len(history["val_acc"]) + 1), history["val_acc"], "s-", label="Val")
axes[0].set_title("Learning curve ResNet18 fine-tune")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

df_plot = df_final_comparison.sort_values("Test Accuracy")
colors = ["#27ae60" if "Học sâu" in g else "#3498db" for g in df_plot["Nhóm phương pháp"]]
axes[1].barh(df_plot["Mô hình"], df_plot["Test Accuracy"], color=colors)
axes[1].set_xlim(max(0.0, df_plot["Test Accuracy"].min() - 0.08), 1.01)
axes[1].set_title("Test Accuracy")
for i, v in enumerate(df_plot["Test Accuracy"]):
    axes[1].text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=9)

sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[2])
axes[2].set_title("Confusion matrix ResNet18 fine-tune")
axes[2].tick_params(axis="x", rotation=45)

plt.tight_layout()
df_final_comparison.to_csv(EDA_PATH / "image_model_comparison.csv", index=False)
plt.savefig(EDA_PATH / "image_experiment_summary.png", dpi=150, bbox_inches="tight")
torch.save(best_wts, REPO_DIR / "models" / "best_resnet18_finetuned.pth" if (REPO_DIR / "models").mkdir(exist_ok=True) is None else None)
plt.show()
'''
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, notebook: dict) -> None:
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            cell["id"] = f"cell-{index:02d}"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path.name} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    NOTEBOOKS.mkdir(exist_ok=True)
    write_notebook(NOTEBOOKS / "02_text.ipynb", build_text_notebook())
    write_notebook(NOTEBOOKS / "03_image.ipynb", build_image_notebook())
