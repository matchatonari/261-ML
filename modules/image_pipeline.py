import os
import time
import copy
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FashionImageDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = int(row["label"])
        return img, label


def run_image_pipeline(data_dir, output_dir="features", top_k_classes=10, epochs=8, batch_size=64):
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()
    print(f"Đang chạy Image Pipeline trên thiết bị: {device}")

    # 1. Đọc dữ liệu và lọc Top 10 lớp phổ biến nhất (đồng bộ với Notebook)
    styles_csv = os.path.join(data_dir, "styles.csv")
    img_dir = os.path.join(data_dir, "images")

    df = pd.read_csv(styles_csv, on_bad_lines="skip").dropna(subset=["id", "articleType"])
    df["image_path"] = df["id"].apply(lambda x: os.path.join(img_dir, f"{x}.jpg"))
    df = df[df["image_path"].apply(os.path.exists)].copy()

    top_classes = df["articleType"].value_counts().nlargest(top_k_classes).index.tolist()
    df_filtered = df[df["articleType"].isin(top_classes)].copy()

    le = LabelEncoder()
    df_filtered["label"] = le.fit_transform(df_filtered["articleType"])

    # Chia Stratified Train / Val / Test (70 / 15 / 15)
    train_df, temp_df = train_test_split(
        df_filtered, test_size=0.30, random_state=42, stratify=df_filtered["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
    )
    print(f"Số lượng mẫu: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # 2. Khởi tạo Transforms
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader_feat = DataLoader(FashionImageDataset(train_df, eval_transform), batch_size=batch_size, shuffle=False)
    val_loader_feat = DataLoader(FashionImageDataset(val_df, eval_transform), batch_size=batch_size, shuffle=False)
    test_loader_feat = DataLoader(FashionImageDataset(test_df, eval_transform), batch_size=batch_size, shuffle=False)

    # 3. Trích xuất đặc trưng với Pretrained ResNet18
    print("\n--- BƯỚC 1: TRÍCH XUẤT ĐẶC TRƯNG VỚI RESNET18 ---")
    base_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    feature_extractor = nn.Sequential(*list(base_resnet.children())[:-1]).to(device)
    feature_extractor.eval()

    def extract_features(loader):
        feats, labels = [], []
        with torch.no_grad():
            for imgs, lbls in loader:
                imgs = imgs.to(device)
                out = feature_extractor(imgs).view(imgs.size(0), -1)
                feats.append(out.cpu().numpy())
                labels.append(lbls.numpy())
        return np.vstack(feats), np.concatenate(labels)

    X_train, y_train = extract_features(train_loader_feat)
    X_val, y_val = extract_features(val_loader_feat)
    X_test, y_test = extract_features(test_loader_feat)

    # Lưu đặc trưng ra thư mục output_dir
    np.save(os.path.join(output_dir, "X_train_resnet18.npy"), X_train)
    np.save(os.path.join(output_dir, "X_test_resnet18.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)

    # 4. Huấn luyện & Đánh giá các mô hình ML truyền thống
    print("\n--- BƯỚC 2: ĐÁNH GIÁ CÁC MÔ HÌNH ML TRUYỀN THỐNG ---")
    ml_models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "Linear SVM": make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0, random_state=42)),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)),
        "Random Forest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "KNN (Cosine, k=7)": KNeighborsClassifier(n_neighbors=7, metric="cosine", n_jobs=-1),
    }

    results = []
    for name, clf in ml_models.items():
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t0

        t_inf0 = time.time()
        test_preds = clf.predict(X_test)
        inf_time = time.time() - t_inf0

        results.append({
            "Method": "Traditional ML (ResNet18-Embed)",
            "Model": name,
            "Val Acc": round(accuracy_score(y_val, clf.predict(X_val)), 4),
            "Test Acc": round(accuracy_score(y_test, test_preds), 4),
            "Test Macro F1": round(f1_score(y_test, test_preds, average="macro"), 4),
            "Train Time (s)": round(train_time, 2),
            "Inference Time (s)": round(inf_time, 3),
        })

    # 5. Huấn luyện mô hình Deep Learning (End-to-End Fine-tuned ResNet18)
    print("\n--- BƯỚC 3: FINE-TUNING RESNET18 END-TO-END ---")
    train_loader_dl = DataLoader(FashionImageDataset(train_df, train_transform), batch_size=batch_size, shuffle=True)

    dl_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    dl_model.fc = nn.Linear(dl_model.fc.in_features, len(top_classes))
    dl_model = dl_model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(dl_model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_weights = copy.deepcopy(dl_model.state_dict())
    t_dl0 = time.time()

    for epoch in range(epochs):
        dl_model.train()
        for imgs, lbls in train_loader_dl:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(dl_model(imgs), lbls)
            loss.backward()
            optimizer.step()
        scheduler.step()

        dl_model.eval()
        val_preds = []
        with torch.no_grad():
            for imgs, _ in val_loader_feat:
                val_preds.extend(dl_model(imgs.to(device)).argmax(dim=1).cpu().numpy())
        val_acc = accuracy_score(y_val, val_preds)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(dl_model.state_dict())
        print(f"Epoch {epoch+1}/{epochs} - Val Accuracy: {val_acc:.4f}")

    dl_train_time = time.time() - t_dl0
    dl_model.load_state_dict(best_weights)
    torch.save(best_weights, os.path.join(output_dir, "best_resnet18_finetuned.pth"))

    # Đánh giá Fine-tuned ResNet18 trên tập Test
    dl_model.eval()
    dl_test_preds = []
    t_dl_inf0 = time.time()
    with torch.no_grad():
        for imgs, _ in test_loader_feat:
            dl_test_preds.extend(dl_model(imgs.to(device)).argmax(dim=1).cpu().numpy())
    dl_inf_time = time.time() - t_dl_inf0

    results.insert(0, {
        "Method": "Deep Learning (End-to-End)",
        "Model": "Fine-tuned ResNet18",
        "Val Acc": round(best_val_acc, 4),
        "Test Acc": round(accuracy_score(y_test, dl_test_preds), 4),
        "Test Macro F1": round(f1_score(y_test, dl_test_preds, average="macro"), 4),
        "Train Time (s)": round(dl_train_time, 2),
        "Inference Time (s)": round(dl_inf_time, 3),
    })

    df_summary = pd.DataFrame(results)
    df_summary.to_csv(os.path.join(output_dir, "comparison_summary.csv"), index=False)
    print("\n=== BẢNG TỔNG HỢP KẾT QUẢ ===")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    import kagglehub
    path = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
    run_image_pipeline(path)