import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def run_image_pipeline(data_dir, output_dir="features", sample_size=2000):
    os.makedirs(output_dir, exist_ok=True)
    
    styles_csv = os.path.join(data_dir, "styles.csv")
    img_dir = os.path.join(data_dir, "images")
    
    df = pd.read_csv(styles_csv, on_bad_lines='skip').dropna(subset=['articleType'])
    df_sample = df.head(sample_size)

    # Transform ảnh chuẩn cho ResNet
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    device = get_device()
    print(f"Trích xuất đặc trưng ảnh trên thiết bị: {device}")

    # Khởi tạo mô hình Pretrained ResNet50
    resnet = models.resnet50(pretrained=True)
    resnet = torch.nn.Sequential(*list(resnet.children())[:-1]) # Bỏ lớp Fully Connected cuối
    resnet.to(device).eval()

    features_list = []
    labels_list = []

    print("Đang trích xuất đặc trưng ảnh...")
    for idx, row in df_sample.iterrows():
        img_path = os.path.join(img_dir, f"{row['id']}.jpg")
        if os.path.exists(img_path):
            try:
                img = Image.open(img_path).convert('RGB')
                tensor = transform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    feat = resnet(tensor).squeeze().cpu().numpy()
                features_list.append(feat)
                labels_list.append(row['articleType'])
            except Exception:
                continue

    X_img = np.array(features_list)
    y_img = np.array(labels_list)

    # Lưu file .npy
    np.save(os.path.join(output_dir, "image_resnet_features.npy"), X_img)
    np.save(os.path.join(output_dir, "image_labels.npy"), y_img)
    print(f"-> Đã lưu {X_img.shape[0]} vector ảnh vào '{output_dir}/'")

    # Đánh giá với mô hình SVM truyền thống
    X_train, X_test, y_train, y_test = train_test_split(X_img, y_img, test_size=0.2, random_state=42)
    clf = SVC(kernel='linear')
    clf.fit(X_train, y_train)
    
    print("\n--- KẾT QUẢ BÀI 3 (IMAGE) ---")
    print(f"Accuracy (ResNet Features + Linear SVM): {accuracy_score(y_test, clf.predict(X_test)):.4f}")

if __name__ == "__main__":
    import kagglehub
    path = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
    run_image_pipeline(path)