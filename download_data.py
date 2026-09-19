import kagglehub

def download_all_datasets():
    print("--- 1. Tải Dataset Tabular (Customer Churn) ---")
    path_tabular = kagglehub.dataset_download("ankitverma2010/ecommerce-customer-churn-analysis-and-prediction")
    print(f"Lưu tại: {path_tabular}\n")

    print("--- 2. Tải Dataset Text (Clothing Reviews) ---")
    path_text = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
    print(f"Lưu tại: {path_text}\n")

    print("--- 3. Tải Dataset Image (Fashion Products Small) ---")
    path_image = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
    print(f"Lưu tại: {path_image}\n")

    return path_tabular, path_text, path_image

if __name__ == "__main__":
    download_all_datasets()