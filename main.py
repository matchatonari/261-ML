import kagglehub
from modules.tabular_pipeline import run_tabular_pipeline
from modules.text_pipeline import run_text_pipeline
from modules.image_pipeline import run_image_pipeline

def main():
    print("==========================================")
    print(" BẮT ĐẦU CHẠY THỬ NGHIỆM LOCAL (3 BÀI TẬP)")
    print("==========================================")

    # 1. Tải Dữ Liệu
    print("\n[STEP 1] Tải/Kiểm tra dữ liệu local từ Kaggle...")
    path_tab = kagglehub.dataset_download("ankitverma2010/ecommerce-customer-churn-analysis-and-prediction")
    path_txt = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
    path_img = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")

    # 2. Chạy Bài 1
    print("\n[STEP 2] Thực thi Bài 1: Tabular Pipeline...")
    run_tabular_pipeline(path_tab)

    # 3. Chạy Bài 2
    print("\n[STEP 3] Thực thi Bài 2: Text Pipeline...")
    run_text_pipeline(path_txt, sample_size=2000)

    # 4. Chạy Bài 3
    print("\n[STEP 4] Thực thi Bài 3: Image Pipeline...")
    run_image_pipeline(path_img, sample_size=2000)

    print("\n==========================================")
    print(" HOÀN THÀNH TOÀN BỘ PIPELINE LOCAL!")
    print("==========================================")

if __name__ == "__main__":
    main()