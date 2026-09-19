import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def run_tabular_pipeline(data_dir):
    excel_path = os.path.join(data_dir, "E Commerce Dataset.xlsx")
    df = pd.read_excel(excel_path, sheet_name="E Comm")

    # Tách Features và Target
    X = df.drop(columns=['CustomerID', 'Churn'])
    y = df['Churn']

    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline Tiền xử lý
    num_transformer = Pipeline([
        ('imputer', KNNImputer(n_neighbors=5)), # Xử lý missing values
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')), # Xử lý missing values
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

    # Pipeline hoàn chỉnh
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('pca', PCA(n_components=0.95)), # Giảm chiều giữ 95% variance
        ('model', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    print("Đang huấn luyện mô hình Tabular...")
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    print("\n--- KẾT QUẢ BÀI 1 (TABULAR) ---")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    import kagglehub
    path = kagglehub.dataset_download("ankitverma2010/ecommerce-customer-churn-analysis-and-prediction")
    run_tabular_pipeline(path)