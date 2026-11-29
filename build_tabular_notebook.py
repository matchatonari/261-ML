"""Tạo lại Notebook Bài 1 (01_tabular.ipynb) và gói mã nguồn đi kèm để chạy độc lập trên Colab."""

import base64
import hashlib
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

nb.cells = [
    md("""# Bài 1 · Học máy với dữ liệu dạng bảng (E-commerce Customer Churn)

**Hướng dẫn chạy trên Google Colab:** chọn **Runtime → Run all** (chỉ cần CPU).
Notebook sẽ tự động chuẩn bị các module Python trong `modules/`, cài thư viện cần thiết, tải dữ liệu công khai từ Kaggle và xuất toàn bộ biểu đồ, bảng số liệu cùng đặc trưng `.npy` (không cần mount Google Drive).

| Bước | Nội dung thực hiện |
|---|---|
| 1 | Khởi tạo môi trường và nạp module |
| 2 | Tải dữ liệu và kiểm tra kết quả làm sạch |
| 3 | Chạy Pipeline thực nghiệm (10 cấu hình CV + đánh giá Test) |
| 4 | Phân tích khám phá dữ liệu (EDA) |
| 5 | So sánh kết quả các mô hình và mức độ quan trọng của biến |
| 6 | Đóng gói hình ảnh, số liệu CSV và đặc trưng `.npy` |
"""),
    md("""## 1 · Khởi tạo môi trường và nạp mã nguồn
Khi mở riêng trên Google Colab, ô mã dưới đây tự khôi phục thư mục `modules/` và cài đặt `requirements-tabular.txt`. Khi mở trực tiếp trong thư mục dự án trên máy cá nhân, notebook sử dụng thẳng các file trong `modules/`.
"""),
    code("""import base64
import hashlib
import io
import subprocess
import sys
import zipfile
from pathlib import Path

try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

ROOT = Path("/content/bai1_tabular") if IN_COLAB else Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

if IN_COLAB or not (ROOT / "modules/tabular_view.py").exists():
    payload = base64.b64decode("__SOURCE_BUNDLE__")
    if hashlib.sha256(payload).hexdigest() != "__SOURCE_SHA256__":
        raise ValueError("Gói mã nguồn đi kèm không khớp checksum. Hãy tạo lại notebook.")
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        for member in bundle.infolist():
            if not (ROOT / member.filename).resolve().is_relative_to(ROOT.resolve()):
                raise ValueError("Đường dẫn giải nén không hợp lệ.")
        bundle.extractall(ROOT)

if IN_COLAB:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements-tabular.txt")]
    )

sys.path.insert(0, str(ROOT))
from modules.tabular_view import export_results, show_data, show_eda, show_results

print("Sẵn sàng! Thư mục làm việc:", ROOT)
"""),
    md("""## 2 · Tải dữ liệu và kiểm tra làm sạch
Nguồn dữ liệu công khai: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction

Quy trình làm sạch chuẩn hóa các tên danh mục viết tắt (`Phone -> Mobile Phone`, `CC -> Credit Card`, `COD -> Cash on Delivery`, `Mobile -> Mobile Phone`), loại bỏ cột định danh `CustomerID` khỏi đầu vào và lọc bỏ các dòng trùng lặp trước khi chia tập `train/test`.
"""),
    code("audit = show_data(ROOT)"),
    md("""## 3 · Huấn luyện và so sánh các cấu hình Pipeline
- Chia `train/test` theo tỷ lệ `80/20` có phân tầng (`stratify`) theo nhãn `Churn` với `seed = 42`.
- Mọi bước học tham số (`SimpleImputer`, `StandardScaler`/`MinMaxScaler`, `OneHotEncoder`, `PCA`) đều nằm trong `sklearn.pipeline.Pipeline` và chỉ `fit` bên trong phần train của từng fold để chống rò rỉ dữ liệu.
- Đánh giá 10 cấu hình bằng Stratified 3-Fold Cross-Validation theo chỉ số **F1-score** của lớp rời bỏ, chọn ra mô hình truyền thống tốt nhất rồi đánh giá một lần trên tập `test` cùng `MLP (64, 32)` và `Dummy`.
"""),
    code("""from modules.tabular_experiments import run_tabular_pipeline

result = run_tabular_pipeline(ROOT / "data/tabular", ROOT)
print("Hoàn tất! Mô hình truyền thống đạt CV F1 cao nhất:", result["winner"])"""),
    md("""## 4 · Phân tích khám phá dữ liệu (EDA)
Các biểu đồ dưới đây được xuất tự động vào `reports/tabular/` để phục vụ trực tiếp cho báo cáo LaTeX của Bài 1.
"""),
    code("show_eda(ROOT)"),
    md("""## 5 · Kết quả đánh giá mô hình và giải thích đặc trưng
Do lớp khách hàng rời bỏ chỉ chiếm khoảng `16.6%`, **F1-score**, **Recall** và **Average Precision (AP)** phản ánh chất lượng phát hiện khách rời bỏ sát thực hơn so với `Accuracy` đơn thuần.
"""),
    code("show_results(ROOT)"),
    md("""## 6 · Xuất gói hình ảnh, số liệu và đặc trưng `.npy`
Đóng gói toàn bộ biểu đồ `.png`, bảng số liệu `.csv` (dùng cho báo cáo LaTeX) và các mảng đặc trưng `.npy` trong `features/tabular/` thành `bai1_outputs.zip`.
"""),
    code("archive = export_results(ROOT)"),
    code("""if IN_COLAB:
    files.download(str(archive))
else:
    print("Đã lưu gói kết quả tại:", archive)"""),
]

nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"name": "01_tabular.ipynb"},
}

with zipfile.ZipFile(ROOT / "bai1_source.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted((ROOT / "modules").glob("*.py")):
        if path.name.startswith("tabular_") or path.name == "__init__.py":
            bundle.write(path, path.relative_to(ROOT))
    bundle.write(ROOT / "requirements-tabular.txt", "requirements-tabular.txt")

payload = (ROOT / "bai1_source.zip").read_bytes()
nb.cells[2].source = (
    nb.cells[2]
    .source.replace("__SOURCE_BUNDLE__", base64.b64encode(payload).decode("ascii"))
    .replace("__SOURCE_SHA256__", hashlib.sha256(payload).hexdigest())
)
nb.cells[2].metadata = {"cellView": "form", "jupyter": {"source_hidden": True}}
nbf.validate(nb)
nbf.write(nb, ROOT / "notebooks/01_tabular.ipynb")
print("Built standalone notebook and bai1_source.zip")
