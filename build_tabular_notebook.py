"""Build the readable notebook and its matching Colab source bundle."""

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
    md("""# Bài 1 · Dự đoán khách hàng rời bỏ

**Cách chạy:** chạy lần lượt các bước 1–6. CPU là đủ.

Notebook là phần trình bày; các file Python trong `modules/` chứa phần xử lý.
Trên Colab, chọn **Runtime → Run all**. Notebook tự chuẩn bị mã nguồn, cài thư viện
và tải dữ liệu công khai; không cần upload dữ liệu hoặc ZIP mã nguồn.
Không cần đăng nhập GitHub hay mount Drive.

| Bước | Nội dung |
|---|---|
| 1 | Nạp mã nguồn và thư viện |
| 2 | Xem dữ liệu và kiểm tra làm sạch |
| 3 | Huấn luyện, so sánh 9 cấu hình |
| 4 | Xem biểu đồ EDA |
| 5 | Đọc kết quả đánh giá |
| 6 | Xuất PDF và tải kết quả |

**Trước khi nộp:** bổ sung thông tin nhóm, GVHD và đóng góp thực tế.
"""),
    md("""## 1 · Nạp mã nguồn
**Colab:** chọn **Runtime → Run all**, dùng CPU. Mã nguồn đi kèm notebook được
khôi phục tự động vào `bai1_tabular/modules`; dữ liệu tải trực tiếp từ Kaggle.
Cell thiết lập được thu gọn để tập trung vào bài làm.

**Local:** cài `requirements-tabular.txt` trước. Trong repo, notebook dùng các module
hiện tại; khi chạy riêng, notebook tự khôi phục mã nguồn đi kèm.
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

ROOT = Path('/content/bai1_tabular') if IN_COLAB else Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
if IN_COLAB or not (ROOT / 'modules/tabular_view.py').exists():
    payload = base64.b64decode('__SOURCE_BUNDLE__')
    if hashlib.sha256(payload).hexdigest() != '__SOURCE_SHA256__':
        raise ValueError('Mã nguồn đi kèm bị thay đổi. Hãy tải lại notebook.')
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        for member in bundle.infolist():
            if not (ROOT / member.filename).resolve().is_relative_to(ROOT.resolve()):
                raise ValueError('Đường dẫn mã nguồn không hợp lệ.')
        bundle.extractall(ROOT)
if IN_COLAB:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
                           '-r', str(ROOT / 'requirements-tabular.txt')])
sys.path.insert(0, str(ROOT))
from modules.tabular_view import show_data, show_eda, show_results, export_results
print('Sẵn sàng. Dữ liệu sẽ được tải tự động từ Kaggle ở bước 2.')
"""),
    md("""## 2 · Kiểm tra dữ liệu
Nguồn công khai: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction

Dữ liệu được tải từ Kaggle (hoặc dùng bản ZIP có sẵn). Chuẩn hóa tên danh mục,
bỏ ID khỏi đầu vào và loại trùng trước khi chia train/test.
Bảng dưới đây là kiểm tra cấu trúc dữ liệu; EDA chi tiết ở bước 4 dùng tập train.
"""),
    code("audit = show_data(ROOT)"),
    md("""## 3 · Huấn luyện và so sánh
Chạy bước này một lần; có thể mất vài phút. Tiến độ hiển thị tên từng cấu hình.

- Chia train/test 80/20, phân tầng theo nhãn, seed 42.
- Imputation, scaling, encoding và PCA được học bên trong từng fold.
- Dùng 3-fold CV chọn mô hình truyền thống theo F1; sau đó so sánh với MLP và Dummy trên test.
- MLP có hai tầng ẩn (64, 32). Không chỉnh cấu hình bằng kết quả test.

Code: `modules/tabular_experiments.py`. Muốn đổi cấu hình, xem `CONFIGS` trong module này.
"""),
    code("""from modules.tabular_experiments import run_tabular_pipeline
result = run_tabular_pipeline(ROOT / 'data/tabular', ROOT)
print('Hoàn tất. Mô hình truyền thống được chọn:', result['winner'])"""),
    md("""## 4 · Khám phá dữ liệu
Đọc lần lượt: mất cân bằng lớp → dữ liệu thiếu → phân phối biến → tương quan.
Tương quan không chứng minh quan hệ nhân quả. Các bảng chi tiết nằm trong `reports/tabular/`.
"""),
    code("show_eda(ROOT)"),
    md("""## 5 · Đánh giá mô hình
Ưu tiên F1 và recall của lớp rời bỏ vì dữ liệu lệch lớp. Độ lệch chuẩn CV là độ phân tán giữa fold,
không phải khoảng tin cậy. MLP chưa dùng class weighting; cấu hình PCA95 đổi cả imputation và PCA.

Sau khi đã chạy bước 3, có thể chạy lại bước 4–5 để xem kết quả mà không huấn luyện lại.
"""),
    code("show_results(ROOT)"),
    md("""## 6 · Xuất và tải bài làm
Tạo PDF từ kết quả hiện có và đóng gói CSV, biểu đồ, đặc trưng `.npy`.
File đặc trưng và mã khách hàng giữ cùng thứ tự hàng; phép biến đổi chỉ fit trên train.
"""),
    code("archive = export_results(ROOT)"),
    code("""if IN_COLAB:
    files.download(str(archive))
else:
    print('File kết quả:', archive)"""),
    md("""## Các file Python liên kết với nhau thế nào?

| File | Vai trò |
|---|---|
| `modules/tabular_experiments.py` | Dữ liệu, pipeline, EDA, huấn luyện và đánh giá |
| `modules/tabular_view.py` | Hiển thị bảng, biểu đồ và đóng gói kết quả |
| `modules/tabular_report.py` | Sinh báo cáo PDF |

Notebook gọi hàm bằng `from modules... import ...`. Bản mã nguồn đi kèm được sinh tự động
từ các module khi chạy `build_tabular_notebook.py`; không chỉnh sửa gói nhúng bằng tay.
Bạn có thể sửa từng file Python độc lập. Local cũng chạy được:
`python -m modules.tabular_experiments` rồi `python -m modules.tabular_report`.
"""),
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
print("Built standalone notebook and optional bai1_source.zip")
