# Báo cáo Bài 1 bằng LaTeX

Mã nguồn Python của Bài 1 chỉ xuất các biểu đồ `.png` và bảng số liệu `.csv` vào `reports/tabular/`; toàn bộ nội dung báo cáo được biên tập tại thư mục LaTeX này:

- `main.tex`: nội dung báo cáo chính của Bài 1.
- `thong_tin.tex`: nơi điền mã môn học, GVHD, tên nhóm, họ tên, MSSV và email.
- `cross_validation.tex`, `test_results.tex`, `test_extended.tex`, `importance_top.tex`: các bảng số liệu được cập nhật tự động từ file CSV thực nghiệm.
- `images/`: các biểu đồ PNG (`overview.png`, `distributions.png`, `categorical_churn.png`, `correlation.png`, `cv_comparison.png`, `mlp_loss.png`, `confusion_*.png`, `feature_importance.png`).
- `update_assets.py`: script copy hình ảnh mới nhất từ `reports/tabular/` vào `images/` và sinh lại các file bảng `.tex`.

## Cách cập nhật hình ảnh & biên dịch ra PDF

1. Đồng bộ hình ảnh và bảng số liệu mới nhất từ kết quả chạy Python:
   ```sh
   python reports/tabular/latex/update_assets.py
   ```
2. Điền thông tin cá nhân/nhóm trong `thong_tin.tex` và bảng phân công ở cuối `main.tex`.
3. Biên dịch sang PDF:
   - **Trên Prism / Overleaf (hỗ trợ mặc định `pdfLaTeX` lẫn `XeLaTeX`):** Upload file `Bai1_LaTeX.zip` (được tạo sẵn bởi `python build_tabular_submission.py`) và nhấn **Compile** (tự động nhận diện `pdfLaTeX` trên Prism hoặc `XeLaTeX`), sau đó tải file PDF về lưu thành `reports/tabular/bao_cao_bai1.pdf`.
   - **Trên máy cá nhân (nếu có Tectonic hoặc XeLaTeX):**
     ```sh
     cd reports/tabular/latex
     tectonic main.tex
     ```
     (hoặc `xelatex main.tex` chạy 2 lần).
