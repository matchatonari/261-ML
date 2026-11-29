# Báo cáo tổng hợp (đề MLAssignment_VNv2)

Thư mục này chứa **một báo cáo duy nhất cho cả 3 bài**, bám theo yêu cầu mục 5 (sản phẩm nộp) và mục 7 (tiêu chí đánh giá) của đề:

| Tệp | Nội dung |
|---|---|
| `reports/bao_cao_tong_hop.pdf` | Bản PDF dựng sẵn (XeLaTeX), 16 trang: bìa → mục lục → mục tiêu → Bài 1 (đầy đủ) → Bài 2 → Bài 3 → tổng hợp → sản phẩm nộp → phân công → tài liệu tham khảo |
| `reports/final_latex/main.tex` | Nguồn LaTeX chính (dùng chung `thong_tin.tex`, `thanh_vien_*.tex`) |
| `reports/final_latex/bai1.tex` | Nội dung Bài 1 (EDA, pipeline, CV, test, permutation importance, giới hạn) |
| `reports/final_docx/bao_cao_tong_hop.docx` | Bản Word cùng nội dung (đề phòng nộp Word) |
| `reports/text/ket_qua_bai2.tex` | Bảng so sánh Bài 2 (sinh từ `build_bai2_tables.py`) |
| `reports/image/ket_qua_bai3.tex` | Bảng so sánh Bài 3 (sinh từ `build_bai3_tables.py` sau khi chạy notebook 03) |

## Cập nhật nội dung

1. **Sửa thông tin thành viên** trong `build_bao_cao.py` (danh sách `MEMBERS`: họ tên, MSSV, email, tỉ lệ đóng góp). Bảng phân công và bìa sẽ tự sinh lại.
2. Chạy:
   ```sh
   uv run --with python-docx python build_bao_cao.py     # .tex phân công + DOCX
   python build_bai2_tables.py                           # bảng Bài 2
   python build_bai3_tables.py                           # bảng Bài 3 (cần kết quả notebook 03)
   cd reports/final_latex && xelatex main.tex && xelatex main.tex
   copy main.pdf ..\bao_cao_tong_hop.pdf
   ```
3. Overleaf: upload thư mục `reports/` (giữ nguyên cấu trúc `tabular/latex/images`, `text`, `image`) rồi compile `final_latex/main.tex`.

## Lưu ý trước khi nộp

- **Điền tỉ lệ đóng góp** cho từng thành viên (hiện đang là chỗ trống "(cần điền)") — đây là mục bắt buộc theo mục 6–7 của đề.
- **Bảng Bài 3** đang để trống vì kết quả cũ trên Kaggle chưa được chạy lại theo pipeline Colab; chạy `notebooks/03_image.ipynb` (Runtime → Run all) rồi chạy `python build_bai3_tables.py` để bảng tự điền.
- **Minh chứng làm việc nhóm (5%)**: bổ sung ảnh/video họp nhóm hoặc biên bản thảo luận vào thư mục `docs/` (ví dụ `docs/minh_chung_nhom/`) trước khi nộp.
- Kiểm tra lại link GitHub `https://github.com/matchatonari/261-ML` phải ở chế độ **Public** thì giảng viên mới mở được (mục 5 yêu cầu chia sẻ link).
