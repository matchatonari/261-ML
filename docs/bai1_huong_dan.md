# Bài 1: dữ liệu bảng

## Chạy trên Google Colab
1. Upload `notebooks/01_tabular.ipynb` vào Colab.
2. Chọn **Runtime → Run all** (CPU). Notebook tự khôi phục module Python, cài thư viện và tải dữ liệu Kaggle công khai.
3. Chờ chạy hết: bước cuối tạo và tải `bai1_outputs.zip` gồm PDF, CSV, biểu đồ và đặc trưng.
4. Không cần upload dataset hoặc ZIP mã nguồn, không cần mount Drive hoặc token Kaggle.

Chỉ cần file notebook để chạy trên Colab. Internet phải truy cập được PyPI và Kaggle; nếu dịch vụ không phản hồi, chạy lại cell bị lỗi. ZIP nguồn là bản phụ tùy chọn cho người muốn xem code riêng. Sau khi sửa module trong repo, chạy builder để đồng bộ mã nguồn đi kèm notebook.

## Chạy local
Từ thư mục gốc repo:
```sh
python -m pip install -r requirements-tabular.txt
python -m modules.tabular_experiments
python -m modules.tabular_report
python check_tabular.py
```
Linux cần font DejaVu Sans (Colab thường có sẵn). PDF Windows dùng Arial. Không dùng `requirements.txt` tổng nếu chỉ chạy bài 1, vì file đó còn chứa thư viện nặng cho bài 2/3.

## Kết quả
- `reports/tabular/bao_cao_bai1.pdf`: báo cáo có số liệu thật, EDA, cấu hình, phân tích và giới hạn.
- `reports/tabular/cross_validation.csv`: tất cả thí nghiệm và tham số.
- `reports/tabular/test_results.csv`: test của mô hình truyền thống được chọn, MLP và dummy.
- `reports/tabular/audit.json`, `split.csv`, `versions.json`: kiểm tra dữ liệu, chia tập và môi trường.
- `features/tabular/`: đặc trưng, nhãn, mã khách hàng `.npy` và metadata.

Module `tabular_experiments.py` xử lý dữ liệu và huấn luyện; `tabular_view.py` hiển thị kết quả; `tabular_report.py` xuất PDF. Notebook import trực tiếp các module này. Khi sửa module, chạy `python build_tabular_notebook.py` để tạo lại notebook và ZIP mã nguồn (cần nbformat).

## Các quyết định chính
Dedupe sau chuẩn hóa danh mục để tránh dòng giống nhau rơi vào train/test. Không xóa missing hoặc tự tạo missing giả. CityTier và Complain được mã hóa danh mục. Giữ ngoại lai vì chưa xác nhận là lỗi dữ liệu. Chọn cấu hình bằng CV F1, giữ test đến bước cuối. Không suy diễn tương quan thành nhân quả.

## Trước khi nộp
Nhóm cần điền thông tin môn học/GVHD/thành viên, xác nhận đóng góp và bằng chứng làm việc nhóm, xác nhận dataset không trùng nhóm khác, được giảng viên chấp nhận về cỡ mẫu, cập nhật link Colab/PDF sau khi đưa lên GitHub. Hạn 30/11/2026 trong sheet là mốc nội bộ; đối chiếu LMS cho hạn chính thức. Chưa cập nhật người làm, trạng thái hoặc ghi chú cũ trong sheet vì chưa có tên và phân công đã xác nhận.

Về lựa chọn phạm vi: đề cho phép ít nhất một chủ đề; làm một bài kỹ thường phù hợp hơn làm ba bài sơ sài. Tuy nhiên phần văn bản yêu cầu cả đặc trưng truyền thống và embedding hiện đại, còn ảnh yêu cầu pretrained features ngay trong yêu cầu chính. Điểm cộng pipeline học sâu +5% và GitHub +5% là hai mục riêng, do giảng viên chấm theo mức đáp ứng, không tự động đảm bảo.

## Công cụ phát triển
Cài `requirements-tabular-dev.txt` để tạo lại notebook và ZIP bằng `python build_tabular_notebook.py`. Xem `bai1_kiem_chung.md` cho kết quả kiểm chứng.
