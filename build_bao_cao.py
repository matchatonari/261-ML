"""Nguồn thông tin nhóm + sinh bảng phân công và bìa báo cáo.

CHỈNH SỬA DUY NHẤT Ở ĐÂY (danh sách MEMBERS) rồi chạy:
    uv run --with python-docx python build_bao_cao.py
để sinh lại (1) các file LaTeX trong reports/final_latex/ và (2) bản DOCX trong reports/final_docx/.
"""

TEN_NHOM = "Nhóm 10"
LOP = "HK261"
HOC_KY = "Học kỳ I, năm học 2026–2027"
THANG_NAM = "Tháng 11 - 2026"
GVHD = "Trương Vĩnh Lân"
MON_HOC = "Học máy"

MEMBERS = [
    {
        "ten": "Hồ Gia Bảo",
        "mssv": "2352089",
        "email": "bao.hogia2005@hcmut.edu.vn",
        "ty_le": None,  # điền số nguyên, ví dụ 34
        "viec": [
            "Bài 1 (dữ liệu bảng): EDA, thiết kế pipeline, 10 cấu hình thực nghiệm, báo cáo",
            "Bài 2 (văn bản): xây dựng text_pipeline.py, chuyển notebook sang Colab Run all",
            "Bài 3 (ảnh): chuẩn hóa notebook Colab, kiểm chứng tái lập",
            "Hạ tầng: README, cấu trúc sản phẩm nộp, báo cáo tổng hợp",
        ],
    },
    {
        "ten": "Lương Đức Huy",
        "mssv": "2352384",
        "email": "",
        "ty_le": None,
        "viec": ["Bài 2 (văn bản): EDA, n-gram, phân tích Naive Bayes, viết báo cáo"],
    },
    {
        "ten": "Bùi Phan Khánh Duy",
        "mssv": "2352170",
        "email": "",
        "ty_le": None,
        "viec": ["Bài 3 (ảnh): EDA ảnh, trích đặc trưng ResNet18, fine-tune, viết báo cáo"],
    },
]


def esc(text: str) -> str:
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def co_ti_le(members) -> bool:
    return all(m["ty_le"] for m in members)


def write_latex(folder, members) -> None:
    # Danh sách gọn (dùng trong phần phân công / DOCX nếu cần)
    ngans = []
    for m in members:
        line = f"{esc(m['ten'])}\\ -- MSSV: {m['mssv']}"
        if m.get("email"):
            line += f"\\ -- \\href{{mailto:{m['email']}}}{{{esc(m['email'])}}}"
        if m["ty_le"]:
            line += f" ({m['ty_le']}\\%)"
        ngans.append(line)
    (folder / "thanh_vien_ngan.tex").write_text(";\\\\\n".join(ngans) + ".\n", encoding="utf-8")

    # Bảng phân công công việc
    rows = []
    for m in members:
        viec = "; ".join(m["viec"])
        ty_le = f"{m['ty_le']}\\%" if m["ty_le"] else r"\textit{(cần điền)}"
        rows.append(f"{esc(m['ten'])}\\ -- {m['mssv']} & {esc(viec)} & {ty_le} \\\\")
    (folder / "thanh_vien_bang.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Bảng thành viên trên bìa: STT | Họ và tên | Mã số sinh viên
    bia = [
        "\\begin{tabular}{|>{\\centering\\arraybackslash}p{1.2cm}|>{\\raggedright\\arraybackslash}p{6.2cm}|>{\\centering\\arraybackslash}p{3.2cm}|}",
        "\\hline",
        "\\textbf{STT} & \\textbf{Họ và tên} & \\textbf{Mã số sinh viên} \\\\",
        "\\hline",
    ]
    for i, m in enumerate(members, 1):
        bia.append(f"{i} & {esc(m['ten'])} & {m['mssv']} \\\\")
        bia.append("\\hline")
    bia.append("\\end{tabular}")
    (folder / "thanh_vien_bia.tex").write_text("\n".join(bia) + "\n", encoding="utf-8")

    # Thông tin nhóm dùng lại ở bìa và phần phân công
    info = {
        "TenNhom": TEN_NHOM,
        "Lop": LOP,
        "HocKy": HOC_KY,
        "ThangNam": THANG_NAM,
        "GiangVien": GVHD,
        "MonHoc": MON_HOC,
    }
    lines = ["% Tự sinh bởi build_bao_cao.py -- không sửa tay"]
    for key, value in info.items():
        lines.append(f"\\newcommand{{\\{key}}}{{{value}}}")
    (folder / "thong_tin.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("updated", folder / "thong_tin.tex")


if __name__ == "__main__":
    from pathlib import Path

    root = Path(__file__).resolve().parent
    folder = root / "reports" / "final_latex"
    write_latex(folder, MEMBERS)
    for name in ("thanh_vien_ngan", "thanh_vien_bang", "thanh_vien_bia"):
        print("updated", folder / f"{name}.tex")

    docx = root / "reports" / "final_docx" / "bao_cao_tong_hop.docx"
    if docx.exists():
        docx.unlink()
    if not co_ti_le(MEMBERS):
        print("NOTE: con thanh vien chua dien ty_le trong build_bao_cao.py")
    import build_bao_cao_docx as _docx_mod

    if getattr(_docx_mod, "_DOCX_OK", False):
        _docx_mod.build(MEMBERS, docx)
    else:
        print("NOTE: thieu python-docx (uv run --with python-docx python build_bao_cao.py), bo qua DOCX")
