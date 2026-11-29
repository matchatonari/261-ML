"""Bảng phân công công việc và tỉ lệ đóng góp.

Mỗi thành viên một dòng: (Họ tên, MSSV, Email, Tỉ lệ đóng góp %, Danh sách công việc).
CHỈNH SỬA DUY NHẤT Ở ĐÂY rồi chạy:
    python build_bao_cao.py
để sinh lại (1) các file LaTeX trong reports/final_latex/ và (2) bản DOCX trong reports/final_docx/.
"""

MEMBERS = [
    {
        "ten": "Hồ Gia Bảo",
        "mssv": "2352089",
        "email": "bao.hogia2005@hcmut.edu.vn",
        "ty_le": None,  # điền số nguyên, ví dụ 100 (hoặc 50 nếu nhóm 2 người chia đôi)
        "viec": [
            "Bài 1 (dữ liệu bảng): EDA, thiết kế pipeline, thực nghiệm 10 cấu hình, viết báo cáo",
            "Bài 2 (văn bản): xây dựng text_pipeline.py, chuyển notebook sang Colab Run all",
            "Bài 3 (ảnh): chuyển notebook sang Colab Run all, chuẩn hóa đường dẫn và cài đặt",
            "Hạ tầng: README, cấu trúc thư mục sản phẩm nộp, kiểm chứng tái lập",
        ],
    },
    {
        "ten": "Nguyễn Văn A",
        "mssv": "22xxxxx",
        "email": "a.nguyen@hcmut.edu.vn",
        "ty_le": None,
        "viec": ["Bài 2 (văn bản): EDA, ngram, phân tích Naive Bayes, viết báo cáo"],
    },
    {
        "ten": "Trần Thị B",
        "mssv": "23xxxxx",
        "email": "b.tran@hcmut.edu.vn",
        "ty_le": None,
        "viec": ["Bài 3 (ảnh): EDA ảnh, trích đặc trưng ResNet18, fine-tune, viết báo cáo"],
    },
]


def esc(text: str) -> str:
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def co_ti_le(members) -> bool:
    return all(m["ty_le"] for m in members)


def write_latex(folder) -> None:
    ngans = [
        f"{esc(m['ten'])}\\ -- MSSV: {m['mssv']}\\ -- \\href{{mailto:{m['email']}}}{{{esc(m['email'])}}}"
        + (f" ({m['ty_le']}\\%)" if m["ty_le"] else "")
        for m in members
    ]
    (folder / "thanh_vien_ngan.tex").write_text(";\\\\\n".join(ngans) + ".\n", encoding="utf-8")

    rows = []
    for m in members:
        viec = "; ".join(m["viec"])
        ty_le = f"{m['ty_le']}\\%" if m["ty_le"] else r"\textit{(cần điền)}"
        rows.append(f"{esc(m['ten'])}\\ -- {m['mssv']} & {esc(viec)} & {ty_le} \\\\")
    (folder / "thanh_vien_bang.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from pathlib import Path

    members = MEMBERS
    root = Path(__file__).resolve().parent
    folder = root / "reports" / "final_latex"
    write_latex(folder)
    print("updated", folder / "thanh_vien_ngan.tex")
    print("updated", folder / "thanh_vien_bang.tex")

    docx = root / "reports" / "final_docx" / "bao_cao_tong_hop.docx"
    if docx.exists():
        docx.unlink()
    if not co_ti_le(members):
        print("NOTE: con thanh vien chua dien ty_le trong build_bao_cao.py")
    import build_bao_cao_docx as _docx_mod

    if getattr(_docx_mod, "_DOCX_OK", False):
        _docx_mod.build(members, docx)
    else:
        print("NOTE: thieu python-docx (uv run --with python-docx python build_bao_cao.py), bo qua DOCX")
