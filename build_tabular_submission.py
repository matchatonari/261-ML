"""Đóng gói Bai1_LaTeX.zip (cho Overleaf) và Bai1_NopBai.zip từ mã nguồn và kết quả đã kiểm chứng."""

import hashlib
import json
import runpy
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build_latex_zip():
    """Đóng gói thư mục reports/tabular/latex thành Bai1_LaTeX.zip để tải thẳng lên Overleaf."""
    latex_dir = ROOT / "reports/tabular/latex"
    output = ROOT / "Bai1_LaTeX.zip"
    allowed_suffixes = {".tex", ".png", ".md", ".py"}

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(latex_dir.rglob("*")):
            if path.is_file() and path.suffix in allowed_suffixes:
                archive.write(path, path.relative_to(latex_dir))
    print(f"Đã tạo gói nguồn Overleaf: {output}")


def main():
    # Kiểm tra toàn vẹn dữ liệu, tạo lại notebook và đồng bộ bảng/hình cho LaTeX
    runpy.run_path(str(ROOT / "check_tabular.py"), run_name="__main__")
    runpy.run_path(str(ROOT / "build_tabular_notebook.py"), run_name="__main__")
    runpy.run_path(str(ROOT / "reports/tabular/latex/update_assets.py"), run_name="__main__")

    build_latex_zip()

    files = [
        ROOT / name
        for name in (
            "README.md",
            "requirements-tabular.txt",
            "requirements-tabular-dev.txt",
            "ruff-tabular.toml",
            "build_tabular_notebook.py",
            "build_tabular_submission.py",
            "check_tabular.py",
            "check_tabular_download.py",
            "notebooks/01_tabular.ipynb",
            "docs/bai1_huong_dan.md",
            "docs/bai1_kiem_chung.md",
            "modules/__init__.py",
        )
    ]
    files.extend((ROOT / "modules").glob("tabular_*.py"))

    for folder in ("reports/tabular", "features/tabular"):
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix in {".csv", ".json", ".png", ".pdf", ".npy", ".tex", ".md", ".py"}
            and not p.name.startswith("preview_")
            and p.name != "main.pdf"
        )

    required = [
        ROOT / f"features/tabular/{name}_{split}.npy"
        for name in ("X", "y", "customer_ids")
        for split in ("train", "test")
    ]
    for path in files + required:
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu file cần thiết: {path}")

    files = sorted(set(files))
    manifest = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }

    output = ROOT / "Bai1_NopBai.zip"
    temporary = output.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT))
            archive.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Kiểm tra nén Bai1_NopBai.zip thất bại.")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    pdf_candidates = [
        ROOT / "reports/tabular/bao_cao_bai1.pdf",
        ROOT / "reports/tabular/latex/bao_cao_bai1_latex.pdf",
    ]
    has_pdf = any(p.is_file() for p in pdf_candidates)
    note = (
        ""
        if has_pdf
        else " (Lưu ý: nhớ biên dịch LaTeX ra PDF và đặt vào reports/tabular/ trước khi nộp)"
    )
    print(f"Đã đóng gói {output} ({len(files)} files kèm SHA256SUMS.json){note}")


if __name__ == "__main__":
    main()
