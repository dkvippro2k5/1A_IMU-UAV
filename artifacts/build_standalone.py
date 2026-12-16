"""Bundle each viewer page into one standalone HTML file (data embedded), opened by double-click.

    python artifacts/build_standalone.py

Creates artifacts/<page>.html for data_viewer, insane_viewer, compare_viewer (for each page whose data exist).
Run the data export commands first:
    python -m src.data_generator.export_viewer
    python -I artifacts/insane_viewer/export_insane.py <INSANE folder> artifacts/insane_viewer/data
    python -m src.data_generator.export_compare
    python artifacts/baseline_viewer/export_baseline.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES = ["data_viewer", "insane_viewer", "compare_viewer", "common_review", "baseline_viewer"]
HEAD = ('<!doctype html>\n<html lang="vi">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')


def build(name):
    src = HERE / name / "index.html"
    data_dir = HERE / name / "data"
    files = sorted(data_dir.glob("*.json")) if data_dir.exists() else []
    if not src.exists() or not files:
        return None
    data = {f"data/{p.name}": json.loads(p.read_text(encoding="utf-8")) for p in files}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = src.read_text(encoding="utf-8")
    out = HERE / f"{name}.html"
    out.write_text(HEAD + f"<script>window.__DATA={blob};</script>\n</head>\n<body>\n" + page + "\n</body>\n</html>\n",
                   encoding="utf-8")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for name in PAGES:
        out = build(name)
        if out:
            print("created", out, f"{out.stat().st_size / 1e6:.1f} MB")
        else:
            print("skipped", name, "(page or data missing)")


if __name__ == "__main__":
    main()
