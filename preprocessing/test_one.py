import importlib.metadata as md
from pathlib import Path
from docling.document_converter import DocumentConverter

for pkg in ("docling", "docling-parse", "docling-ibm-models", "rapidocr",
            "onnxruntime", "pypdfium2", "pypdf2", "pymupdf"):
    try:
        print(pkg, md.version(pkg))
    except Exception:
        print(pkg, "non installé")

conv = DocumentConverter()

# 1. Un PDF qui marchait avant (un de vos petits PDF du corpus, par exemple)
autre = next(Path(".").rglob("*.pdf"), None)
candidats = [p for p in Path("..").rglob("*.pdf")
             if "pdf_chunks" not in str(p) and "venv" not in str(p)]
for p in candidats[:3]:
    r = conv.convert(str(p), page_range=(1, 2))
    print(p.name, "->", len(r.document.export_to_markdown()), "caractères")

# 2. La source complète, pages 100 à 102
r = conv.convert("reglementation.pdf", page_range=(100, 102))
print("reglementation.pdf p.100-102 ->", len(r.document.export_to_markdown()), "caractères")