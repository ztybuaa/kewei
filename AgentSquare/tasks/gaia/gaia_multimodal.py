from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET
import re


_TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".json", ".jsonld", ".yaml", ".yml", ".py", ".log", ".pdb", ".xml"}
_TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls"}
_DOC_EXTS = {".pdf", ".docx", ".pptx"}
_ARCHIVE_EXTS = {".zip"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
_AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".ogg"}
_VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".webm"}


@dataclass
class Attachment:
    path: str
    kind: str  # text|image|binary|missing
    preview: str = ""
    size_bytes: Optional[int] = None


class GAIADataProcessor:
    """Best-effort GAIA attachment loader.

    GAIA local parquet includes optional fields like file_name/file_path.
    This processor loads local files to provide extra context for the agent.
    """

    def __init__(
        self,
        base_dir: Optional[str] = None,
        max_preview_chars: int = 6000,
        max_table_rows: int = 12,
        enable_image_ocr: bool = True,
        max_pdf_pages: int = 2,
    ):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.max_preview_chars = max_preview_chars
        self.max_table_rows = max_table_rows
        self.enable_image_ocr = enable_image_ocr
        self.max_pdf_pages = max_pdf_pages

    def extract_attachments(self, example: Dict[str, Any]) -> List[Attachment]:
        file_path = example.get("file_path") or example.get("file") or ""
        file_name = example.get("file_name") or ""

        paths: List[str] = []
        if isinstance(file_path, str) and file_path.strip():
            paths.append(file_path.strip())
        if isinstance(file_name, str) and file_name.strip():
            # Some GAIA formats only provide file_name; treat as relative to data root.
            paths.append(file_name.strip())

        uniq: List[str] = []
        for p in paths:
            if p not in uniq:
                uniq.append(p)

        attachments: List[Attachment] = []
        for p in uniq:
            attachments.append(self._load_one(p))

        # Post-process:
        # The local parquet sometimes provides a legacy absolute path like:
        #   <repo>/tasks/gaia/2023/validation/<file>
        # while the actual files live under:
        #   <repo>/tasks/gaia/data/gaia/validation/<file>
        # This produces duplicated attachments where the first is `kind: missing`,
        # which confuses the model. Prefer existing files and drop redundant missing ones.
        by_name: Dict[str, List[Attachment]] = {}
        for a in attachments:
            name = Path(a.path).name
            by_name.setdefault(name, []).append(a)

        cleaned: List[Attachment] = []
        for name, group in by_name.items():
            # If any non-missing exists, drop missing ones for this basename.
            non_missing = [a for a in group if a.kind != "missing"]
            if non_missing:
                cleaned.extend(non_missing)
                continue

            # If all are missing but match the legacy "tasks/gaia/2023/<split>/" layout,
            # try mapping to the real data root using basename.
            mapped = None
            for a in group:
                ap = a.path.replace("\\", "/")
                if "/tasks/gaia/2023/validation/" in ap:
                    cand = self.base_dir / "data" / "gaia" / "validation" / name
                    if cand.exists():
                        mapped = self._load_one(str(cand))
                        break
                if "/tasks/gaia/2023/test/" in ap:
                    cand = self.base_dir / "data" / "gaia" / "test" / name
                    if cand.exists():
                        mapped = self._load_one(str(cand))
                        break
            if mapped and mapped.kind != "missing":
                cleaned.append(mapped)
            else:
                cleaned.extend(group)

        # Stable order: keep original order as much as possible
        # but ensure deterministic output.
        cleaned.sort(key=lambda a: (a.kind == "missing", a.path))
        return cleaned

    def format_context(self, attachments: List[Attachment]) -> str:
        if not attachments:
            return ""
        blocks: List[str] = []
        for a in attachments:
            header = f"- path: {a.path}\n  kind: {a.kind}"
            if a.size_bytes is not None:
                header += f"\n  size_bytes: {a.size_bytes}"
            if a.preview:
                header += f"\n  preview:\n{a.preview}"
            blocks.append(header)
        return "\n\n".join(blocks)

    def _resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            # If the parquet contains a stale absolute path that doesn't exist,
            # try to map it back into our known data root.
            try:
                if p.exists():
                    return p
            except Exception:
                pass
            # Map legacy layout: <repo>/tasks/gaia/2023/<split>/<file> -> data/gaia/<split>/<file>
            ps = str(p).replace("\\", "/")
            name = p.name
            if "/tasks/gaia/2023/validation/" in ps:
                cand = self.base_dir / "data" / "gaia" / "validation" / name
                if cand.exists():
                    return cand
            if "/tasks/gaia/2023/test/" in ps:
                cand = self.base_dir / "data" / "gaia" / "test" / name
                if cand.exists():
                    return cand
            return p

        # Common layout: tasks/gaia/data/gaia/<split>/<resources>
        # The parquet uses relative paths; resolve relative to tasks/gaia.
        candidates = [
            self.base_dir / raw,
            self.base_dir / "data" / "gaia" / raw,
            self.base_dir / "data" / "gaia" / "validation" / raw,
            self.base_dir / "data" / "gaia" / "test" / raw,
        ]
        for c in candidates:
            if c.exists():
                return c
        return candidates[0]

    def _load_one(self, raw_path: str) -> Attachment:
        path = self._resolve_path(raw_path)
        if not path.exists() or not path.is_file():
            return Attachment(path=str(path), kind="missing")

        try:
            size_bytes = path.stat().st_size
        except Exception:
            size_bytes = None

        ext = path.suffix.lower()
        # Tables
        if ext in _TABLE_EXTS:
            preview = self._preview_table(path, ext)
            return Attachment(path=str(path), kind="table", preview=preview, size_bytes=size_bytes)

        # Documents
        if ext in _DOC_EXTS:
            preview = self._preview_document(path, ext)
            return Attachment(path=str(path), kind="text", preview=preview, size_bytes=size_bytes)

        # Archives
        if ext in _ARCHIVE_EXTS:
            preview = self._preview_zip(path)
            return Attachment(path=str(path), kind="archive", preview=preview, size_bytes=size_bytes)

        # Text-like
        if ext in _TEXT_EXTS:
            preview = self._preview_textish(path, ext)
            return Attachment(path=str(path), kind="text", preview=preview, size_bytes=size_bytes)

        if ext in _IMAGE_EXTS:
            preview = "[image file]"
            if self.enable_image_ocr:
                ocr = self._try_ocr_image(path)
                if ocr:
                    preview = f"[image OCR]\n{ocr}"
            return Attachment(path=str(path), kind="image", preview=preview, size_bytes=size_bytes)

        if ext in _AUDIO_EXTS:
            return Attachment(
                path=str(path),
                kind="audio",
                preview="[audio file: transcription not enabled by default]",
                size_bytes=size_bytes,
            )

        if ext in _VIDEO_EXTS:
            return Attachment(
                path=str(path),
                kind="video",
                preview="[video file: transcription/vision not enabled by default]",
                size_bytes=size_bytes,
            )

        # For now, don't attempt to parse pdf/docx etc.
        return Attachment(
            path=str(path),
            kind="binary",
            preview=f"[binary file: {ext or 'unknown'}; parsing not enabled]",
            size_bytes=size_bytes,
        )

    def _preview_textish(self, path: Path, ext: str) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            try:
                text = path.read_text(errors="ignore")
            except Exception:
                text = ""

        text = (text or "").strip()

        if ext in {".json", ".jsonld"} and text:
            try:
                obj = json.loads(text)
                text = json.dumps(obj, ensure_ascii=False, indent=2)
            except Exception:
                pass

        if ext == ".xml" and text:
            # Keep it short but a bit structured.
            text = self._summarize_xml(text)

        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + "\n...[TRUNCATED]"
        return text

    def _preview_table(self, path: Path, ext: str) -> str:
        try:
            import pandas as pd
        except Exception as e:
            return f"[table] pandas not available: {e}"

        try:
            if ext in {".csv", ".tsv"}:
                sep = "\t" if ext == ".tsv" else ","
                df = pd.read_csv(path, sep=sep)
            else:
                # xlsx/xls: requires openpyxl/xlrd depending on format.
                df = pd.read_excel(path)
        except Exception as e:
            return f"[table] failed to load: {e}"

        head = df.head(self.max_table_rows)
        meta = f"shape={df.shape}, columns={list(df.columns)}"
        try:
            rendered = head.to_string(index=False)
        except Exception:
            rendered = repr(head)

        text = f"[table]\n{meta}\n\n{rendered}"
        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + "\n...[TRUNCATED]"
        return text

    def _preview_document(self, path: Path, ext: str) -> str:
        if ext == ".pdf":
            return self._preview_pdf(path)
        if ext == ".docx":
            return self._preview_docx(path)
        if ext == ".pptx":
            return self._preview_pptx(path)
        return f"[document {ext}] parsing not implemented"

    def _preview_pdf(self, path: Path) -> str:
        # Best-effort PDF text extraction for attachments.
        # Priority: pypdf -> pdfminer.six -> system pdftotext.
        text = ""

        # 1) pypdf
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            texts: List[str] = []
            for page in reader.pages[: self.max_pdf_pages]:
                try:
                    texts.append(page.extract_text() or "")
                except Exception:
                    continue
            text = "\n".join([t.strip() for t in texts if t and t.strip()]).strip()
        except Exception:
            text = ""

        # 2) pdfminer.six
        if not text:
            try:
                from pdfminer.high_level import extract_text  # type: ignore

                extracted = extract_text(str(path), maxpages=self.max_pdf_pages) or ""
                extracted = re.sub(r"\\s+", " ", extracted).strip()
                text = extracted
            except Exception:
                text = ""

        # 3) pdftotext
        if not text:
            try:
                import subprocess

                proc = subprocess.run(
                    ["pdftotext", "-f", "1", "-l", str(self.max_pdf_pages), str(path), "-"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode == 0:
                    out = (proc.stdout or "").strip()
                    out = re.sub(r"\\s+", " ", out).strip()
                    text = out
            except Exception:
                text = ""

        if not text:
            return "[pdf] no extractable text (scanned image or protected PDF?)"
        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + "\n...[TRUNCATED]"
        return f"[pdf text]\\n{text}"

    def _preview_docx(self, path: Path) -> str:
        try:
            import docx  # type: ignore
        except Exception:
            return "[docx] python-docx not installed; cannot extract text"

        try:
            d = docx.Document(str(path))
            paras = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
            text = "\n".join(paras)
        except Exception as e:
            return f"[docx] failed to read: {e}"

        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + "\n...[TRUNCATED]"
        return f"[docx text]\n{text}" if text.strip() else "[docx] empty text"

    def _preview_pptx(self, path: Path) -> str:
        try:
            from pptx import Presentation  # type: ignore
        except Exception:
            return "[pptx] python-pptx not installed; cannot extract text"

        try:
            prs = Presentation(str(path))
            chunks: List[str] = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    txt = getattr(shape, "text", "")
                    if txt and isinstance(txt, str):
                        t = txt.strip()
                        if t:
                            chunks.append(t)
                if len("\n".join(chunks)) >= self.max_preview_chars:
                    break
            text = "\n".join(chunks)
        except Exception as e:
            return f"[pptx] failed to read: {e}"

        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + "\n...[TRUNCATED]"
        return f"[pptx text]\n{text}" if text.strip() else "[pptx] empty text"

    def _preview_zip(self, path: Path) -> str:
        try:
            with zipfile.ZipFile(str(path), "r") as z:
                names = z.namelist()
                head = names[:50]
                lines = ["[zip] entries:"] + [f"- {n}" for n in head]
                if len(names) > len(head):
                    lines.append(f"... ({len(names) - len(head)} more)")

                # Try to preview a few small *text* files only.
                # IMPORTANT: Do NOT attempt to decode Office files (e.g., .xlsx) inside zip.
                # .xlsx is itself a zip container and decoding bytes as utf-8 produces gibberish,
                # which can flood the terminal and slow runs dramatically.
                previews = 0
                for n in head:
                    ext = Path(n).suffix.lower()
                    if ext in _TEXT_EXTS:
                        try:
                            data = z.read(n)
                            if len(data) > 200_000:
                                continue
                            txt = data.decode("utf-8", errors="ignore").strip()
                            if txt:
                                snippet = txt[:600]
                                lines.append(f"\n[zip preview: {n}]\n{snippet}\n")
                                previews += 1
                            if previews >= 3:
                                break
                        except Exception:
                            continue
                    elif ext in _TABLE_EXTS:
                        # Mention table files but do not dump contents.
                        lines.append(f"\n[zip note: {n}] (table file inside zip; not previewed)\n")
                text = "\n".join(lines)
        except Exception as e:
            return f"[zip] failed to read: {e}"

        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + "\n...[TRUNCATED]"
        return text

    def _summarize_xml(self, xml_text: str) -> str:
        try:
            root = ET.fromstring(xml_text)
            tag = root.tag
            # Collect a few text nodes
            texts: List[str] = []
            for el in root.iter():
                if el.text and el.text.strip():
                    t = re.sub(r"\s+", " ", el.text.strip())
                    texts.append(t)
                if len(texts) >= 10:
                    break
            joined = "\n".join(texts)
            out = f"[xml] root={tag}\n{texts and joined or ''}".strip()
            return out
        except Exception:
            return xml_text

    def _try_ocr_image(self, path: Path) -> str:
        try:
            from PIL import Image  # type: ignore
        except Exception:
            return ""

        try:
            import pytesseract  # type: ignore
        except Exception:
            return ""

        try:
            img = Image.open(str(path))
            text = pytesseract.image_to_string(img)
            text = (text or "").strip()
            text = re.sub(r"\s+", " ", text)
        except Exception:
            return ""

        if not text:
            return ""
        if len(text) > self.max_preview_chars:
            text = text[: self.max_preview_chars] + " ...[TRUNCATED]"
        return text
