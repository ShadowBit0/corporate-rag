import os
import re
from base64 import b64decode
from binascii import Error as Base64Error
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from markdown_it import MarkdownIt
from PIL import Image

from app.config import Settings

FORMATS = {".txt", ".md", ".html", ".htm", ".pdf", ".docx", ".png", ".jpg", ".jpeg"}
CLAUSE = re.compile(r"^\s*(\d+(?:\.\d+)*)(?:[.)]|\s)\s*\D")
NUMBERED_SECTION = re.compile(r"^\s*\d+\.\s+\D")
MARKDOWN = MarkdownIt().enable("table")


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Block:
    text: str
    section: str = ""
    clause: str = ""
    page: int | None = None
    method: str = "native"
    reliable: bool = True


def validate_file(filename: str, data: bytes) -> None:
    extension = Path(filename).suffix.lower()
    if extension not in FORMATS or not data:
        raise ParseError("UNSUPPORTED_FILE")
    if extension == ".pdf" and not data.startswith(b"%PDF-"):
        raise ParseError("INVALID_PDF")
    if extension == ".docx":
        with ZipFile(BytesIO(data)) as archive:
            parts = archive.infolist()
            if (
                len(parts) > 2000
                or sum(part.file_size for part in parts) > 100 * 1024 * 1024
                or "word/document.xml" not in archive.namelist()
                or any("vbaproject" in part.filename.lower() for part in parts)
            ):
                raise ParseError("INVALID_DOCX")
    if extension in {".png", ".jpg", ".jpeg"}:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > 25_000_000:
                raise ParseError("IMAGE_TOO_LARGE")
            if image.format != ("PNG" if extension == ".png" else "JPEG"):
                raise ParseError("IMAGE_FORMAT_MISMATCH")
            image.verify()
    if extension in {".txt", ".md", ".html", ".htm"}:
        if "\x00" in data.decode("utf-8-sig"):
            raise ParseError("INVALID_TEXT")


def section_blocks(entries: list[tuple[str, str]]) -> list[Block]:
    section = ""
    clause = ""
    blocks = []
    for kind, text in entries:
        text = text.strip()
        if not text:
            continue
        if kind == "heading":
            section, clause = text, ""
        match = CLAUSE.match(text) if kind != "table" else None
        if match:
            clause = match.group(1)
        blocks.append(Block(text, section, clause))
    return blocks


def inline_text(tag: Tag) -> str:
    parts = []
    for child in tag.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif child.name == "a":
            label = child.get_text(" ", strip=True)
            href = child.get("href", "")
            parts.append(f"{label} [{href}]" if href else label)
        elif child.name == "br":
            parts.append("\n")
        elif child.name != "img":
            parts.append(inline_text(child))
    return "".join(parts).strip()


def table_entries(rows: list[list[str]]) -> list[tuple[str, str]]:
    if not rows:
        return []
    heading = " | ".join(rows[0])
    if len(rows) == 1:
        return [("table", heading)]
    return [("table", f"{heading}\n" + " | ".join(row)) for row in rows[1:]]


def html_blocks(text: str) -> list[Block]:
    soup = BeautifulSoup(text, "html.parser")
    for node in soup(["script", "style", "iframe", "object", "template"]):
        node.decompose()
    entries = []
    structural = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "li", "table", "div"]
    for tag in soup.find_all(structural):
        if tag.find_parent(["table", "li", "pre"]):
            continue
        if tag.name == "table":
            rows = [
                [inline_text(cell) for cell in row.find_all(["th", "td"], recursive=False)]
                for row in tag.find_all("tr")
                if row.find_parent("table") is tag
            ]
            entries.extend(table_entries(rows))
        elif tag.name != "div" or not tag.find(structural):
            kind = "heading" if tag.name.startswith("h") else "text"
            entries.append((kind, inline_text(tag)))
    if not entries:
        entries.append(("text", soup.get_text("\n", strip=True)))
    return section_blocks(entries)


class Parser:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _lite(self, *, ocr: bool, **options):
        if ocr and not self.settings.ocr_enabled:
            raise ParseError("OCR_NOT_CONFIGURED")
        os.environ.setdefault(
            "LITEPARSE_MODEL_DIR",
            str((self.settings.model_dir / "liteparse").resolve()),
        )
        from liteparse import LiteParse

        return LiteParse(
            ocr_enabled=ocr,
            ocr_backend="ocria-nano" if ocr else "tesseract",
            output_format="markdown",
            max_pages=self.settings.max_pages + 1,
            num_workers=self.settings.ocr_threads,
            image_mode="off",
            pool_size=1,
            parse_timeout=self.settings.parse_timeout,
            quiet=True,
            **options,
        )

    def pdf(self, data: bytes) -> list[Block]:
        with self._lite(ocr=False) as native:
            complexity = native.is_complex(data)
            if len(complexity) > self.settings.max_pages:
                raise ParseError("TOO_MANY_PAGES")
            result = native.parse(data)
            if result.total_pages > self.settings.max_pages:
                raise ParseError("TOO_MANY_PAGES")
        needs_ocr = {
            item.page_number: item
            for item in complexity
            if item.needs_ocr and set(item.reasons) - {"no-text", "sparse-text"}
        }
        recognized = {}
        if needs_ocr:
            selection = ",".join(str(page) for page in sorted(needs_ocr))
            with self._lite(ocr=True, target_pages=selection) as parser:
                recognized = {page.page_num: page for page in parser.parse(data).pages}
            if needs_ocr.keys() - recognized.keys():
                raise ParseError("OCR_PAGE_MISSING")
        output = []
        for page in result.pages:
            bad_layer = page.page_num in needs_ocr and (
                needs_ocr[page.page_num].is_garbled or not needs_ocr[page.page_num].text_length
            )
            if not bad_layer:
                output.extend(self.page_blocks(page))
            if page.page_num in recognized:
                output.extend(
                    self.page_blocks(
                        recognized[page.page_num],
                        ocr=True,
                        native=None if bad_layer else page,
                    )
                )
        return output

    def page_blocks(self, page, *, ocr: bool = False, native=None) -> list[Block]:
        body = getattr(page, "markdown", None) or page.text
        extracted = html_blocks(MARKDOWN.render(body))
        if not ocr:
            return [replace(block, page=page.page_num) for block in extracted]
        # Retain merged table structure from OCR pages and suppress native text duplicates.
        native_text = (
            re.sub(r"\W+", "", (native.markdown + " " + native.text).casefold()) if native else ""
        )
        scores = [
            (re.sub(r"\W+", "", item.text.casefold()), item.confidence)
            for item in page.text_items
            if item.confidence is not None
        ]
        output = []
        for block in extracted:
            normalized = re.sub(r"\W+", "", block.text.casefold())
            if normalized and normalized not in native_text:
                matched = [score for match, score in scores if match and match in normalized]
                reliable = bool(matched and min(matched) >= self.settings.ocr_confidence)
                output.append(
                    replace(
                        block,
                        page=page.page_num,
                        method="ocr",
                        reliable=reliable,
                    )
                )
        return output

    def image(self, data: bytes) -> list[Block]:
        with Image.open(BytesIO(data)) as image, BytesIO() as pdf:
            if image.width * image.height > 25_000_000:
                raise ParseError("IMAGE_TOO_LARGE")
            image.convert("RGB").save(pdf, format="PDF", resolution=150)
            with self._lite(ocr=True) as parser:
                pages = parser.parse(pdf.getvalue()).pages
        return [block for page in pages for block in self.page_blocks(page, ocr=True)]

    def docx(self, data: bytes) -> list[Block]:
        document = Document(BytesIO(data))
        blocks = []
        section = ""
        clause = ""
        seen_images = set()
        for element in document.iter_inner_content():
            if isinstance(element, Table):
                rows = [[cell.text for cell in row.cells] for row in element.rows]
                blocks.extend(Block(value, section, clause) for _, value in table_entries(rows))
            elif isinstance(element, Paragraph):
                text = "".join(
                    item.text
                    if not hasattr(item, "url") or not item.url
                    else f"{item.text} [{item.url}]"
                    for item in element.iter_inner_content()
                )
                if text.strip():
                    if NUMBERED_SECTION.match(text) or (
                        element.style and element.style.name.startswith(("Heading", "Title"))
                    ):
                        section, clause = text, ""
                    match = CLAUSE.match(text)
                    if match:
                        clause = match.group(1)
                    blocks.append(Block(text, section, clause))
            for reference in element._element.xpath(".//a:blip/@r:embed"):
                part = document.part.related_parts.get(reference)
                if part is None or part.partname in seen_images:
                    continue
                seen_images.add(part.partname)
                if part.content_type in {"image/png", "image/jpeg", "image/tiff", "image/bmp"}:
                    blocks.extend(
                        replace(block, section=section, clause=clause, page=None)
                        for block in self.image(part.blob)
                    )
        return blocks

    def parse(self, filename: str, data: bytes) -> list[Block]:
        validate_file(filename, data)
        extension = Path(filename).suffix.lower()
        if extension == ".pdf":
            return self.pdf(data)
        if extension == ".docx":
            return self.docx(data)
        if extension in {".png", ".jpg", ".jpeg"}:
            return self.image(data)
        text = data.decode("utf-8-sig")
        if extension in {".md", ".html", ".htm"}:
            markup = MARKDOWN.render(text) if extension == ".md" else text
            blocks = html_blocks(markup)
            seen = set()
            for tag in BeautifulSoup(markup, "html.parser").find_all("img"):
                source = str(tag.get("src", ""))
                scheme, separator, encoded = source.partition(",")
                if not separator or scheme not in {
                    "data:image/png;base64",
                    "data:image/jpeg;base64",
                }:
                    continue
                if encoded in seen:
                    continue
                seen.add(encoded)
                try:
                    raw = b64decode(encoded, validate=True)
                except Base64Error as error:
                    raise ParseError("INVALID_EMBEDDED_IMAGE") from error
                blocks.extend(replace(block, page=None) for block in self.image(raw))
            return blocks
        return section_blocks([("text", line) for line in text.splitlines()])
