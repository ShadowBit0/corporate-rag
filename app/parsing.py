import csv
import os
import re
from base64 import b64decode
from binascii import Error as Base64Error
from dataclasses import dataclass, replace
from datetime import date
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
from app.office_formats import (
    NS,
    PACKAGE_PARTS,
    odf_paragraphs,
    package_xml,
    slides,
    spreadsheets,
    validate_package,
)
from app.office_formats import ParseError as ParseError

TEXT_FORMATS = {
    ".txt",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".csv",
    ".tsv",
    ".json",
    ".xml",
    ".rst",
}
IMAGE_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".bmp": "BMP",
    ".gif": "GIF",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}
FORMATS = TEXT_FORMATS | IMAGE_FORMATS.keys() | PACKAGE_PARTS.keys() | {".pdf"}
CLAUSE = re.compile(r"^\s*(\d+(?:\.\d+)*)(?:[.)]|\s)\s*\D")
NUMBERED_SECTION = re.compile(r"^\s*\d+\.\s+\D")
MARKDOWN = MarkdownIt().enable("table")
VERSION = re.compile(
    r"^\s*(?:[#*]+\s*)?(?:(?:версия|version|редакция|revision)(?:\s+документа)?)"
    r"\s*(?:[:№=]|от\s+)?\s*[vV]?([0-9][0-9A-Za-z.+-]{0,39})\s*$",
    re.IGNORECASE,
)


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
    if extension in PACKAGE_PARTS:
        validate_package(extension, data)
    if extension in IMAGE_FORMATS:
        with Image.open(BytesIO(data), formats=list(set(IMAGE_FORMATS.values()))) as image:
            if image.width * image.height > 25_000_000:
                raise ParseError("IMAGE_TOO_LARGE")
            if image.format != IMAGE_FORMATS[extension]:
                raise ParseError("IMAGE_FORMAT_MISMATCH")
            image.verify()
    if extension in TEXT_FORMATS:
        if "\x00" in data.decode("utf-8-sig"):
            raise ParseError("INVALID_TEXT")


def iso_date(value: str) -> str:
    match = re.match(r"^(\d{4})[-:]?(\d{2})[-:]?(\d{2})(?:$|[T \d])", value.strip())
    if match:
        try:
            return date(*(int(part) for part in match.groups())).isoformat()
        except ValueError:
            pass
    return ""


def detect_version(filename: str, data: bytes, *, created: str = "", modified: str = "") -> str:
    extension = Path(filename).suffix.lower()
    lines = []
    document_date = ""
    if extension in TEXT_FORMATS:
        text = data[:16384].decode("utf-8-sig", errors="ignore")
        lines = (
            [block.text for block in html_blocks(text)]
            if extension in {".html", ".htm"}
            else text.splitlines()
        )
    elif extension in PACKAGE_PARTS:
        with ZipFile(BytesIO(data)) as archive:
            paths = archive.namelist()
            try:
                if "docProps/core.xml" in paths:
                    document_date = package_xml(archive, "docProps/core.xml", 65536).findtext(
                        "dc:created", "", NS
                    )
                elif "meta.xml" in paths:
                    document_date = package_xml(archive, "meta.xml", 65536).findtext(
                        ".//meta:creation-date", "", NS
                    )
                path = PACKAGE_PARTS[extension]
                if archive.getinfo(path).file_size <= 2 * 1024 * 1024:
                    if extension == ".docx":
                        doc = package_xml(archive, path)
                        lines = [
                            "".join(node.text or "" for node in paragraph.findall(".//w:t", NS))
                            for paragraph in doc.findall(".//w:p", NS)[:30]
                        ]
                    elif extension == ".odt":
                        lines = odf_paragraphs(package_xml(archive, path))
            except ParseError:
                pass  # Optional metadata must not block uploading a document.
    elif extension == ".pdf":
        edges = data[:65536] + data[-65536:]
        if match := re.search(rb"/CreationDate\s*\(\s*D:(\d{8})", edges):
            document_date = match[1].decode("ascii")
    elif extension in IMAGE_FORMATS:
        try:
            with Image.open(BytesIO(data)) as image:
                exif = image.getexif()
                document_date = str(exif.get_ifd(34665).get(36867) or exif.get(306) or "")
        except (OSError, SyntaxError, ValueError):
            pass
    for line in lines[:30]:
        if match := VERSION.fullmatch(line):
            return iso_date(match[1]) or match[1]
    return iso_date(created) or iso_date(document_date) or iso_date(modified)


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
        blocks = []
        with Image.open(BytesIO(data)) as image, self._lite(ocr=True) as parser:
            frames = getattr(image, "n_frames", 1) if image.format == "TIFF" else 1
            if frames > self.settings.max_pages:
                raise ParseError("TOO_MANY_PAGES")
            for index in range(frames):
                image.seek(index)
                if image.width * image.height > 25_000_000:
                    raise ParseError("IMAGE_TOO_LARGE")
                with BytesIO() as pdf:
                    image.convert("RGB").save(pdf, format="PDF", resolution=150)
                    for page in parser.parse(pdf.getvalue()).pages:
                        blocks.extend(
                            replace(block, page=index + 1)
                            for block in self.page_blocks(page, ocr=True)
                        )
        return blocks

    def office(self, extension: str, data: bytes) -> list[Block]:
        with ZipFile(BytesIO(data)) as archive:
            if extension == ".xlsx":
                blocks = []
                for name, rows in spreadsheets(archive):
                    if not rows:
                        continue
                    headers = rows[0]
                    blocks.append(Block(" | ".join(headers.values()), section=name))
                    for row in rows[1:]:
                        values = " | ".join(
                            f"{headers.get(column, column)}: {value}"
                            for column, value in row.items()
                        )
                        blocks.append(Block(values, section=name))
                return blocks
            if extension == ".pptx":
                output = []
                for index, paragraphs in slides(archive):
                    if index > self.settings.max_pages:
                        raise ParseError("TOO_MANY_PAGES")
                    output.extend(
                        Block(text.strip(), section=f"Слайд {index}", page=index)
                        for text in paragraphs
                        if text.strip()
                    )
                return output
            content = package_xml(archive, "content.xml")
        if extension == ".odt":
            return section_blocks([("text", text) for text in odf_paragraphs(content)])
        if extension == ".odp":
            output = []
            for index, page in enumerate(content.findall(".//d:page", NS), 1):
                if index > self.settings.max_pages:
                    raise ParseError("TOO_MANY_PAGES")
                output.extend(
                    Block(text, section=f"Слайд {index}", page=index)
                    for text in odf_paragraphs(page)
                    if text.strip()
                )
            return output
        blocks = []
        for table in content.findall(".//o:spreadsheet/table:table", NS):
            name = table.get(f"{{{NS['table']}}}name", "Лист")
            rows = []
            for row in table.findall(".//table:table-row", NS):
                cells = [
                    " ".join(odf_paragraphs(cell)) for cell in row.findall("table:table-cell", NS)
                ]
                if any(cells):
                    rows.append(cells)
            blocks.extend(Block(text, section=name) for _, text in table_entries(rows))
        return blocks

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
        if extension in IMAGE_FORMATS:
            return self.image(data)
        if extension in PACKAGE_PARTS:
            return self.office(extension, data)
        text = data.decode("utf-8-sig")
        if extension in {".csv", ".tsv"}:
            if extension == ".tsv":
                delimiter = "\t"
            else:
                try:
                    delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
                except csv.Error:
                    delimiter = ","
            rows = [
                row
                for row in csv.reader(text.splitlines(keepends=True), delimiter=delimiter)
                if any(row)
            ]
            return section_blocks(table_entries(rows))
        if extension in {".md", ".markdown", ".html", ".htm"}:
            markup = MARKDOWN.render(text) if extension in {".md", ".markdown"} else text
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
