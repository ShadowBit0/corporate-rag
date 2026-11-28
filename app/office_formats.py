from io import BytesIO
from pathlib import PurePosixPath
from posixpath import normpath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

PACKAGE_PARTS = {
    ".docx": "word/document.xml",
    ".xlsx": "xl/workbook.xml",
    ".pptx": "ppt/presentation.xml",
    ".odt": "content.xml",
    ".ods": "content.xml",
    ".odp": "content.xml",
}
ODF_TYPES = {".odt": "text", ".ods": "spreadsheet", ".odp": "presentation"}
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "t": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "o": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "d": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "meta": "urn:oasis:names:tc:opendocument:xmlns:meta:1.0",
    "dc": "http://purl.org/dc/terms/",
}


class ParseError(ValueError):
    pass


def package_xml(archive: ZipFile, path: str, limit: int = 32 * 1024 * 1024) -> ET.Element:
    try:
        if archive.getinfo(path).file_size > limit:
            raise ParseError("OFFICE_XML_TOO_LARGE")
        data = archive.read(path)
        if b"<!DOCTYPE" in data.replace(b"\x00", b""):
            raise ParseError("UNSAFE_OFFICE_XML")
        return ET.fromstring(data)
    except (ET.ParseError, KeyError, RuntimeError, NotImplementedError) as error:
        raise ParseError("INVALID_OFFICE_FILE") from error


def validate_package(extension: str, data: bytes) -> None:
    with ZipFile(BytesIO(data)) as archive:
        parts = archive.infolist()
        names = set(archive.namelist())
        if (
            len(parts) > 2000
            or sum(part.file_size for part in parts) > 100 * 1024 * 1024
            or PACKAGE_PARTS[extension] not in names
            or len(parts) != len(names)
            or any(part.flag_bits & 1 or "vbaproject" in part.filename.lower() for part in parts)
        ):
            raise ParseError("INVALID_DOCX" if extension == ".docx" else "INVALID_OFFICE_FILE")
        if extension in ODF_TYPES and (
            "mimetype" not in names
            or archive.getinfo("mimetype").file_size > 100
            or archive.read("mimetype")
            != f"application/vnd.oasis.opendocument.{ODF_TYPES[extension]}".encode()
        ):
            raise ParseError("INVALID_OFFICE_FILE")


def package_relationships(archive: ZipFile, document: str, member_dir: str) -> dict[str, str]:
    path = PurePosixPath(document)
    relationships = package_xml(archive, str(path.parent / "_rels" / (path.name + ".rels")))
    output = {}
    for relation in relationships.findall("rel:Relationship", NS):
        target = relation.get("Target", "")
        if not target or "\\" in target or relation.get("TargetMode") == "External":
            continue
        joined = normpath(
            target.lstrip("/") if target.startswith("/") else f"{path.parent}/{target}"
        )
        if joined.startswith(member_dir):
            output[relation.get("Id", "")] = joined
    return output


def spreadsheets(archive: ZipFile):
    document = PACKAGE_PARTS[".xlsx"]
    paths = package_relationships(archive, document, "xl/worksheets/")
    strings = []
    if "xl/sharedStrings.xml" in archive.namelist():
        strings = [
            "".join(text.text or "" for text in entry.findall(".//s:t", NS))
            for entry in package_xml(archive, "xl/sharedStrings.xml").findall("s:si", NS)
        ]
    for sheet in package_xml(archive, document).findall("s:sheets/s:sheet", NS):
        path = paths.get(sheet.get(f"{{{NS['r']}}}id"))
        if not path:
            continue
        rows = []
        for row in package_xml(archive, path).findall("s:sheetData/s:row", NS):
            values = {}
            for cell in row.findall("s:c", NS):
                kind = cell.get("t")
                value = cell.findtext("s:v", "", NS)
                if kind == "inlineStr":
                    value = "".join(text.text or "" for text in cell.findall(".//s:is//s:t", NS))
                elif kind == "s" and value:
                    try:
                        position = int(value)
                        if position < 0:
                            raise ValueError
                        value = strings[position]
                    except (IndexError, ValueError) as error:
                        raise ParseError("INVALID_OFFICE_FILE") from error
                elif kind == "b" and value in {"0", "1"}:
                    value = "TRUE" if value == "1" else "FALSE"
                if value:
                    cell_ref = cell.get("r", "")
                    column = cell_ref.rstrip("0123456789") or str(len(values) + 1)
                    values[column] = value
            if values:
                rows.append(values)
        yield sheet.get("name", "Лист"), rows


def slides(archive: ZipFile):
    document = PACKAGE_PARTS[".pptx"]
    paths = package_relationships(archive, document, "ppt/slides/")
    for index, slide in enumerate(
        package_xml(archive, document).findall("p:sldIdLst/p:sldId", NS), 1
    ):
        path = paths.get(slide.get(f"{{{NS['r']}}}id"))
        if path:
            content = package_xml(archive, path)
            yield (
                index,
                [
                    "".join(run.text or "" for run in paragraph.findall(".//a:t", NS))
                    for paragraph in content.findall(".//a:p", NS)
                ],
            )


def odf_paragraphs(node: ET.Element) -> list[str]:
    tags = {f"{{{NS['t']}}}p", f"{{{NS['t']}}}h"}
    return ["".join(part.itertext()) for part in node.iter() if part.tag in tags]
