"""Render the existing experiment reports for paged media."""

from datetime import UTC, datetime
from importlib.resources import files
from logging import ERROR, Handler, LogRecord, getLogger
from pathlib import Path
from threading import get_ident
from xml.etree.ElementTree import Element, SubElement, tostring

from shoalsim.persistence.write_atomic import write_atomically
from shoalsim.version import application_version


class _RenderErrors(Handler):
    """Collect renderer errors that would otherwise be logged and skipped."""

    def __init__(self) -> None:
        """Track errors emitted by the thread rendering this report."""
        super().__init__(ERROR)
        self.message: str | None = None
        self._render_thread = get_ident()

    def emit(self, record: LogRecord) -> None:
        """Keep the first error emitted during this report's rendering.

        :param record: Diagnostic emitted by WeasyPrint.
        """
        if record.thread == self._render_thread and self.message is None:
            self.message = record.getMessage()


def _heading_link(parent: Element, heading: Element, fragment: str) -> Element:
    """Link to a report heading using its displayed text.

    :param parent: Element receiving the link.
    :param heading: Heading that supplies the link text.
    :param fragment: ID of the destination.
    :return: The new link.
    """
    link = SubElement(parent, "a", href=f"#{fragment}")
    link.text = "".join(heading.itertext())
    return link


def _add_appendices(main: Element) -> None:
    """Move interpretation references into linked print appendices.

    :param main: PDF-only report body to update in place.
    """
    sections = main.findall("section")
    appendices = {
        "Evidence references": Element("section", id="pdf-evidence"),
        "Rule provenance": Element("section", id="pdf-rules"),
    }
    SubElement(
        appendices["Evidence references"], "h2"
    ).text = "Appendix A · Evidence references"
    SubElement(
        appendices["Rule provenance"], "h2"
    ).text = "Appendix B · Rule provenance"
    for section in sections:
        heading = section.find("h2")
        if heading is None or "id" not in section.attrib:
            continue

        for details in section.findall("details"):
            label = details.findtext("summary")
            if details.get("class") != "references" or label not in appendices:
                continue

            origin = section.attrib["id"]
            appendix = appendices[label]
            target = f"{appendix.attrib['id']}-{origin}"
            entry = SubElement(appendix, "div", id=target)
            _heading_link(SubElement(entry, "h3"), heading, origin)
            entry.extend(child for child in details if child.tag != "summary")
            index = list(section).index(details)
            section.remove(details)
            reference = Element("p", {"class": "appendix-reference"})
            SubElement(reference, "a", href=f"#{target}").text = label
            section.insert(index, reference)

    for appendix in appendices.values():
        if len(appendix) > 1:
            main.append(appendix)


def _add_contents(main: Element) -> None:
    """Build a printed contents list from section and subsection headings.

    :param main: PDF-only report body to update in place.
    """
    existing = main.find("nav")
    first_section = main.find("section")
    if existing is not None:
        main.remove(existing)

    if first_section is None:
        raise ValueError("The report has no sections.")

    contents = Element("nav", {"class": "pdf-contents", "aria-label": "Contents"})
    main.insert(list(main).index(first_section), contents)
    SubElement(contents, "p", {"class": "contents-title"}).text = "Contents"
    entries = SubElement(contents, "ul")
    for index, section in enumerate(main.findall("section"), start=1):
        heading = section.find("h2")
        if heading is None:
            continue

        fragment = section.attrib.setdefault("id", f"pdf-section-{index}")
        entry = SubElement(entries, "li")
        _heading_link(entry, heading, fragment)
        subsections = section.findall("h3") + section.findall("div/h3")
        if subsections:
            nested = SubElement(entry, "ul")
            for number, subsection in enumerate(subsections, start=1):
                anchor = subsection.attrib.setdefault(
                    "id", f"{fragment}-subsection-{number}"
                )
                _heading_link(SubElement(nested, "li"), subsection, anchor)


def _size_tables(main: Element) -> None:
    """Give descriptive columns more room and allow long tables to flow.

    :param main: PDF-only report body containing the original tables.
    """
    for table in main.iter("table"):
        header = table.findall("thead/tr/th")
        if not header:
            continue

        rows = table.findall("tbody/tr")
        columns = zip(header, *(row.findall("td") for row in rows))
        weights = []
        for column in columns:
            longest = max(len("".join(cell.itertext())) for cell in column)
            weights.append(min(max(longest, 20), 200) ** 0.62)

        # The generated report tables have one cell per column with no spans.
        colgroup = Element("colgroup")
        table.insert(0, colgroup)
        total = sum(weights)
        for weight in weights:
            SubElement(colgroup, "col", style=f"width: {100 * weight / total:.4f}%")

        if len(rows) > 12 or sum(len(text) for text in table.itertext()) > 2400:
            table.set("class", "flowing-table")

        if len(header) >= 12:
            table.set("class", "wide-table")


def _style_charts(main: Element) -> None:
    """Distinguish trajectory traces by line pattern and separate axis labels.

    :param main: PDF-only report body containing the trajectory figures.
    """
    namespace = "{http://www.w3.org/2000/svg}"
    for figure in main.iter("figure"):
        svg = figure.find(f"{namespace}svg")
        trace_keys = figure.findall('ul[@class="legend"]/li/span')
        if svg is None or not trace_keys:
            continue

        # The plot unit sits above the y-axis labels in the narrower print area.
        unit = svg.findall(f"{namespace}text")[1]
        unit.set("y", "0")
        left, top, width, height = svg.attrib["viewBox"].split()
        svg.set("viewBox", f"{left} {float(top) - 12:g} {width} {float(height) + 12:g}")
        traces = (
            group for group in svg.findall(f"{namespace}g") if group.get("stroke")
        )
        for index, (trace, key) in enumerate(zip(traces, trace_keys, strict=True)):
            dash = "none" if index == 0 else f"{2 + index} 2 1 {2 + index % 3}"
            trace.set("stroke-dasharray", dash)
            key.text = None
            swatch = SubElement(
                key, "svg", {"class": "trace-key", "viewBox": "0 0 30 8"}
            )
            SubElement(
                swatch,
                "path",
                {
                    "d": "M0,4 H30",
                    "stroke": trace.attrib["stroke"],
                    "stroke-width": "2",
                    "stroke-dasharray": dash,
                },
            )


def _prepare_markup(document: Element, stylesheet: str) -> str:
    """Adapt the report's HTML structure for static presentation.

    :param document: Parsed report, modified in place.
    :param stylesheet: Bundled PDF presentation rules.
    :return: HTML suitable for WeasyPrint.
    """
    main = document.find("body/main")
    head = document.find("head")
    if main is None or head is None or main.find("h1") is None:
        raise ValueError("The HTML does not contain a ShoalSim report.")

    _add_appendices(main)
    _add_contents(main)
    metadata = Element("p", {"class": "pdf-metadata"})
    metadata.text = (
        f"ShoalSim {application_version()} · PDF generated "
        f"{datetime.now(UTC):%d %B %Y} (UTC)"
    )
    main.insert(1, metadata)
    _size_tables(main)
    _style_charts(main)
    for details in main.iter("details"):
        details.tag = "div"
        details.set("class", "expanded-details")
        summary = details.find("summary")
        if summary is not None:
            summary.tag = "h4"

    for link in main.iter("a"):
        href = link.get("href")
        if href in {"analysis-results.json", "report.html"}:
            link.tail = f" ({href}){link.tail or ''}"

    # The HTML parser namespaces embedded SVG. HTML serialization needs bare
    # SVG tag names so the renderer recognises these as vector graphics.
    for element in document.iter():
        if isinstance(element.tag, str):
            element.tag = element.tag.removeprefix("{http://www.w3.org/2000/svg}")

    SubElement(head, "style").text = stylesheet
    return "<!doctype html>\n" + tostring(document, encoding="unicode", method="html")


def export_pdf(report: Path) -> Path:
    """Publish a paginated PDF alongside an existing HTML report.

    :param report: Generated, self-contained experiment report.
    :return: Path to the published PDF.
    :raises ValueError: PDF support is unavailable or the report cannot render.
    :raises OSError: The report cannot be read or the PDF cannot be published.
    """
    target = report.with_suffix(".pdf")
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"PDF output must be a regular file: {target}")

    try:
        from tinyhtml5 import parse
        from weasyprint import HTML, URLFetcher
        from weasyprint.urls import FatalURLFetchingError
    except (ImportError, OSError) as error:
        raise ValueError(
            'PDF rendering requires pip install ".[pdf]" and the native '
            f"WeasyPrint libraries: {error}"
        ) from error

    try:
        stylesheet = (
            files("shoalsim").joinpath("assets", "pdf-report.css").read_text("utf-8")
        )
        document = parse(report.read_bytes(), namespace_html_elements=False)
        markup = _prepare_markup(document, stylesheet)
        logger = getLogger("weasyprint")
        errors = _RenderErrors()
        logger.addHandler(errors)
        try:
            pdf = HTML(
                string=markup,
                base_url=report.absolute().as_uri(),
                url_fetcher=URLFetcher(
                    allowed_protocols=("file", "data"), fail_on_errors=True
                ),
            ).write_pdf()
        finally:
            logger.removeHandler(errors)
            errors.close()

        if errors.message is not None:
            raise ValueError(errors.message)

    except (Exception, FatalURLFetchingError) as error:
        # WeasyPrint and its native libraries can raise different exception types.
        raise ValueError(f"Could not render {target}: {error}") from error

    write_atomically(target, (pdf,))
    return target
