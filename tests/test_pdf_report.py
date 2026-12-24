"""Verify PDF navigation, pagination and CLI failure behaviour."""

from importlib.resources import files
from pathlib import Path

import pytest

from shoalsim import cli, experiment_cli
from shoalsim.pdf_report import _prepare_markup, export_pdf


def test_pdf_navigation_and_long_table(tmp_path: Path) -> None:
    """Render a long table and verify navigation to the static evidence appendix.

    :param tmp_path: Directory for the source report and generated PDF.
    """
    try:
        weasyprint = pytest.importorskip("weasyprint", exc_type=ImportError)
    except OSError as error:
        pytest.skip(f"WeasyPrint native libraries are unavailable: {error}")

    tinyhtml5 = pytest.importorskip("tinyhtml5")
    columns = "".join(f"<th>Metric {index}</th>" for index in range(12))
    cells = "".join(f"<td>{index}.125 s</td>" for index in range(12))
    rows = "".join(f"<tr>{cells}</tr>" for _ in range(140))
    source = (
        "<!doctype html><html><head><title>Test</title></head><body><main>"
        "<h1>Experiment test</h1><nav>Browser navigation</nav>"
        '<section id="observations"><h2>Observations</h2>'
        '<details class="references"><summary>Evidence references</summary>'
        "<p>Source SHA-256 abc123.</p></details></section>"
        f"<section><h2>Measurements</h2><table><thead><tr>{columns}</tr></thead>"
        f"<tbody>{rows}</tbody></table></section></main></body></html>"
    )
    report = tmp_path / "report.html"
    report.write_text(source, encoding="utf-8")
    stylesheet = (
        files("shoalsim").joinpath("assets", "pdf-report.css").read_text("utf-8")
    )
    parsed = tinyhtml5.parse(source, namespace_html_elements=False)
    markup = _prepare_markup(parsed, stylesheet)
    document = weasyprint.HTML(string=markup).render()
    bookmarks = document.make_bookmark_tree()
    assert [item[0] for item in bookmarks[0][2]] == [
        "Observations",
        "Measurements",
        "Appendix A · Evidence references",
    ]
    assert bookmarks[0][2][-1][2][0][0] == "Observations"
    assert sum(page.width > page.height for page in document.pages) > 1
    links = {
        target
        for page in document.pages
        for kind, target, *_ in page.links
        if kind == "internal"
    }
    anchors = {anchor for page in document.pages for anchor in page.anchors}
    assert {"observations", "pdf-section-2", "pdf-evidence-observations"} <= links
    assert links <= anchors
    assert "Source SHA-256 abc123." in markup
    assert "Browser navigation" not in markup
    pdf = export_pdf(report)
    complete = pdf.read_bytes()
    assert complete.startswith(b"%PDF-")
    assert report.read_text(encoding="utf-8") == source

    broken = source.replace("</main>", '<img src="missing.svg"></main>')
    report.write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing\.svg"):
        export_pdf(report)

    assert pdf.read_bytes() == complete


def test_pdf_requires_an_experiment_report(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject PDF generation when only validation was requested.

    :param capsys: Captured CLI streams.
    """
    with pytest.raises(SystemExit) as error:
        cli.main(["-e", "-ef", ".", "-va", "--pdf"])

    assert error.value.code == 2
    assert "--pdf requires experiment analysis" in capsys.readouterr().err


def test_pdf_failure_preserves_html(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report a PDF error after the interpretation HTML is available.

    :param tmp_path: Directory for the representative report outputs.
    :param monkeypatch: Patches for the interpretation and PDF stages.
    :param capsys: Captured CLI streams.
    """

    def interpret(folder: Path) -> Path:
        """Publish a small stand-in for the existing interpretation stage.

        :param folder: Resolved CLI report folder.
        :return: HTML interpretation path.
        """
        report = folder / "interpretation.html"
        report.write_text("Interpretation", encoding="utf-8")
        return report

    def fail_pdf(report: Path) -> Path:
        """Simulate a PDF write failure after receiving the HTML path.

        :param report: Existing HTML interpretation.
        :raises OSError: Always, to simulate an inaccessible PDF destination.
        """
        assert report.is_file()
        raise OSError("PDF destination is unavailable")

    monkeypatch.setattr(experiment_cli, "export_interpretation", interpret)
    monkeypatch.setattr(experiment_cli, "export_pdf", fail_pdf)
    assert cli.main(["-e", "-ef", ".", "-i", "-rf", str(tmp_path), "--pdf"]) == 1
    assert (tmp_path / "interpretation.html").is_file()
    assert not (tmp_path / "interpretation.pdf").exists()
    assert "PDF destination is unavailable" in capsys.readouterr().err
