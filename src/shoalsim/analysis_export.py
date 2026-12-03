"""Export completed recording measurements and their provenance as a workbook."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from xlsxwriter import Workbook
from xlsxwriter.exceptions import XlsxWriterException

from shoalsim.analysis import SAMPLE_HEADERS, RunAnalysis
from shoalsim.analysis_tables import (
    SUMMARY_HEADERS,
    metadata_rows,
    settings_rows,
    summary_rows,
)
from shoalsim.version import application_version

_MAX_SAMPLE_ROWS = 1_048_575  # Excel reserves one row for the column headings.


def export_analysis(analysis: RunAnalysis, destination: Path) -> None:
    """
    Save the four Run Analysis tables in one workbook.

    :param analysis: Completed analysis of a saved recording.
    :param destination: Path of the XLSX workbook to publish.
    :raises ValueError: The destination or recorded dataset cannot be exported.
    :raises OSError: The workbook could not be written.
    """
    if destination.suffix.lower() != ".xlsx":
        raise ValueError("Choose a filename ending in .xlsx.")

    if destination.resolve() == analysis.source.resolve() or (
        destination.exists()
        and analysis.source.exists()
        and destination.samefile(analysis.source)
    ):
        raise ValueError("Choose a destination other than the source recording.")

    if not analysis.recording.source_checksum:
        raise ValueError("The analysis has no source recording checksum.")

    if len(analysis.times) > _MAX_SAMPLE_ROWS:
        raise ValueError("The recording has too many samples for one XLSX sheet.")

    # Publish only a complete workbook. Keeping the temporary workbook beside
    # the destination allows a failed export to preserve any previous file.
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "analysis.xlsx"
        try:
            _write_workbook(analysis, temporary)
        except XlsxWriterException as error:
            raise OSError(str(error)) from error

        temporary.replace(destination)


def _write_workbook(analysis: RunAnalysis, path: Path) -> None:
    """
    Write the analysis tables in the same order as the window tabs.

    :param analysis: Completed analysis matching the displayed tables.
    :param path: Temporary workbook path.
    :raises XlsxWriterException: The workbook could not be produced.
    """
    options = {
        "constant_memory": True,
        "tmpdir": str(path.parent),
        "strings_to_formulas": False,
        "strings_to_urls": False,
    }
    with Workbook(path, options) as workbook:
        heading = workbook.add_format({"bold": True})
        samples = workbook.add_worksheet("Samples")
        samples.freeze_panes(1, 0)
        samples.write_row(0, 0, SAMPLE_HEADERS, heading)
        for column, label in enumerate(SAMPLE_HEADERS):
            samples.set_column(column, column, len(label) + 2)

        # Each row represents an observed snapshot. Use the stored numeric
        # measurements and leave undefined values blank so they cannot count as
        # zeroes in subsequent analysis.
        for row, (sample, time, measurements) in enumerate(
            zip(
                analysis.recording.samples, analysis.times, analysis.values, strict=True
            ),
            start=1,
        ):
            values = [
                float(value) if isfinite(value) else None for value in measurements
            ]
            samples.write_row(row, 0, (sample.step, float(time), *values))

        summary = workbook.add_worksheet("Summary Statistics")
        rows = list(summary_rows(analysis))
        summary.set_column(0, 0, max(len(str(row[0])) for row in rows) + 2)
        summary.set_column(1, len(SUMMARY_HEADERS) - 1, 15)
        summary.write_row(0, 0, SUMMARY_HEADERS, heading)
        for row, cells in enumerate(rows, start=1):
            summary.write_row(row, 0, cells)

        settings = workbook.add_worksheet("Simulation Settings")
        settings.set_column(0, 0, 30)
        settings.set_column(1, 1, 20)
        settings.write_row(0, 0, ("Setting", "Value"), heading)
        for row, cells in enumerate(settings_rows(analysis.recording.config), start=1):
            settings.write_row(row, 0, cells)

        metadata = workbook.add_worksheet("Recording Metadata")
        metadata.set_column(0, 0, 31)
        metadata.set_column(1, 1, 72)
        metadata.write_row(0, 0, ("Field", "Value"), heading)
        for row, cells in enumerate(metadata_rows(analysis), start=1):
            metadata.write_row(row, 0, cells)

        # Keep workbook-level provenance without adding rows to the displayed tables.
        workbook.set_properties(
            {"comments": "Blank measurement cells indicate unavailable values."}
        )
        workbook.set_custom_property("ShoalSim software version", application_version())
        workbook.set_custom_property("Source recording path", str(analysis.source))
