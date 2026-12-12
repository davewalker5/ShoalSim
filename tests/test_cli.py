"""Exercise the CLI with real recordings and exported files."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from shoalsim.model.configuration import Configuration
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset, RecordingSettings
from shoalsim.persistence.recording import RunRecording


def test_cli_simulates_and_exports_density_and_workbook(tmp_path: Path) -> None:
    """
    Run both stages and validate the generated files and strict sample bounds.

    :param tmp_path: Temporary directory for presets and stage outputs.
    """
    simulation_preset = tmp_path / "simulation.json"
    simulation_preset.write_text(
        Preset(
            Configuration(population=4, seed=12, time_step=0.1),
            RecordingSettings(enabled=False, interval=2),
        ).to_json(),
        encoding="utf-8",
    )
    analysis_preset = tmp_path / "analysis.json"
    payload = json.loads(AnalysisPreset().to_json())
    del payload["settings"]["end_sample"]
    analysis_preset.write_text(json.dumps(payload), encoding="utf-8")
    recording = tmp_path / "run.json"
    workbook = tmp_path / "results.xlsx"
    density = tmp_path / "density.png"
    order_chart = tmp_path / "order.png"
    comparison_chart = tmp_path / "comparison.png"
    command = [sys.executable, "-m", "shoalsim.cli"]
    analyse = [
        "-a",
        "-rr",
        str(recording),
        "-ap",
        str(analysis_preset),
        "-as",
        str(workbook),
    ]
    subprocess.run(
        [
            *command,
            "-s",
            "-sp",
            str(simulation_preset),
            "-du",
            "0.5",
            *analyse,
            "-dc",
            str(density),
            "--chart-png",
            "Polarisation and rotational order",
            str(order_chart),
            "-ch",
            "Mean speed · population and groups",
            str(comparison_chart),
        ],
        capture_output=True,
        check=True,
    )
    assert [sample.step for sample in RunRecording.load(recording).samples] == [0, 2, 4]
    with ZipFile(workbook) as archive:
        assert archive.testzip() is None
        assert "xl/workbook.xml" in archive.namelist()

    from PySide6.QtGui import QColor, QImage

    image = QImage(str(density))
    assert image.width() >= 1000
    assert image.height() >= 400
    assert image.pixelColor(0, 0) == QColor("white")
    assert image.pixelColor(
        image.width() // 4, image.height() // 2
    ) != image.pixelColor(0, 0)

    order = QImage(str(order_chart))
    comparison = QImage(str(comparison_chart))
    assert (order.width(), order.height()) == (1200, 600)
    assert order.pixelColor(0, 0) == QColor("white")
    assert comparison.size() == order.size()
    assert order != comparison
    assert any(
        order.pixelColor(x, order.height() // 2) != order.pixelColor(0, 0)
        for x in range(order.width())
    )

    original_workbook = workbook.read_bytes()
    duplicate = subprocess.run(
        [
            *command,
            *analyse,
            "-dc",
            str(density),
            "-ch",
            "Polarisation and rotational order",
            str(density),
        ],
        capture_output=True,
        text=True,
    )
    assert duplicate.returncode == 2
    assert "output paths must be distinct" in duplicate.stderr
    assert workbook.read_bytes() == original_workbook
    payload["settings"]["end_sample"] = 4
    analysis_preset.write_text(json.dumps(payload), encoding="utf-8")
    rejected = subprocess.run([*command, *analyse], capture_output=True, text=True)
    assert rejected.returncode == 1
    assert "within 1–3" in rejected.stderr
    assert workbook.read_bytes() == original_workbook
