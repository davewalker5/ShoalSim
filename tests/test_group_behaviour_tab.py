"""Verify the behavioural space against controlled replay samples."""

from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication

from shoalsim.analysis import analyse
from shoalsim.analysis_window import AnalysisWindow
from shoalsim.configuration import DEFAULTS, Boundary
from shoalsim.measurement import DEFAULT_ENCOUNTER_DISTANCE
from shoalsim.recording import RunRecording
from shoalsim.spatial import SpatialGroupSettings
from shoalsim.state import Snapshot
from shoalsim.viewport import group_colour


def test_group_behaviour_follows_replay_and_connectivity(tmp_path: Path) -> None:
    """
    Plot aligned and rotating groups, then exercise missing readings and groups.

    :param tmp_path: Directory for the recording's analysis source path.
    """
    application = QApplication.instance() or QApplication([])
    config = replace(DEFAULTS, population=7, boundary=Boundary.ENCLOSED)
    positions = np.array(
        [[5, 5], [15, 5], [16, 5], [30, 6], [29, 5], [30, 4], [31, 5]],
        dtype=float,
    )
    headings = np.array([0, 0, 0, np.pi, -np.pi / 2, 0, np.pi / 2])
    initial = Snapshot(positions, headings, 0)
    final = Snapshot(np.full_like(positions, 10), headings, 10)
    recording = RunRecording(config, 10, (initial, final), False)
    result = analyse(
        tmp_path / "groups.json",
        recording,
        DEFAULT_ENCOUNTER_DISTANCE,
        Event(),
        Mock(),
        group_settings=SpatialGroupSettings(),
    )
    window = AnalysisWindow()
    try:
        window._display(result)
        tab = window._group_behaviour_tab
        assert window._tabs.tabText(window._tabs.indexOf(tab)) == "Group Behaviour"
        window._tabs.setCurrentWidget(tab)
        window.show()
        application.processEvents()
        assert not tab.grab().isNull()

        plot = tab._plot
        assert [group.component_id for group, _ in plot.groups] == [1, 2]
        assert np.allclose(plot.groups[0][1], (1, 0))
        assert np.allclose(plot.groups[1][1], (0, 1))
        assert np.allclose(plot.population, result.values[0, :2])

        painter = Mock()
        plot._draw_markers(painter, QRectF(0, 0, 120, 80))
        rotating, aligned = [call.args for call in painter.drawEllipse.call_args_list]
        assert np.allclose((rotating[0].x(), rotating[0].y()), (0, 0))
        assert np.allclose((aligned[0].x(), aligned[0].y()), (120, 80))
        assert np.isclose(rotating[1] ** 2 / aligned[1] ** 2, 4 / 2)
        assert [call.args[0] for call in painter.setBrush.call_args_list[:2]] == [
            group_colour(2),
            group_colour(1),
        ]
        painter.drawPolygon.assert_called_once()

        window._replay.seek(1)
        assert not plot.groups
        assert plot.population is None
        assert "Groups with undefined readings: 1" in tab._availability.text()

        window._replay.seek(0)
        window._group_distance.setValue(0.25)
        assert not plot.groups
        assert plot.population is not None
        assert "No groups in this sample" in tab._availability.text()
    finally:
        window.close()
