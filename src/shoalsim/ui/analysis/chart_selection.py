"""Select one time-series chart or comparison for the analysis window."""

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.run_analysis import (
    AGGREGATE_METRICS,
    CHART_METRICS,
    METRICS,
    STRUCTURE_METRICS,
)

DEFAULT_CHART_COLUMNS = (0, 1)


class ChartSelectionDialog(QDialog):
    """Present grouped chart choices with one active checkbox at a time."""

    def __init__(self, parent: QWidget) -> None:
        """
        Build the chart picker and its confirmation controls.

        :param parent: Analysis window that owns the dialog.
        """
        super().__init__(parent)
        self.setWindowTitle("Select Charts")
        self._choices = QButtonGroup(self)
        self._options: dict[tuple[int, ...], QCheckBox] = {}

        content = QWidget()
        columns = QHBoxLayout(content)
        left = QVBoxLayout()
        left.addWidget(self._population_options())
        left.addWidget(self._structure_options())
        left.addStretch()
        columns.addLayout(left)
        right = QVBoxLayout()
        right.addWidget(self._aggregate_options())
        right.addStretch()
        columns.addLayout(right)
        self._options[DEFAULT_CHART_COLUMNS].setChecked(True)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        margins = layout.contentsMargins()
        scrollbar_width = scroll.verticalScrollBar().sizeHint().width()
        width = content.sizeHint().width() + scrollbar_width
        self.resize(width + margins.left() + margins.right(), 550)

    @property
    def selected_columns(self) -> tuple[int, ...]:
        """
        Read the series associated with the checked option.

        :return: Metric columns to display together.
        """
        return tuple(self._options)[self._choices.checkedId()]

    def open_for(self, columns: tuple[int, ...]) -> None:
        """
        Restore the applied choice before showing the dialog.

        :param columns: Metric columns currently displayed.
        """
        self._options[columns].setChecked(True)
        self.open()

    def _add_option(
        self, layout: QVBoxLayout, label: str, columns: tuple[int, ...]
    ) -> None:
        """
        Add a checkbox to the shared exclusive selection group.

        :param layout: Layout inside the corresponding chart category.
        :param label: Chart name shown beside the checkbox.
        :param columns: Metric columns to show when the option is selected.
        """
        checkbox = QCheckBox(label)
        self._choices.addButton(checkbox, len(self._options))
        self._options[columns] = checkbox
        layout.addWidget(checkbox)

    def _population_options(self) -> QGroupBox:
        """
        Build options for the original whole-population series.

        :return: Whole-population chart group.
        """
        group = QGroupBox("Whole-population behaviour")
        layout = QVBoxLayout(group)
        for index, metric in enumerate(METRICS):
            self._add_option(layout, metric.heading, (index,))

        self._add_option(
            layout, "Polarisation and rotational order", DEFAULT_CHART_COLUMNS
        )
        return group

    def _structure_options(self) -> QGroupBox:
        """
        Build options for time series of population spatial organisation.

        :return: Spatial structure chart group.
        """
        group = QGroupBox("Population spatial structure")
        layout = QVBoxLayout(group)
        for index, metric in enumerate(STRUCTURE_METRICS, start=len(METRICS)):
            self._add_option(layout, metric.heading, (index,))

        return group

    def _aggregate_options(self) -> QGroupBox:
        """
        Build aggregate and whole-population comparison options.

        :return: Group behaviour chart group.
        """
        group = QGroupBox("Aggregate group behaviour and comparisons")
        layout = QVBoxLayout(group)
        next_column = len(METRICS) + len(STRUCTURE_METRICS)
        for population_column, aggregates in enumerate(AGGREGATE_METRICS):
            columns = tuple(range(next_column, next_column + len(aggregates)))
            for column in columns:
                self._add_option(layout, CHART_METRICS[column].heading, (column,))

            metric = METRICS[population_column]
            self._add_option(
                layout,
                f"{metric.label} · population and groups",
                (population_column, *columns),
            )
            next_column += len(columns)

        return group
