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

from shoalsim.analysis.chart_options import CHART_GROUPS, DEFAULT_CHART_COLUMNS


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
        groups = [
            self._build_group(name, options) for name, options in CHART_GROUPS.items()
        ]
        left.addWidget(groups[0])
        left.addWidget(groups[1])
        left.addStretch()
        columns.addLayout(left)
        right = QVBoxLayout()
        right.addWidget(groups[2])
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

    def _build_group(self, name: str, options: dict[str, tuple[int, ...]]) -> QGroupBox:
        """
        Build the checkboxes for a chart category.

        :param name: Category heading.
        :param options: Chart names mapped to metric columns.
        :return: Group containing the category's chart options.
        """
        group = QGroupBox(name)
        layout = QVBoxLayout(group)
        for label, columns in options.items():
            self._add_option(layout, label, columns)

        return group
