"""Native editor for simulation settings."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QScrollArea,
    QSpinBox,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from shoalsim.configuration import (
    DEFAULTS,
    NUMERIC_CONTROLS,
    Boundary,
    Configuration,
    Headings,
    PredatorMode,
)

Control = QSpinBox | QDoubleSpinBox | QComboBox | QCheckBox

GROUPS = (
    ("Population", ("population",)),
    (
        "Behavioural zones",
        ("repulsion_radius", "orientation_radius", "attraction_radius"),
    ),
    ("Movement and perception", ("speed", "turn_rate", "field_of_view", "noise")),
    ("Environment", ("width", "height", "boundary")),
    (
        "Predator Avoidance",
        (
            "predator_enabled",
            "predator_mode",
            "predator_x_percent",
            "predator_y_percent",
            "predator_chase_speed",
            "predator_chase_turn_rate",
            "predator_chase_headings",
            "predator_chase_radius",
            "predator_chase_group_distance",
            "predator_chase_interval",
            "predator_detection_radius",
            "predator_avoidance_weight",
            "predator_avoidance_exponent",
        ),
    ),
    ("Initial conditions", ("headings", "seed")),
    ("Execution", ("time_step",)),
)
PREDATOR_ENABLED_LABEL = "Enable predator"

CHOICES = {
    "predator_mode": (
        "Pursuit mode",
        PredatorMode,
        "Choose how to select a target among detectable fish.",
    ),
    "predator_chase_headings": (
        "Chase start heading",
        Headings,
        "Start facing right or use a seeded heading.",
    ),
    "boundary": ("Boundary", Boundary, "Wrap at edges or reflect at solid walls."),
    "headings": (
        "Headings",
        Headings,
        "Start with random headings or all facing right.",
    ),
}


class ParameterEditor(QScrollArea):
    """Display model parameters without binding them to the active simulation."""

    changed = Signal()
    new_seed_requested = Signal()

    def __init__(self) -> None:
        """Build grouped controls inside a scrollable panel."""
        super().__init__()
        self._controls: dict[str, Control] = {}
        self._model_groups: list[QGroupBox] = []
        panel = QWidget()
        self._cards = QVBoxLayout(panel)
        for title, names in GROUPS:
            group = QGroupBox(title)
            form = QFormLayout(group)
            for name in names:
                label, control = self._create_control(name)
                self._controls[name] = control
                if name == "seed":
                    assert isinstance(control, QSpinBox)
                    form.addRow(label, self._seed_row(control))
                else:
                    form.addRow(label, control)

            self._model_groups.append(group)
            self._cards.addWidget(group)

        self._cards.addStretch()
        self.setWidget(panel)
        self.setWidgetResizable(True)
        self.load(DEFAULTS)

    def add_card(self, card: QGroupBox) -> None:
        """
        Append a settings card to the scrollable stack.

        :param card: Card to insert before the trailing spacer.
        """
        self._cards.insertWidget(self._cards.count() - 1, card)

    def set_model_controls_enabled(self, enabled: bool) -> None:
        """
        Set whether model parameters can be edited.

        :param enabled: Whether to enable the model parameter cards.
        """
        for group in self._model_groups:
            group.setEnabled(enabled)

    def _seed_row(self, control: QWidget) -> QWidget:
        """
        Place the seed input and its regeneration button side by side.

        :param control: Seed input widget.
        :return: Widget containing the seed controls.
        """
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(control)
        button = QToolButton()
        button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        )
        button.setAccessibleName("New seed")
        button.setToolTip(
            "Generate a new seed and restart the simulation at time zero."
        )
        button.clicked.connect(self.new_seed_requested)
        layout.addWidget(button)
        layout.addStretch()
        return row

    def _create_control(self, name: str) -> tuple[str, Control]:
        """
        Build a control whose range and precision match the model.

        :param name: Configuration field.
        :return: Label and native input widget.
        """
        if name == "predator_enabled":
            checkbox = QCheckBox()
            checkbox.setAccessibleName(PREDATOR_ENABLED_LABEL)
            checkbox.toggled.connect(self.changed)
            return PREDATOR_ENABLED_LABEL, checkbox

        if name in CHOICES:
            label, enum_type, tooltip = CHOICES[name]
            choices = QComboBox()
            for value in enum_type:
                choices.addItem(value.value)

            choices.setToolTip(tooltip)
            choices.currentIndexChanged.connect(self.changed)
            return label, choices

        spec = NUMERIC_CONTROLS[name]
        if spec.decimals:
            control = QDoubleSpinBox()
            control.setDecimals(spec.decimals)
            control.setSingleStep(0.001 if name == "time_step" else 0.1)
            control.setRange(float(spec.minimum), float(spec.maximum))
        else:
            control = QSpinBox()
            control.setRange(int(spec.minimum), int(spec.maximum))

        control.setToolTip(spec.tooltip)
        control.setKeyboardTracking(False)
        control.valueChanged.connect(self.changed)
        return spec.label, control

    def load(self, config: Configuration) -> None:
        """
        Replace the editor values and announce one change.

        :param config: Settings to show in the editor.
        """
        for name, control in self._controls.items():
            value = getattr(config, name)
            control.blockSignals(True)
            if isinstance(control, QComboBox):
                control.setCurrentText(value.value)
            elif isinstance(control, QCheckBox):
                control.setChecked(value)
            else:
                control.setValue(value)

            control.blockSignals(False)

        self.changed.emit()

    @property
    def seed(self) -> int:
        """Return the seed in the editor even when other fields are invalid."""
        return self._seed_control.value()

    @property
    def _seed_control(self) -> QSpinBox:
        """Return the integer editor for the seed."""
        control = self._controls["seed"]
        assert isinstance(control, QSpinBox)
        return control

    def set_seed(self, seed: int) -> None:
        """
        Replace the seed without modifying other editor values.

        :param seed: New random seed.
        """
        self._seed_control.setValue(seed)

    def configuration(self) -> Configuration:
        """
        Read and validate the editor values.

        :return: Validated run settings.
        :raises ValueError: Zone radii are out of order.
        """
        values = {}
        for name, control in self._controls.items():
            if isinstance(control, QComboBox):
                values[name] = CHOICES[name][1](control.currentText())
            elif isinstance(control, QCheckBox):
                values[name] = control.isChecked()
            else:
                values[name] = control.value()

        return Configuration(**values)
