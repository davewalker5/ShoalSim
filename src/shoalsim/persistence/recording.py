"""Capture simulation snapshots and exchange them as versioned JSON."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from math import pi
from pathlib import Path

import numpy as np

from shoalsim.model.configuration import MODEL_VERSION, Configuration
from shoalsim.model.state import PredatorState, Snapshot
from shoalsim.persistence.write_atomic import write_atomically

FILE_TYPE = "shoalsim-run-recording"
LEGACY_SCHEMA_VERSION = 1
PURSUIT_SCHEMA_VERSION = 2
SCHEMA_VERSION = 3
LEGACY_SNAPSHOT_UNITS = {
    "position": "BL",
    "heading": "counterclockwise radians from positive x",
}
SNAPSHOT_UNITS = {**LEGACY_SNAPSHOT_UNITS, "speed": "BL/s"}
DEFAULT_INTERVAL = 10

# Bound both retained array data and per-snapshot overhead for small populations.
MAX_SAMPLE_BYTES = 64 * 1024**2
MAX_SNAPSHOTS = 100_000


@dataclass(frozen=True)
class RunRecording:
    """Applied settings and ordered snapshots available to offline analysis."""

    config: Configuration
    interval: int
    samples: tuple[Snapshot, ...]
    interrupted: bool
    source_checksum: str = ""
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> RunRecording:
        """
        Read a validated recording with read-only snapshot arrays.

        :param path: JSON recording file.
        :return: Run settings and samples.
        :raises OSError: Reading fails.
        :raises ValueError: The file is malformed or unsupported.
        """
        # Identify the exact bytes that supplied these snapshots, even if the
        # recording is edited or removed before the analysis is exported.
        content = path.read_bytes()
        data = json.loads(content.decode("utf-8"))
        checksum = sha256(content).hexdigest()
        del content
        if not isinstance(data, dict) or data.get("file_type") != FILE_TYPE:
            raise ValueError("A ShoalSim run recording is required.")

        schema_version = data.get("schema_version")
        if type(schema_version) is not int or schema_version not in (
            LEGACY_SCHEMA_VERSION,
            PURSUIT_SCHEMA_VERSION,
            SCHEMA_VERSION,
        ):
            raise ValueError("Unsupported run recording schema version.")

        if (
            type(data.get("model_version")) is not int
            or data["model_version"] != MODEL_VERSION
        ):
            raise ValueError("Unsupported run recording model version.")

        units = (
            SNAPSHOT_UNITS
            if schema_version == SCHEMA_VERSION
            else LEGACY_SNAPSHOT_UNITS
        )
        if data.get("snapshot_units") != units:
            raise ValueError("Unsupported snapshot units.")

        config = Configuration.from_json(json.dumps(data.get("configuration")))
        if config.predator_enabled and schema_version == LEGACY_SCHEMA_VERSION:
            raise ValueError("Pursuit requires a recording with predator snapshots.")

        if config.escape_speed_enabled and schema_version < SCHEMA_VERSION:
            raise ValueError("Escape speed requires a recording with fish speeds.")

        coverage = data.get("coverage")
        samples = data.get("samples")
        if (
            not isinstance(coverage, dict)
            or not isinstance(samples, list)
            or not samples
        ):
            raise ValueError("Recording coverage and samples are required.")

        interval = coverage.get("interval_steps")
        interrupted = coverage.get("interrupted")
        last_step = (len(samples) - 1) * interval if type(interval) is int else None
        if (
            last_step is None
            or interval < 1
            or type(interrupted) is not bool
            or type(coverage.get("first_step")) is not int
            or coverage["first_step"] != 0
            or type(coverage.get("last_step")) is not int
            or coverage["last_step"] != last_step
        ):
            raise ValueError("Invalid recording coverage.")

        snapshots = tuple(
            _decode_snapshot(sample, index * interval, config)
            for index, sample in enumerate(samples)
        )
        return cls(config, interval, snapshots, interrupted, checksum, schema_version)


def _decode_snapshot(sample: object, step: int, config: Configuration) -> Snapshot:
    """
    Validate one sample and recover the model's array representation.

    :param sample: Decoded JSON sample.
    :param step: Expected simulation step.
    :param config: Applied settings for fish and predator validation.
    :return: Read-only snapshot.
    :raises ValueError: The sample has an invalid step or fish state.
    """
    if (
        not isinstance(sample, dict)
        or type(sample.get("step")) is not int
        or sample["step"] != step
    ):
        raise ValueError(f"Expected a snapshot at step {step}.")

    fish = sample.get("fish")
    if not isinstance(fish, list) or len(fish) > config.population:
        raise ValueError(f"Invalid fish states at step {step}: invalid fish array.")

    maximum = np.finfo(float).max.item()
    invalid = [
        index
        for index, state in enumerate(fish)
        if not isinstance(state, list)
        or len(state) != 3
        or any(
            type(value) not in (int, float) or not -maximum <= value <= maximum
            for value in state
        )
    ]
    invalid.extend(range(len(fish), config.population))
    if invalid:
        raise ValueError(f"Invalid fish states at step {step} for fish IDs {invalid}.")

    states = np.asarray(fish, dtype=np.float64)

    predator = None
    if config.predator_enabled:
        pose = sample.get("predator")
        if (
            not isinstance(pose, list)
            or len(pose) != 3
            or any(type(value) not in (int, float) for value in pose)
            or not 0 <= pose[0] <= config.width
            or not 0 <= pose[1] <= config.height
            or not -pi <= pose[2] < pi
        ):
            raise ValueError(f"Invalid pursuit predator state at step {step}.")

        predator = PredatorState((float(pose[0]), float(pose[1])), float(pose[2]))

    speeds = None
    if config.escape_speed_enabled:
        values = sample.get("speeds")
        if not isinstance(values, list) or len(values) > config.population:
            raise ValueError(
                f"Invalid fish speeds at step {step}: invalid speed array."
            )

        invalid = [
            index
            for index, value in enumerate(values)
            if type(value) not in (int, float)
            or not config.speed <= value <= config.escape_speed
        ]
        invalid.extend(range(len(values), config.population))
        if invalid:
            raise ValueError(
                f"Invalid fish speeds at step {step} for fish IDs {invalid}."
            )

        speeds = np.array(values, dtype=float)
        speeds.setflags(write=False)

    states.setflags(write=False)
    return Snapshot(states[:, :2], states[:, 2], step, predator, speeds)


class Recorder:
    """Retain immutable model snapshots at a fixed simulation-step interval."""

    def __init__(self, config: Configuration, interval: int, initial: Snapshot) -> None:
        """
        Start recording from step zero.

        :param config: Applied simulation settings.
        :param interval: Positive number of steps between snapshots.
        :param initial: Initial model snapshot.
        """
        if type(interval) is not int or interval < 1 or initial.step != 0:
            raise ValueError("Recording requires step zero and a positive interval.")

        if config.predator_enabled and initial.predator is None:
            raise ValueError("Pursuit recording requires an initial predator pose.")

        if config.escape_speed_enabled and initial.speeds is None:
            raise ValueError("Escape speed recording requires initial fish speeds.")

        self.config = config
        self.interval = interval
        self._samples = [initial]
        sample_bytes = initial.positions.nbytes + initial.headings.nbytes
        if initial.predator is not None:
            sample_bytes += 3 * np.dtype(np.float64).itemsize

        if initial.speeds is not None:
            sample_bytes += initial.speeds.nbytes

        self._capacity = min(MAX_SNAPSHOTS, max(1, MAX_SAMPLE_BYTES // sample_bytes))
        self.interrupted = False
        self.unsaved = True

    @property
    def last_step(self) -> int:
        """Return the last recorded simulation step."""
        return self._samples[-1].step

    @property
    def sample_count(self) -> int:
        """Return the number of retained snapshots."""
        return len(self._samples)

    def capture(self, snapshot: Snapshot) -> None:
        """
        Retain a scheduled snapshot if the recording still has capacity.

        :param snapshot: The snapshot published by the latest physics step.
        """
        if self.interrupted or snapshot.step % self.interval:
            return

        if self.config.predator_enabled and snapshot.predator is None:
            raise ValueError(
                "Pursuit recording requires a predator pose in each sample."
            )

        if self.config.escape_speed_enabled and snapshot.speeds is None:
            raise ValueError(
                "Escape speed recording requires fish speeds in each sample."
            )

        self.unsaved = True
        if self.sample_count >= self._capacity:
            self.interrupted = True
            return

        self._samples.append(snapshot)

    def save(self, path: Path) -> None:
        """Save the retained snapshots and mark them saved after publication.

        :param path: Destination JSON recording file.
        :raises OSError: The recording could not be written.
        :raises ValueError: The recording could not be encoded.
        """
        write_atomically(path, self.json_chunks())
        self.unsaved = False

    def json_chunks(self) -> Iterator[bytes]:
        """
        Encode the current recording one snapshot at a time.

        :return: Successive UTF-8 JSON chunks for a synchronous export.
        """
        header = {
            "file_type": FILE_TYPE,
            "schema_version": SCHEMA_VERSION,
            "model_version": MODEL_VERSION,
            "configuration": json.loads(self.config.to_json()),
            "snapshot_units": SNAPSHOT_UNITS,
            "coverage": {
                "first_step": 0,
                "last_step": self.last_step,
                "interval_steps": self.interval,
                "interrupted": self.interrupted,
            },
        }
        yield (json.dumps(header, indent=2)[:-2] + ',\n  "samples": [\n').encode(
            "utf-8"
        )
        for index, snapshot in enumerate(self._samples):
            fish = np.column_stack((snapshot.positions, snapshot.headings)).tolist()
            sample_state = {"step": snapshot.step, "fish": fish}
            predator = snapshot.predator
            if predator is not None:
                sample_state["predator"] = [*predator.position, predator.heading]

            if snapshot.speeds is not None:
                sample_state["speeds"] = snapshot.speeds.tolist()

            sample = json.dumps(
                sample_state,
                allow_nan=False,
                separators=(",", ":"),
            )
            prefix = ",\n" if index else ""
            yield (prefix + "    " + sample).encode("utf-8")

        yield b"\n  ]\n}\n"
