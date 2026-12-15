"""Interpret recorded experiment evidence independently of analysis."""

from pathlib import Path

from shoalsim.interpretation.evidence import load_evidence
from shoalsim.interpretation.report import render_report
from shoalsim.interpretation.rules import interpret
from shoalsim.interpretation.synthesis import synthesise
from shoalsim.persistence.write_atomic import write_atomically


def export_interpretation(report_folder: Path) -> Path:
    """Publish an interpretation alongside its source analysis results.

    :param report_folder: Existing directory containing analysis-results.json.
    :return: Path to the generated interpretation.
    :raises ValueError: The evidence or destination is invalid.
    :raises OSError: The source or destination cannot be accessed.
    """
    source = report_folder / "analysis-results.json"
    analytical_report = report_folder / "report.html"
    evidence = load_evidence(source)
    target = report_folder / "interpretation.html"
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"interpretation output must be a regular file: {target}")

    if any(path.resolve() == target.resolve() for path in (source, analytical_report)):
        raise ValueError(
            f"interpretation output would replace analysis evidence: {target}"
        )

    findings = interpret(evidence)
    report = render_report(
        evidence, synthesise(evidence, findings), analytical_report.is_file()
    )
    write_atomically(target, (report.encode("utf-8"),))
    return target
