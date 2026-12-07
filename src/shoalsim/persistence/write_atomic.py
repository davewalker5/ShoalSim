"""Write complete files before publishing them at their destination."""

from collections.abc import Iterable
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory


def write_atomically(path: Path, chunks: Iterable[bytes]) -> None:
    """Write a file beside its destination and replace the destination on success.

    :param path: Destination path.
    :param chunks: Encoded file contents in write order.
    :raises OSError: Writing or replacing the file fails.
    """
    if path.is_symlink():
        path = path.resolve()

    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("wb") as stream:
            stream.writelines(chunks)

        if path.is_file():
            temporary.chmod(S_IMODE(path.stat().st_mode))

        temporary.replace(path)
