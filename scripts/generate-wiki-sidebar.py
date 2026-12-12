"""Generate a GitHub wiki sidebar from a list of wiki pages."""

import argparse
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

PAGE_LINK = re.compile(r" {0,3}[-+*][ \t]+\[\[([^\[\]]+)\]\][ \t]*")
HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.+)")
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
HTML_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)


def page_headings(markdown):
    """Yield ATX heading levels and labels, skipping fenced code."""
    fence = None
    # Retain line boundaries so comments can't join two separate lines.
    markdown = HTML_COMMENT.sub(lambda match: "\n" * match[0].count("\n"), markdown)
    for line in markdown.splitlines():
        marker = FENCE.fullmatch(line)
        if fence:
            if (
                marker
                and marker[1][0] == fence[0]
                and len(marker[1]) >= len(fence)
                and not marker[2].strip()
            ):
                fence = None

            continue

        if marker and (marker[1][0] == "~" or "\x60" not in marker[2]):
            fence = marker[1]
            continue

        if heading := HEADING.fullmatch(line):
            label = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", heading[2]).strip()
            if label:
                yield len(heading[1]), label


def section_links(markdown, page, max_depth):
    """Build nested links and assign unique anchors in page order."""
    used_anchors = set()
    parent_levels = []
    for level, label in page_headings(markdown):
        # GitHub uses the visible heading text when forming section anchors.
        title = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", label)
        title = re.sub(r"<[^>]+>", "", title)
        slug = "".join(
            "-" if char == " " else char
            for char in title.lower()
            if char in " -_" or unicodedata.category(char)[0] in "LMN"
        )
        anchor = slug
        suffix = 0
        while anchor in used_anchors:
            suffix += 1
            anchor = f"{slug}-{suffix}"

        used_anchors.add(anchor)

        if level > max_depth:
            continue

        while parent_levels and parent_levels[-1] >= level:
            parent_levels.pop()

        parent_levels.append(level)
        padding = " " * (2 * (len(parent_levels) - 1))
        yield f"{padding}- [{label}]({quote(page, safe='')}#{quote(anchor)})\n"


def render_sidebar(folder, max_depth):
    template = folder / "_Sidebar-Template.md"
    lines = []
    for line in template.read_text(encoding="utf-8").splitlines(keepends=True):
        if not (link := PAGE_LINK.fullmatch(line.rstrip("\n"))):
            lines.append(line)
            continue

        if lines and lines[-1].strip():
            lines.append("\n")

        page_link = link[1]
        lines.append(f"## [[{page_link}]]\n")
        page = page_link.split("|", 1)[-1].strip()
        filename = page if page.endswith(".md") else f"{page}.md"
        if Path(filename).name != filename:
            raise ValueError(f"Wiki page must be in the template folder: {page}")

        path = folder / filename
        if not path.is_file():
            path = folder / filename.replace(" ", "-")

        markdown = path.read_text(encoding="utf-8")
        links = list(section_links(markdown, path.stem, max_depth))
        if links:
            lines.append("\n")

        lines.extend(links)

    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-f", "--folder", type=Path, help="Folder containing the template and pages"
    )
    parser.add_argument(
        "-d",
        "--depth",
        type=int,
        choices=range(1, 7),
        help="Deepest heading level to include",
    )
    args = parser.parse_args()

    output = args.folder / "_Sidebar.md"
    try:
        sidebar = render_sidebar(args.folder, args.depth)
        output.write_text(sidebar, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
