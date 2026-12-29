"""Render the existing Sphinx documentation in MkDocs Shadcn.

RST and Markdown under docs/source remain the source of the prose. The
method-page generator runs before this script in CI.
"""

from __future__ import annotations

import ast
import re
import shutil
from functools import lru_cache
from pathlib import Path

import pypandoc


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "source"
OUTPUT = ROOT / "docs" / ".mkdocs"


def title(path: Path) -> str:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for line, underline in zip(lines, lines[1:]):
        if line.strip() and len(underline.strip()) >= len(line.strip()):
            if set(underline.strip()) in ({"="}, {"-"}):
                return line.strip()
    return path.stem.replace("_", " ")


def expand_toctrees(text: str, page: Path) -> str:
    lines = text.splitlines()
    result: list[str] = []
    index = 0
    while index < len(lines):
        if not lines[index].startswith(".. toctree::"):
            result.append(lines[index])
            index += 1
            continue
        index += 1
        options: dict[str, str] = {}
        entries: list[str] = []
        while index < len(lines):
            line = lines[index]
            if not line.strip():
                index += 1
                continue
            if not line.startswith((" ", "\t")):
                break
            value = line.strip()
            if value.startswith(":"):
                key, _, val = value[1:].partition(":")
                options[key] = val.strip()
            else:
                entries.append(value)
            index += 1
        if "hidden" in options:
            continue
        if options.get("caption"):
            result.extend(["", options["caption"], "~" * len(options["caption"]), ""])
        for entry in entries:
            if entry == "self":
                continue
            labelled = re.fullmatch(r"(.+?)\s*<(.+)>", entry)
            label, target = labelled.groups() if labelled else (None, entry)
            source_path = (page.parent / target).with_suffix(".rst")
            if not source_path.exists():
                source_path = source_path.with_suffix(".md")
            if not source_path.exists():
                if target == "api/methods":
                    label = label or "Methods"
                else:
                    raise FileNotFoundError(f"{page}: missing toctree page {target}")
            result.append(f"- `{label or title(source_path)} <{target}.md>`_")
        result.append("")
    return "\n".join(result) + "\n"


def resolve_roles(text: str) -> str:
    def doc(match: re.Match[str]) -> str:
        value = match.group(1)
        labelled = re.fullmatch(r"(.+?)\s*<(.+)>", value)
        label, target = labelled.groups() if labelled else (value, value)
        return f"`{label} <{target}.md>`_"

    def ref(match: re.Match[str]) -> str:
        value = match.group(1)
        labelled = re.fullmatch(r"(.+?)\s*<method-(.+)>", value)
        if labelled:
            label, method = labelled.groups()
            return f"`{label} <methods/{method}.md>`_"
        return f"``{value}``"

    text = re.sub(r":doc:`([^`]+)`", doc, text)
    return re.sub(r":ref:`([^`]+)`", ref, text)


@lru_cache(maxsize=None)
def resolve_api_name(name: str) -> str:
    """Point lazy public method exports at their source definitions."""
    methods = ROOT / "stable_pretraining" / "methods"
    if name.startswith("stable_pretraining.methods."):
        symbol = name.removeprefix("stable_pretraining.methods.")
        if "." in symbol:
            return name
        candidates = sorted(methods.rglob("*.py"))
    elif name.startswith("stable_pretraining.forward."):
        symbol = name.removeprefix("stable_pretraining.forward.")
        if "." in symbol:
            return name
        candidates = [ROOT / "stable_pretraining" / "forward.py"]
        candidates += sorted(methods.glob("*/forward.py"))
    else:
        return name
    for path in candidates:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == symbol
            for node in tree.body
        ):
            return ".".join(path.relative_to(ROOT).with_suffix("").parts) + "." + symbol
    return name


def render_api_directives(markdown: str, module: str) -> str:
    markdown = re.sub(
        r"(?ms)<div class=\"(?:module|currentmodule)\">\s*.*?\s*</div>",
        "",
        markdown,
    )

    def api(match: re.Match[str]) -> str:
        names = match.group(1).split()
        return "\n\n" + "\n\n".join(
            f"::: {resolve_api_name(name if name.startswith('stable_pretraining.') else module + '.' + name)}"
            for name in names
        ) + "\n\n"

    for directive in ("autosummary", "autoclass", "autofunction"):
        markdown = re.sub(
            rf"(?ms)<div class=\"{directive}\"[^>]*>\s*(.*?)\s*</div>",
            api,
            markdown,
        )
    markdown = re.sub(
        r"(?ms)<div class=\"minigallery\"[^>]*>.*?</div>",
        "\n\n[Examples](../../examples/index.md)\n\n",
        markdown,
    )
    return markdown


def convert_rst(source: Path) -> str:
    text = source.read_text(encoding="utf-8-sig")
    if source == SOURCE / "index.rst":
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        readme = re.sub(r"^# stable-pretraining\n", "", readme, count=1)
        def readme_link(match: re.Match[str]) -> str:
            target = match.group(1)
            if target.startswith("docs/source/") and target.endswith(".rst"):
                return "](" + target.removeprefix("docs/source/")[:-4] + ".md)"
            if target == "METHODS.md":
                return "](api/methods.md)"
            return "](" + "https://github.com/galilai-group/stable-pretraining/blob/main/" + target + ")"

        readme = re.sub(r"\]\(((?!https?://|#)[^)]+)\)", readme_link, readme)
        readme = re.sub(
            r"(?m)^\(([a-zA-Z0-9_-]+)\)=\n(#+ .+)$",
            r"\2 {#\1}",
            readme,
        )
        text = re.sub(
            r"(?m)^\.\. include:: ../../README.md\n[ \t]+:parser: myst_parser.sphinx_\n",
            "",
            text,
        )
    else:
        readme = ""
    if source == SOURCE / "releases.rst":
        text = text.replace(
            ".. include:: ../../RELEASES.rst",
            (ROOT / "RELEASES.rst").read_text(encoding="utf-8"),
        )
    if source == SOURCE / "bibliography.rst":
        bibs = [SOURCE / "references.bib", SOURCE / "_generated" / "methods.bib"]
        text = "# Bibliography\n\n" + "\n\n".join(
            f"```bibtex\n{p.read_text(encoding='utf-8')}```"
            for p in bibs if p.exists()
        )
        return text + "\n"
    text = expand_toctrees(resolve_roles(text), source)
    module_match = re.search(r"(?m)^\.\. currentmodule::\s*(\S+)", text)
    module = module_match.group(1) if module_match else "stable_pretraining"
    markdown = pypandoc.convert_text(text, "gfm", format="rst")
    markdown = render_api_directives(markdown, module)
    markdown = re.sub(
        r'(<img\s+src=")(?!https?://|/|data:)([^"]+)',
        r"\1../\2",
        markdown,
    )
    page = (readme + "\n\n" + markdown).strip() + "\n"
    if source == SOURCE / "index.rst":
        page = "---\ntitle: stable-pretraining\nsidebar_title: Home\n---\n\n" + page
    return page


def generate_examples() -> None:
    source_dir = ROOT / "examples"
    output_dir = OUTPUT / "examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    links = []
    for source in sorted(source_dir.rglob("*.py")):
        relative = source.relative_to(source_dir)
        target = output_dir / relative.with_suffix(".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        code = source.read_text(encoding="utf-8")
        description = ast.get_docstring(ast.parse(code)) or ""
        display_title = next(
            (line.strip() for line in description.splitlines() if line.strip()),
            source.stem,
        )
        if description:
            description = pypandoc.convert_text(
                description, "gfm", format="rst"
            ).strip()
            description = re.sub(
                r"^# " + re.escape(display_title) + r"\n+",
                "",
                description,
                count=1,
            )
        target.write_text(
            f"# {display_title}\n\n{description}\n\n```python\n{code}\n```\n",
            encoding="utf-8",
        )
        links.append(
            f"- [{display_title}]({relative.with_suffix('.md').as_posix()})"
        )
    (output_dir / "index.md").write_text(
        "# Examples\n\n" + "\n".join(links) + "\n", encoding="utf-8"
    )


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)
    for source in SOURCE.rglob("*"):
        if "_templates" in source.parts or source.name == "sg_execution_times.rst":
            continue
        target = OUTPUT / source.relative_to(SOURCE)
        if source.suffix == ".rst":
            target = target.with_suffix(".md")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(convert_rst(source), encoding="utf-8")
        elif source.suffix == ".md":
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        elif source.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".svg"}:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    methods = OUTPUT / "api" / "methods.md"
    if not methods.exists():
        methods.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "METHODS.md", methods)
    generate_examples()
    assets = OUTPUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("site.css", "badges.js"):
        shutil.copy2(ROOT / "docs" / name, assets / name)


if __name__ == "__main__":
    main()
