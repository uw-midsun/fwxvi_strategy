import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "folder, other", [("fsgp", "asc"), ("asc", "fsgp"), ("packaging", "fsgp")]
)
def test_packages_do_not_import_each_other(folder, other):
    files = list((ROOT / folder).rglob("*.py"))
    assert files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] != other, (
                    f"{path.relative_to(ROOT)}:{node.lineno} imports {name}; "
                    f"{folder}/ must not depend on {other}/"
                )
