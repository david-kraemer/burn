"""The library and ``--json`` never load Rich or the terminal package.

Each check runs in a fresh interpreter: this one has already imported both.
"""

import os
import subprocess
import sys

import pytest

from burn.cli import VIEWS

LOADED = "print(sorted({'rich', 'burn.tui'} & set(sys.modules)), file=sys.stderr)"


def loaded(code, home):
    """What the code printed, and which of ``rich`` and ``burn.tui`` it loaded."""
    done = subprocess.run(
        [sys.executable, "-c", f"import sys\n{code}\n{LOADED}"],
        capture_output=True, text=True, timeout=30, check=False,
        env={**os.environ, "HOME": str(home)},
    )
    assert done.returncode == 0, done.stderr
    return done.stdout, done.stderr.strip()


def test_importing_the_library_loads_neither(tmp_path):
    assert loaded("import burn", tmp_path) == ("", "[]")


def test_no_json_view_loads_either(tmp_path):
    runs = [[name, *(["any"] if name == "session" else []), "--json", "--no-remote"]
            for name in VIEWS]
    code = f"import burn.cli\nfor argv in {runs!r}:\n    burn.cli.main(argv)"
    out, found = loaded(code, tmp_path)
    assert len(out.splitlines()) == len(VIEWS) and found == "[]"


def test_the_json_stream_loads_neither(tmp_path):
    # Two real documents, then the end: --follow alone would never return.
    code = """
import burn.cli
endless = burn.cli.burn_documents

async def two(*args, **kwargs):
    stream = endless(*args, **kwargs)
    yield await anext(stream)
    yield await anext(stream)
    await stream.aclose()

burn.cli.burn_documents = two
burn.cli.main(["--json", "--follow", "--no-remote", "--interval", "0.01"])
"""
    out, found = loaded(code, tmp_path)
    assert len(out.splitlines()) == 2 and found == "[]"


@pytest.mark.parametrize("argv", [["tools"], ["--no-remote"]])
def test_a_text_view_loads_both(argv, tmp_path):
    """The control: these checks can see the imports they rule out above."""
    out, found = loaded(f"import burn.cli\nburn.cli.main({argv!r})", tmp_path)
    assert out.strip() and found == "['burn.tui', 'rich']"
