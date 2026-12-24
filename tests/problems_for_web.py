"""Writes the practice videos' problems as JSON files, for tests/web.test.mjs.   python tests/problems_for_web.py <folder>"""
import json
import sys
from pathlib import Path

import pytest

from armcam.clips import practice
from test_cpp import practice_problem

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
for tag in [r.tag for r in practice()]:
    try:
        (folder / f"{tag}.json").write_text(json.dumps(practice_problem(tag)))
    except pytest.skip.Exception as why:
        print(tag, why)
