"""Where the solver itself puts the arm's points in a few frames, for tests/room.test.mjs.   python tests/drawn_for_page.py <recording> <frame>..."""
import json
import sys
from pathlib import Path

import numpy as np

from armcam import door
from armcam.arm import load_arm, points, sagged
from armcam.solve import drawn_points, log_at

saved = json.loads((Path(__file__).parents[1] / "site" / "solve" / f"{sys.argv[1]}.json").read_text(encoding="utf-8"))
frames, p, a = [int(f) for f in sys.argv[2:]], saved["problem"], door.answer(saved["quick"])
arm, log = load_arm("so100"), np.array(p["log"], float)
stood, _ = log_at(sagged(arm, log, a.give, a.convention), np.array(frames) - a.delay_ms / 1000 * p["fps"])
print(json.dumps({"pixels": drawn_points(a, arm, log, p["fps"], frames).tolist(), "places": points(arm, stood, a.zeros_deg, a.convention).tolist()}))
