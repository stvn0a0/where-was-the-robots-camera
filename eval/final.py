"""The final test's scoring, with a look at the marks first. It runs once, so nothing about them may be unclear.

    python -m eval.final check      # are the marks complete? Doesn't run the tool on anything
    python -m eval.final score      # the same check, then `armcam.gate final`

The rules are in docs/final-rules.md. The marks are expected on the Desktop, in the folder "Robot camera".
"""
import json
import sys
from pathlib import Path

from armcam import gate
from armcam.clips import final_file
from armcam.models import ROOT

FOLDER = Path.home() / "iCloudDrive" / "Desktop" / "Robot camera"


def the_file(folder) -> Path:
    """The finished export. Two different ones are never guessed between."""
    files = sorted((p for p in Path(folder).glob("marks-final*.json") if "unfinished" not in p.name), key=lambda p: (len(p.name), p.name))
    if not files:
        raise SystemExit(f"there's no finished export of the marks in {folder}")
    if len({json.dumps(json.loads(p.read_text(encoding="utf-8"))) for p in files}) > 1:
        raise SystemExit(f"which one holds the marks? {[p.name for p in files]} differ. Leave only the last export in {folder}")
    return files[0]


def ready(marks, key, order) -> list[str]:
    """The ten recordings that will be scored. Stops when a picture that was in play isn't marked yet.

    In play: the first ten, and one spare for each recording in play that has too few clear marks. marker.js shows them by the same rule.
    """
    if other := {m["id"] for m in marks} - set(key):
        raise SystemExit(f"{len(other)} marks were made on another page than the last one that was built")
    done, (by_clip, _) = {(m["id"], m["joint"]) for m in marks}, gate.sort_marks(marks, key)
    count = gate.FINAL_COUNT
    for n, tag in enumerate(order):
        if n >= count:
            break
        missing = sum((i, joint) not in done for i, at in key.items() if at["clip"] == tag for joint in gate.JOINTS)
        if missing:
            raise SystemExit(f"the marking isn't finished: {tag} still has {missing} joints to go")
        count += sum(m["kind"] == "clear" for m in by_clip[tag]) < gate.CLEAR_NEEDED
    return gate.taken(order, by_clip)


def main(what):
    if what not in ("check", "score"):
        raise SystemExit(__doc__)
    file = the_file(FOLDER)
    key = json.loads((ROOT / "marker" / "out" / "key-final.json").read_text(encoding="utf-8"))
    ten = ready(json.loads(file.read_text(encoding="utf-8")), key, list(final_file()["clip"]))
    print(f"{file.name} is complete. To be scored: {', '.join(ten)}")
    if changed := gate.changed_since_the_freeze():
        raise SystemExit(f"but this isn't the frozen tool: {changed}")
    if what == "score":
        gate.main("final", file)


if __name__ == "__main__":
    main(*sys.argv[1:] or [""])
