"""The arms' published MuJoCo models, fetched once at a fixed version into data/models/."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

MODELS = {
    "so100": ("https://github.com/google-deepmind/mujoco_menagerie", "71f066ad0be9cd271f7ed58c030243ef157af9f4",
              "trs_so_arm100", "so_arm100.xml"),
    "so101": ("https://github.com/TheRobotStudio/SO-ARM100", "5f6d2b876a53a4872e405b991dd925556c9e38a4",
              "Simulation/SO101", "so101_new_calib.xml"),
}


def model_xml(name: str) -> Path:
    """Path of the model's XML file. Git checks every file against the commit's own hash."""
    repo, commit, folder, xml = MODELS[name]
    home = DATA / "models" / name
    if not (home / ".done").exists():
        home.mkdir(parents=True, exist_ok=True)
        git = lambda *a: subprocess.run(["git", "-C", str(home), *a], check=True, capture_output=True)
        git("init", "-q")
        git("sparse-checkout", "set", folder)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", repo, commit)
        git("-c", f"remote.origin.url={repo}", "-c", "remote.origin.promisor=true", "checkout", "-q", "FETCH_HEAD")
        (home / ".done").write_text(commit)
    return home / folder / xml
