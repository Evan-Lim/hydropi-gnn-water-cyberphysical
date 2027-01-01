"""Download public BATADAL (C-Town) and BattLeDIM (L-Town) benchmark datasets."""

from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BATADAL_DIR = ROOT / "data" / "batadal"
BATTLEDIM_DIR = ROOT / "data" / "battledim"

BATADAL_BASE = "https://raw.githubusercontent.com/scy-phy/www.batadal.net/master/data"
BATADAL_FILES = [
    "BATADAL_dataset03.csv",
    "BATADAL_dataset04.csv",
    "BATADAL_test_dataset.zip",
    "CTOWN.INP",
]

BATTLEDIM_BASE = "https://zenodo.org/api/records/4017659/files"
BATTLEDIM_FILES = [
    "L-TOWN.inp",
    "2018_SCADA_Pressures.csv",
    "2018_SCADA_Flows.csv",
    "2018_SCADA_Levels.csv",
    "2018_Leakages.csv",
    "2019_SCADA_Pressures.csv",
    "2019_SCADA_Flows.csv",
    "2019_SCADA_Levels.csv",
    "2019_Leakages.csv",
    "2018_Fixed_Leakages_Report.txt",
    "dataset_configuration.yaml",
]


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Skipping existing file {dest.name}")
        return
    print(f"Downloading {dest.name}...")
    urllib.request.urlretrieve(url, dest)
    print(f"Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    for fname in BATADAL_FILES:
        fetch(f"{BATADAL_BASE}/{fname}", BATADAL_DIR / fname)
    test_zip = BATADAL_DIR / "BATADAL_test_dataset.zip"
    if test_zip.exists() and not (BATADAL_DIR / "BATADAL_test_dataset.csv").exists():
        with zipfile.ZipFile(test_zip) as zf:
            zf.extractall(BATADAL_DIR)
    for fname in BATTLEDIM_FILES:
        fetch(f"{BATTLEDIM_BASE}/{fname}/content", BATTLEDIM_DIR / fname)
    print("All benchmark datasets downloaded successfully.")


if __name__ == "__main__":
    main()
