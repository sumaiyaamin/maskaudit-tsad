"""Download SMD / PSM into data/raw. URLs are UNVERIFIED until you run this once and commit checksums."""
import argparse, hashlib, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SMD = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
PSM = "https://raw.githubusercontent.com/eBay/RANSynCoders/main/data"
SMD_MACHINES = [f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)] + [f"machine-3-{i}" for i in range(1, 12)]


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", action="append", choices=["smd", "psm"], required=True)
    a = ap.parse_args(); lines = []
    if "smd" in a.dataset:
        for sub in ("train", "test", "test_label"):
            for m in SMD_MACHINES:
                rel = f"ServerMachineDataset/{sub}/{m}.txt"
                lines.append(f"{fetch(f'{SMD}/{sub}/{m}.txt', RAW / rel)}  {rel}")
    if "psm" in a.dataset:
        for f in ("train.csv", "test.csv", "test_label.csv"):
            lines.append(f"{fetch(f'{PSM}/{f}', RAW / 'PSM' / f)}  PSM/{f}")
    (RAW.parent / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files; checksums -> data/CHECKSUMS.sha256 (commit this file)")


if __name__ == "__main__":
    main()
