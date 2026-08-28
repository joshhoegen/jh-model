from pathlib import Path
import csv
import subprocess

SOURCE = Path("data/raw/pop-art")
CURATION_DIR = Path("data/curation")
MANIFEST = CURATION_DIR / "pop_art_v1.csv"

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

CURATION_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(
    path for path in SOURCE.rglob("*")
    if path.is_file() and path.suffix.lower() in VALID_SUFFIXES
)

decisions = {}

if MANIFEST.exists():
    with MANIFEST.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            decisions[row["path"]] = row["decision"]

def save_manifest():
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "decision"])
        writer.writeheader()
        for path_str in sorted(decisions):
            writer.writerow({
                "path": path_str,
                "decision": decisions[path_str],
            })

print(f"total images found: {len(files)}")
print(f"existing decisions: {len(decisions)}")

for index, path in enumerate(files, start=1):
    path_str = str(path)

    if path_str in decisions:
        continue

    print("\n" + "=" * 80)
    print(f"[{index}/{len(files)}]")
    print(path_str)

    # Open image in macOS Quick Look. Close the preview window to continue.
    subprocess.run(
        ["qlmanage", "-p", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    while True:
        choice = input("Decision? [k]eep / [r]eview / [d]rop / [s]kip / [q]uit: ").strip().lower()

        if choice == "k":
            decisions[path_str] = "keep"
            save_manifest()
            break
        elif choice == "r":
            decisions[path_str] = "review"
            save_manifest()
            break
        elif choice == "d":
            decisions[path_str] = "drop"
            save_manifest()
            break
        elif choice == "s":
            break
        elif choice == "q":
            save_manifest()
            print("\nSaved progress.")
            raise SystemExit
        else:
            print("Please enter k, r, d, s, or q.")

save_manifest()

keep_count = sum(1 for v in decisions.values() if v == "keep")
review_count = sum(1 for v in decisions.values() if v == "review")
drop_count = sum(1 for v in decisions.values() if v == "drop")

print("\nDone.")
print(f"keep:   {keep_count}")
print(f"review: {review_count}")
print(f"drop:   {drop_count}")
print(f"manifest: {MANIFEST}")