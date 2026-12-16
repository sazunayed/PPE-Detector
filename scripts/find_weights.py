import argparse
import os

# trained YOLO weights khujte hocche ei khane


def parse_args():
    # weight finder er search options parse kora hocche ekhane
    p = argparse.ArgumentParser(description="Find trained YOLO weights (best.pt)")
    p.add_argument(
        "--search-root",
        default=".",
        help="Directory to search under (default: current directory)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    root = os.path.abspath(args.search_root)
    print(f"[INFO] Searching under: {root}\n")

    found = []
    for dirpath, _, filenames in os.walk(root):
        if "/.git" in dirpath or "/venv/" in dirpath or "/node_modules/" in dirpath:
            continue
        for fname in filenames:
            if fname in ("best.pt", "last.pt"):
                found.append(os.path.join(dirpath, fname))

    if not found:
        print("[NOT FOUND] No best.pt or last.pt files found under this path.")
        print("            This means training either hasn't completed, crashed")
        print("            before saving a checkpoint, or ran from a different")
        print("            working directory. Try: python scripts/train.py")
        return

    print(f"[FOUND] {len(found)} weight file(s):\n")
    for f in sorted(found):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"  {f}  ({size_mb:.1f} MB)")

    print("\nTo use one, copy it and update config.yaml, e.g.:")
    print(f"  cp \"{found[0]}\" models/best.pt")


if __name__ == "__main__":
    main()
