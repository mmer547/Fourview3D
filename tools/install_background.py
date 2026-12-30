"""Install an already downloaded, checksum-verified U²-Net model. No network access."""

import argparse
from pathlib import Path

from fourview.background import MODEL_PATH, validate_model


def install(source, target=MODEL_PATH):
    data = validate_model(source)
    if target.exists():
        validate_model(target)
        return
    with target.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    try:
        install(parser.parse_args().file)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(f"Verified {MODEL_PATH.name}")
