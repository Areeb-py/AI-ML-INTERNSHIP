"""Download the medical-pills dataset and write the YAML file YOLO needs."""
import urllib.request
import zipfile

import config


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not config.BASE_WEIGHTS.exists():
        print("Downloading", config.WEIGHTS_URL)
        urllib.request.urlretrieve(config.WEIGHTS_URL, config.BASE_WEIGHTS)

    if not config.DATASET_DIR.exists():
        zip_path = config.DATA_DIR / "medical-pills.zip"
        print("Downloading", config.DATA_URL)
        urllib.request.urlretrieve(config.DATA_URL, zip_path)
        # The zip holds images/, labels/ and LICENSE.txt at its top level
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(config.DATASET_DIR)
        zip_path.unlink()

    # YOLO's dataset description: where the images are and what the classes are called.
    # Labels are found automatically: images/train/x.jpg -> labels/train/x.txt
    yaml_text = (
        f"path: {config.DATASET_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(config.CLASS_NAMES))
    )
    config.DATASET_YAML.write_text(yaml_text)

    for split in ("train", "val"):
        images = list((config.DATASET_DIR / "images" / split).glob("*.jpg"))
        labels = list((config.DATASET_DIR / "labels" / split).glob("*.txt"))
        boxes = sum(len(p.read_text().splitlines()) for p in labels)
        print(f"{split:<5}: {len(images)} images, {boxes} labelled pills")

    print("Wrote", config.DATASET_YAML)


if __name__ == "__main__":
    main()
