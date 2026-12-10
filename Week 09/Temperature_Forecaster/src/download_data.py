import urllib.request

import config


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if config.TEMPS_CSV.exists():
        print("Temperatures already present:", config.TEMPS_CSV)
        return

    print("Downloading daily minimum temperatures...")
    urllib.request.urlretrieve(config.TEMPS_URL, config.TEMPS_CSV)
    print("Saved:", config.TEMPS_CSV)


if __name__ == "__main__":
    main()
