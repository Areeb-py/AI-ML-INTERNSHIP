import config  # sets HF_HOME before 'datasets' is imported

from datasets import load_dataset


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if config.SST2_TRAIN_CSV.exists() and config.SST2_TEST_CSV.exists():
        print("SST-2 already present.")
        return

    print("Downloading SST-2 from Hugging Face...")
    sst2 = load_dataset("stanfordnlp/sst2")

    # The official test split has no labels, so the validation split is our test set
    sst2["train"].to_pandas()[["sentence", "label"]].to_csv(config.SST2_TRAIN_CSV, index=False)
    sst2["validation"].to_pandas()[["sentence", "label"]].to_csv(config.SST2_TEST_CSV, index=False)

    print("Train sentences:", len(sst2["train"]))
    print("Test sentences: ", len(sst2["validation"]))


if __name__ == "__main__":
    main()
