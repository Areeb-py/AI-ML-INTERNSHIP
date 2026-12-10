import config  # sets HF_HOME first

from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not (config.SST2_TRAIN_CSV.exists() and config.SST2_TEST_CSV.exists()):
        print("Downloading SST-2...")
        sst2 = load_dataset("stanfordnlp/sst2")
        sst2["train"].to_pandas()[["sentence", "label"]].to_csv(config.SST2_TRAIN_CSV, index=False)
        sst2["validation"].to_pandas()[["sentence", "label"]].to_csv(config.SST2_TEST_CSV, index=False)
    print("SST-2 ready in", config.DATA_DIR)

    # Download the pretrained model and tokenizer once, so training starts immediately
    print("Downloading", config.MODEL_NAME, "...")
    AutoTokenizer.from_pretrained(config.MODEL_NAME)
    AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME, num_labels=2)
    print("Model ready.")


if __name__ == "__main__":
    main()
