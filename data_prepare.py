from datasets import load_dataset
import pickle

languages = ["en-ta", "en-te", "en-ml", "en-hi"]

TOTAL_SAMPLES = 50000
SAMPLES_PER_PAIR = TOTAL_SAMPLES // len(languages)

all_sentences = []
parallel_data = []

for pair in languages:
    print(f"Loading {pair} dataset...")

    dataset = load_dataset("opus100", pair)

    src_lang, tgt_lang = pair.split("-")

    # Take only required number per pair
    subset = dataset["train"].select(range(SAMPLES_PER_PAIR))

    for example in subset:
        src = example["translation"][src_lang]
        tgt = example["translation"][tgt_lang]

        parallel_data.append((src_lang, src, tgt_lang, tgt))

        all_sentences.append(src)
        all_sentences.append(tgt)

    print(f"{pair} → Loaded {SAMPLES_PER_PAIR} samples")

# Save tokenizer corpus
with open("all_corpus.txt", "w", encoding="utf-8") as f:
    for sentence in all_sentences:
        f.write(sentence + "\n")

# Save parallel training data
with open("parallel_data.pkl", "wb") as f:
    pickle.dump(parallel_data, f)

print("Data preparation complete.")
print("Total training pairs:", len(parallel_data))
 