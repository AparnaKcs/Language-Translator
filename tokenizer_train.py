import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="all_corpus.txt",
    model_prefix="spm",
    vocab_size=32000,
    character_coverage=1.0,
    model_type="bpe",
    user_defined_symbols=["<en>", "<ta>", "<te>", "<ml>", "<hi>"]
)

print("Tokenizer trained.")