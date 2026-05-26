import torch
import torch.nn as nn
import pickle
import sentencepiece as spm
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from model import MultilingualTransformer
from tqdm import tqdm

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load("spm.model")

# Load data
with open("parallel_data.pkl", "rb") as f:
    data = pickle.load(f)

# Language tokens
LANG_TOKENS = {
    "en": "<en>",
    "ta": "<ta>",
    "te": "<te>",
    "ml": "<ml>",
    "hi": "<hi>"
}

# Dataset
class TranslationDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src_lang, src_text, tgt_lang, tgt_text = self.data[idx]

        src = LANG_TOKENS[src_lang] + " " + src_text
        tgt = LANG_TOKENS[tgt_lang] + " " + tgt_text

        src_ids = sp.encode(src)
        tgt_ids = sp.encode(tgt)

        return torch.tensor(src_ids, dtype=torch.long), \
               torch.tensor(tgt_ids, dtype=torch.long)

dataset = TranslationDataset(data)

# Padding function
def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)

    src_batch = pad_sequence(src_batch,
                             batch_first=True,
                             padding_value=0)

    tgt_batch = pad_sequence(tgt_batch,
                             batch_first=True,
                             padding_value=0)

    return src_batch, tgt_batch

loader = DataLoader(dataset,
                    batch_size=16,   # smaller for CPU
                    shuffle=True,
                    collate_fn=collate_fn)

# Initialize model
model = MultilingualTransformer(vocab_size=32000).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.CrossEntropyLoss(ignore_index=0)

# Training
EPOCHS = 6  # reduce for CPU

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for src, tgt in tqdm(loader):
        src = src.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()

        # Teacher forcing
        output = model(src, tgt[:, :-1])

        loss = criterion(
            output.reshape(-1, output.size(-1)),
            tgt[:, 1:].reshape(-1)
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), "multilingual_model.pt")
print("Training complete.")