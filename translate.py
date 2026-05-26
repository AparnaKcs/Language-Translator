import torch
import sentencepiece as spm
from model import MultilingualTransformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load("spm.model")

# Load model
model = MultilingualTransformer(vocab_size=32000).to(device)
model.load_state_dict(torch.load("multilingual_model.pt", map_location=device))
model.eval()

def translate(text, src_lang, tgt_lang, max_len=50):

    # Add source language token
    input_text = f"<{src_lang}> {text}"

    # Encode
    input_ids = sp.encode(input_text)
    src = torch.tensor([input_ids], dtype=torch.long).to(device)
    # shape = (1, seq_len)

    # Start target with language token
    tgt_ids = [sp.piece_to_id(f"<{tgt_lang}>")]

    for _ in range(max_len):
        tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long).to(device)
        # shape = (1, tgt_len)

        with torch.no_grad():
            output = model(src, tgt_tensor)

        next_token = output[0, -1].argmax().item()

        tgt_ids.append(next_token)

        # Stop if padding token predicted
        if next_token == 0:
            break

    return sp.decode(tgt_ids)

# Test
print(translate("good morning", "en", "ta"))