import torch
import torch.nn as nn

class MultilingualTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=384):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True   # IMPORTANT
        )

        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        src_emb = self.embedding(src)
        tgt_emb = self.embedding(tgt)

        output = self.transformer(src_emb, tgt_emb)
        return self.fc_out(output)