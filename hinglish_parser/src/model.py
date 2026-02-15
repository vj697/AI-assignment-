import torch
import torch.nn as nn


class HinglishCommandModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        hidden_dim=128,
        num_layers=2,
        num_intents=8,
        num_slots=5
    ):
        super().__init__()

        # Embedding
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        # BiGRU encoder
        self.encoder = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        encoder_out_dim = hidden_dim * 2

        # Heads
        self.intent_head = nn.Linear(encoder_out_dim, num_intents)
        self.slot_head = nn.Linear(encoder_out_dim, num_slots)

    def forward(self, input_ids):

        x = self.embedding(input_ids)
        outputs, hidden = self.encoder(x)

        # Correct pooling using hidden states
        if self.encoder.bidirectional:
            forward_hidden = hidden[-2]
            backward_hidden = hidden[-1]
            pooled = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            pooled = hidden[-1]

        intent_logits = self.intent_head(pooled)
        slot_logits = self.slot_head(pooled)

        return intent_logits, slot_logits

