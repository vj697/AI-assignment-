from tokenizer import CharTokenizer
from dataset import HinglishCommandDataset
from model import HinglishCommandModel

import torch

tokenizer = CharTokenizer()
dataset = HinglishCommandDataset("../data/train.json", tokenizer)

x, intent, slot = dataset[0]

model = HinglishCommandModel(vocab_size=tokenizer.vocab_size)

intent_logits, slot_logits = model(x.unsqueeze(0))

print(intent_logits.shape)
print(slot_logits.shape)

