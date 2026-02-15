import torch

from tokenizer import CharTokenizer
from model import HinglishCommandModel
from dataset import INTENTS, SLOT_TYPES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


IDX2SLOT = {v: k for k, v in SLOT_TYPES.items()}


def load_model():
    tokenizer = CharTokenizer()

    model = HinglishCommandModel(
        vocab_size=tokenizer.vocab_size
    )

    model.load_state_dict(torch.load("../model.pt", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    return model, tokenizer


def predict(text):

    model, tokenizer = load_model()

    input_ids = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        intent_logits, slot_logits = model(input_ids)

    intent_idx = intent_logits.argmax(dim=1).item()
    slot_idx = slot_logits.argmax(dim=1).item()

    intent = INTENTS[intent_idx]
    slot_name = IDX2SLOT[slot_idx]

    result = {
        "intent": intent,
        "slots": {}
    }

    if slot_name != "none":
        result["slots"][slot_name] = "predicted"

    return result


if __name__ == "__main__":

    while True:
        text = input("Enter Hinglish command: ")
        output = predict(text)
        print(output)

