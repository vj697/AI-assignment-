import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from tokenizer import CharTokenizer
from dataset import HinglishCommandDataset
from model import HinglishCommandModel


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_epoch(model, loader, optimizer, intent_loss_fn, slot_loss_fn):
    model.train()

    total_loss = 0

    for input_ids, intent_labels, slot_labels in tqdm(loader):
        input_ids = input_ids.to(DEVICE)
        intent_labels = intent_labels.to(DEVICE)
        slot_labels = slot_labels.to(DEVICE)

        optimizer.zero_grad()

        intent_logits, slot_logits = model(input_ids)

        loss_intent = intent_loss_fn(intent_logits, intent_labels)
        loss_slot = slot_loss_fn(slot_logits, slot_labels)

        loss = loss_intent + loss_slot
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()

    intent_correct = 0
    slot_correct = 0
    total = 0

    with torch.no_grad():
        for input_ids, intent_labels, slot_labels in loader:
            input_ids = input_ids.to(DEVICE)
            intent_labels = intent_labels.to(DEVICE)
            slot_labels = slot_labels.to(DEVICE)

            intent_logits, slot_logits = model(input_ids)

            intent_preds = intent_logits.argmax(dim=1)
            slot_preds = slot_logits.argmax(dim=1)

            intent_correct += (intent_preds == intent_labels).sum().item()
            slot_correct += (slot_preds == slot_labels).sum().item()

            total += intent_labels.size(0)

    return intent_correct / total, slot_correct / total


def main():

    tokenizer = CharTokenizer()

    train_dataset = HinglishCommandDataset("../data/train.json", tokenizer)
    val_dataset = HinglishCommandDataset("../data/val.json", tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = HinglishCommandModel(
        vocab_size=tokenizer.vocab_size
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    intent_loss_fn = nn.CrossEntropyLoss()
    slot_loss_fn = nn.CrossEntropyLoss()

    epochs = 20

    for epoch in range(epochs):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            intent_loss_fn,
            slot_loss_fn
        )

        intent_acc, slot_acc = evaluate(model, val_loader)

        print(
            f"Epoch {epoch+1} | "
            f"Loss: {train_loss:.4f} | "
            f"Intent Acc: {intent_acc:.4f} | "
            f"Slot Acc: {slot_acc:.4f}"
        )

    torch.save(model.state_dict(), "../model.pt")
    print("Model saved to model.pt")


if __name__ == "__main__":
    main()

