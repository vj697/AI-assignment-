import json
import torch
from torch.utils.data import Dataset

INTENTS = [
    "get_address",
    "call_customer",
    "mark_delivered",
    "mark_picked_up",
    "report_delay",
    "navigation_help",
    "order_issue",
    "customer_unavailable"
]

SLOT_TYPES = {
    "none": 0,
    "order": 1,
    "time": 2,
    "issue": 3,
    "location": 4
}


class HinglishCommandDataset(Dataset):
    def __init__(self, json_path, tokenizer):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        text = sample["text"]
        intent = sample["intent"]
        slots = sample.get("slots", {})

    
        input_ids = torch.tensor(
            self.tokenizer.encode(text),
            dtype=torch.long
        )

 
        intent_label = torch.tensor(
            INTENTS.index(intent),
            dtype=torch.long
        )

        if len(slots) == 0:
            slot_label = SLOT_TYPES["none"]
        else:
          
            slot_key = list(slots.keys())[0]
            slot_label = SLOT_TYPES.get(slot_key, 0)

        slot_label = torch.tensor(slot_label, dtype=torch.long)

        return input_ids, intent_label, slot_label

