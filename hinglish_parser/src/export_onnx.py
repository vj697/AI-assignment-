import torch

from tokenizer import CharTokenizer
from model import HinglishCommandModel

DEVICE = "cpu"

MODEL_PATH = "../model.pt"
ONNX_PATH = "../hinglish_parser.onnx"


def main():

    tokenizer = CharTokenizer()

    model = HinglishCommandModel(
        vocab_size=tokenizer.vocab_size
    )

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    dummy_input = torch.randint(0, tokenizer.vocab_size, (1, 50))

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        input_names=["input_ids"],
        output_names=["intent_logits", "slot_logits"],
        dynamic_axes={"input_ids": {0: "batch"}},
        opset_version=18
    )

    print("ONNX model exported to:", ONNX_PATH)


if __name__ == "__main__":
    main()

