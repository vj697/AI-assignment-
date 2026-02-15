import string

class CharTokenizer:
    def __init__(self, max_length=50):
        self.max_length = max_length

        # Special tokens
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"

        # Allowed characters
        chars = list(string.ascii_lowercase + string.digits + " ?.,-")

        # Build vocab
        self.char2idx = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1
        }

        for i, ch in enumerate(chars, start=2):
            self.char2idx[ch] = i

        self.idx2char = {v: k for k, v in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)

    def encode(self, text):
        """
        Convert text to list of character IDs
        """
        text = text.lower().strip()
        encoded = []

        for ch in text:
            if ch in self.char2idx:
                encoded.append(self.char2idx[ch])
            else:
                encoded.append(self.char2idx[self.UNK_TOKEN])

        # Padding 
        if len(encoded) < self.max_length:
            encoded += [self.char2idx[self.PAD_TOKEN]] * (self.max_length - len(encoded))
        else:
            encoded = encoded[:self.max_length]

        return encoded

    def decode(self, ids):
        """
        Convert character IDs back to text
        """
        chars = []
        for i in ids:
            if i == self.char2idx[self.PAD_TOKEN]:
                continue
            chars.append(self.idx2char.get(i, ""))
        return "".join(chars)

