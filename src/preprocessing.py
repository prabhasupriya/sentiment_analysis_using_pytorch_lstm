import torch
from nltk.tokenize import word_tokenize

def tokenize_text(text):
    """Lowercases and tokenizes the input text."""
    return word_tokenize(text.lower())

def encode_text(text, vocab, max_len=200):
    """Converts text to a padded tensor of integer indices."""
    tokens = tokenize_text(text)
    # 1 is the index for <UNK> (Unknown) words
    encoded = [vocab.get(t, 1) for t in tokens]
    
    # Padding or Truncating to uniform length
    if len(encoded) < max_len:
        encoded += [0] * (max_len - len(encoded)) # 0 is <PAD>
    else:
        encoded = encoded[:max_len]
        
    return torch.tensor(encoded)