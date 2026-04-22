import re
from collections import Counter

def merge_vocab(pair, vocab):
    a, b = pair
    merged_vocab = {}
    pattern = re.compile(r'(?<!\S)' + re.escape(a + " " + b) + r'(?!\S)')
    for symbols, freq in vocab.items():
        s = " ".join(symbols)
        s_new = pattern.sub(a + b, s)
        merged_symbols = tuple(s_new.split())
        merged_vocab[merged_symbols] = freq
    return merged_vocab

def bpe(text, vocab_size=500):
    words = re.findall(r"\w+|[^\w\s]", text)
    word_count = Counter(tuple(list(word) + ["</w>"]) for word in words)

    merges = []
    vocab = set(sym for word in word_count for sym in word)

    while len(vocab) < vocab_size:
        pairs = Counter()
        for symbols, freq in word_count.items():
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        if not pairs:
            break
        best_pair, _ = pairs.most_common(1)[0]
        word_count = merge_vocab(best_pair, word_count)
        merges.append(best_pair)
        vocab.add(best_pair[0] + best_pair[1])

    stoi = {tok: i for i, tok in enumerate(vocab)}
    itos = {i: tok for tok, i in stoi.items()}
    return merges, stoi, itos

def merge(symbols, merges):
    symbols = symbols[:]
    for a, b in merges:
        i = 0
        new_symbols = []
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                new_symbols.append(a + b)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        symbols = new_symbols
    return symbols

def encode(text, merges, stoi):
    words = re.findall(r"\w+|[^\w\s]", text)
    ids = []
    for word in words:
        symbols = list(word) + ["</w>"]
        symbols = merge(symbols, merges)
        for s in symbols:
            if s in stoi:
                ids.append(stoi[s])
    return ids

def decode(ids, itos):
    pieces = [itos[i] for i in ids]
    tokens = []
    current = ""

    for p in pieces:
        if p.endswith("</w>"):
            current += p[:-4]
            tokens.append(current)
            current = ""
        else:
            current += p
    if current:
        tokens.append(current)

    out = ""
    for i, tok in enumerate(tokens):
        if i == 0:
            out += tok
            continue
        if re.match(r"[^\w\s]", tok):
            out += tok
        else:
            out += " " + tok

    return out