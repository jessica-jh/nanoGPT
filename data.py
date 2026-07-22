import torch

#############################
# 1. Reading text file (.txt)
#############################
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
chars_size = len(chars)

# print(chars)
# print(f"characters size is {chars_size}")

#############################
# 2. Building encode/decode fucntion
#############################
# we need this stage because we need integers to be used as index of vector in embeddin table.
string_to_int = {char: i for i, char in enumerate(chars)}
int_to_string = {i: char for i, char in enumerate(chars)}

def encode(s: str):
    return [string_to_int[c] for c in s]

def decode(l: list[int]):
    return ''.join([int_to_string[i] for i in l])

test = "hello there"
# print(encode(test))
# print(decode(encode(test)))

# Using character-level tokenization is just for simplification
# In realworld, we use BPE(Byte-Pair Encoding) with tiktoken library

# Here, I'd like to leave some comparsion with character-level and word-level tokenization
# 1) character-level
# - Pros: vocab is tiny, no out-of-vocabulary(OOV) problem (any string can be made of combination of characters)
# - Cons: the sequence is very long, so the model needs much MORE COMPUTATION!

# 2) word-level
# - Pros: the sequence is shorter
# - Cons: TOO many vocabulary, out-of-vocabulary(OOV) problem happends
# (OOV: any word not seen during training has no reprsentation at all.)

#############################
# 3. Data batching 
#############################
# After encoding, we need to transform the encoded list into tensor
# we also need to split the data into training data and validation data

data = torch.tensor(encode(text), dtype=torch.int64)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# We need to extract random numbers which would be the starting point of reading blocks using torch
# Here, block_size means how many tokens will the model read at once to predict the next token.
# batch_size mean how many block will the model read at the same time (parallely)
block_size = 8 
batch_size = 4

def get_batch(split_data):
    # y should be the same size (i.e., block_size) with x but only being shifted by 1
    # e.g., x = [24, 43, 58, 5, 57, 1, 46, 43], y = [43, 58, 5, 57, 1, 46, 43 56]
    index = torch.randint(len(split_data) - block_size, (batch_size,))
    x = torch.stack([split_data[i:i+block_size] for i in index])
    y = torch.stack([split_data[i+1:i+1+block_size] for i in index])
    return x, y
