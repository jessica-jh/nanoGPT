import torch
import torch.nn as nn
from torch.nn import functional as F
from data import block_size

#############################
# 1. Building a baseline model - Neural Bigram Model
#############################

class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        # nn.Embedding(num_embeddings, embedding_dim)
        # num_embedding: how many rows the table has (row: current token)
        # embedding_dim: how many columsn the table has (column: next token)


    def forward(self, x, targets=None):
        logits = self.token_embedding_table(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)   # 32, 65
            targets = targets.view(B*T)    # 32 
            loss = F.cross_entropy(logits, targets)
            # print(loss)
 
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

#############################
# 2. Self-Attention
#############################
# Attention lets each token decide how much to focus on every other token in the sequence, 
# based on relevance (not just position) and then conbines their information accordingly. 

embedding_dim = 32
head_size = 16  # dimentions of Q, K, V vectors

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, S, _ = x.shape # x: input vector 

        # 1) Q, K, V calculation 
        k = self.key(x)  # (B, S, D)
        q = self.query(x) # (B, S, D)
        v = self.value(x) # (B, S, D)

        # 2) Attention score 
        weight = q @ k.transpose(-2, -1) * (head_size ** -0.5)

        # 3) Masking
        weight = weight.masked_fill(self.tril[:S, :S]==0, float('-inf'))

        # 4) Softmax
        weight = F.softmax(weight, dim=-1)

        # 5) Output 
        out = weight @ v

        return out 

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        
        # Create an empty container to hold the PyTorch layers (Heads)
        self.heads = nn.ModuleList() 
        
        for _ in range(num_heads):
            new_head = Head(head_size)   # Create a new single head
            self.heads.append(new_head)  # Append the created head to the container
            
        # Prepare a final linear layer to mix the concatenated results
        self.proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        # Create an empty list to collect outputs from each head
        head_outputs = []
        
        # Pass the input (x) through each head in our container one by one
        for h in self.heads:
            result = h(x)               
            head_outputs.append(result) 
            
        # Concatenate the stored tensors along the last dimension
        # e.g., [(B, S, 16), (B, S, 16)] -> (B, S, 32)
        out = torch.cat(head_outputs, dim=-1)
        
        # Pass the concatenated tensor through the linear layer to mix the information.
        out = self.proj(out)
        
        return out

#############################
# 3. Feed Forward Network (FFN)
#############################

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd)
        )
    
    def forward(self, x):
        return self.net(x)


#############################
# 4. Transformer Block
#############################

class Block(nn.Module):
    
    def __init__(self, n_embd, n_head):
        super().__init__()

        head_size = n_embd // n_head 
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
    
        return x

#############################
# 5. Final GPT Language Model 
#############################

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        # Token embedding and positional embedding
        self.token_embedding_table = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding_table = nn.Embedding(block_size, embedding_dim)

        self.blocks = nn.Sequential(
            Block(n_embd=embedding_dim, n_head=4),
            Block(n_embd=embedding_dim, n_head=4),
            Block(n_embd=embedding_dim, n_head=4),
            nn.LayerNorm(embedding_dim)
        )

        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    
    def forward(self, idx, targets=None):
        B, S = idx.shape # B: batch_size, S: sequence length 

        # Get token and position embedding
        tok_emb = self.token_embedding_table(idx) # (B, S, D)
        pos_emb = self.position_embedding_table(torch.arange(S, device=idx.device))

        # Add them together (token identity + position info)
        x = tok_emb + pos_emb # (B, S, D)

        # Pass through the deep Transformer blocks
        x = self.blocks(x)

        # Final translation into vocabulary logits
        logits = self.lm_head(x)

        if targets is None:
            loss = None

        else:
            B, S, D = logits.shape 
            logits = logits.view(B * S, D)
            targets = targets.view(B * S)
            loss = F.cross_entropy(logits, targets)

        return logits, loss 

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond) # get the predictions
            logits = logits[:, -1, :] # focus only on the last time step
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
