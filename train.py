import argparse
import time
import torch
from data import chars_size, decode, get_batch, train_data
from model import BigramLM, GPTLanguageModel


def train_bigram(steps=1000):
    model = BigramLM(chars_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(steps):
        x, y = get_batch(train_data)

        logits, loss = model(x, y)
        optimizer.zero_grad() # reset all gradients to zero
        loss.backward()       # backpropagation
        optimizer.step()      # updates the parameter

        if step % 100 == 0:
            print(f"step {step}: loss {loss.item()}")

    context = torch.zeros((1,1), dtype=torch.long)
    generated = model.generate(context, max_new_tokens=100)
    print(decode(generated[0].tolist()))
    return model


#############################
# 1. Train and Generate with GPT
#############################

def train_gpt(steps=5000):
    # 1. Instantiate our new GPT model with vocabulary size
    model = GPTLanguageModel(chars_size)

    # 2. Setup the AdamW optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4) 

    print("Training started.")
    for step in range(steps):
        # Sample a batch of data
        x, y = get_batch(train_data)

        # Forward pass
        logits, loss = model(x, y)
        
        # Backward pass & optimization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"step {step}: loss {loss.item():.4f}")

    print("Training finished!\n--- Generated Text ---")

    # 3. Generate new text from scratch!
    # Start with a single newline character (or any token) as a prompt
    context = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(context, max_new_tokens=300)
    print(decode(generated[0].tolist()))
    return model


#############################################
# 2. Comparison: Bigram Baseline vs Full GPT
#############################################

def train_and_evaluate(model_name, model_instance, steps=1000):
    optimizer = torch.optim.AdamW(model_instance.parameters(), lr=3e-4)
    
    print(f"\n================ [{model_name}] Training Started ================")
    start_time = time.time()
    
    model_instance.train()
    for step in range(steps):
        # 똑같은 랜덤 배치를 사용
        x, y = get_batch(train_data)

        logits, loss = model_instance(x, y)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 200 == 0:
            print(f"step {step}/{steps}: loss {loss.item():.4f}")
            
    print(f"[{model_name}] Training Finished! (Time: {time.time() - start_time:.2f}s)")
    
    context = torch.zeros((1, 1), dtype=torch.long)
    generated = model_instance.generate(context, max_new_tokens=200)
    print(f"\n--- [{model_name}] Generated Text ---")
    print(decode(generated[0].tolist()))
    print("=" * 50)


def compare(steps=1000):
    # Bigram Model test
    bigram_model = BigramLM(chars_size)
    train_and_evaluate("Baseline: BigramLM", bigram_model, steps=steps)

    # GPTLanguageModel test
    gpt_model = GPTLanguageModel(chars_size)
    train_and_evaluate("Advanced: GPT (Transformer)", gpt_model, steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train nanoGPT models")
    parser.add_argument(
        "--model",
        choices=["bigram", "gpt", "compare"],
        default="gpt",
        help="which model to train (default: gpt)",
    )
    parser.add_argument("--steps", type=int, default=None, help="training steps")
    args = parser.parse_args()

    if args.model == "bigram":
        train_bigram(steps=args.steps if args.steps is not None else 1000)
    elif args.model == "gpt":
        train_gpt(steps=args.steps if args.steps is not None else 5000)
    else:
        compare(steps=args.steps if args.steps is not None else 1000)
