# nanoGPT

Character-level GPT I built while following Karpathy's nanoGPT lecture.
Has a bigram baseline and a small transformer.

```bash
pip install -r requirements.txt
python train.py                 # gpt (default)
python train.py --model bigram
python train.py --model compare
python train.py --steps 1000
```

- `data.py` — encode/decode, batch
- `model.py` — BigramLM, GPT
- `train.py` — training

Put `input.txt` in the project root.
