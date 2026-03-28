# kakugen

Character-level language model trained on Paul Graham's essays.

Implements Karpathy's char-rnn from scratch in PyTorch — a 2-layer LSTM that learns to generate startup wisdom one character at a time.

---

## what it does

Trains on ~400K characters of Paul Graham's writing. Given any seed text, generates essay-like continuations in his style.

```
seed:   "The best startups"
output: "The best startups are the ones that solve a problem you
         have yourself. If you look at the most successful companies,
         almost all of them started that way. [2]"
```

---

## architecture

- 2-layer LSTM, 512 hidden units per layer
- character-level tokenization (no tokenizer, no vocab file)
- dropout 0.5 after each layer
- truncated BPTT, sequence length 100
- ~3.5M parameters

---

## setup

```bash
pip install torch requests beautifulsoup4
python kakugen.py
```

training runs for 20 epochs by default. on an NVIDIA GPU, expect ~3-5 minutes per epoch.

---

## generation

```bash
# after training
python kakugen.py --generate --seed "If you want to start a company"

# control randomness
python kakugen.py --generate --temperature 0.5   # conservative
python kakugen.py --generate --temperature 1.0   # creative
```

---

## temperature

| value | behavior |
|-------|----------|
| 0.3   | repetitive, safe |
| 0.7   | balanced |
| 1.0   | creative, occasional errors |
| 1.2+  | chaotic |

---

## reference

Karpathy, A. (2015). [The Unreasonable Effectiveness of Recurrent Neural Networks](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)
