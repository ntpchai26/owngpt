# VAMICA GPT

VAMICA GPT is a tiny character-level GPT-style language model trained from random initialization on text in `data/training.txt`. It uses PyTorch for tensor math and automatic differentiation; the tokenizer, decoder-only transformer architecture, training loop, and chat inference are implemented in this project. It does not load pretrained weights or call a hosted AI API.

This is an educational experiment, not a ChatGPT-scale assistant. Its sample dataset and model are intentionally small, so generated text may be repetitive or incorrect.

## Run

Use Python 3.11+ and follow [SETUP_GUIDE.md](./SETUP_GUIDE.md) to create a virtual environment and install PyTorch. The repository includes a tiny example checkpoint:

```bash
python server.py
```

Open [http://localhost:8000](http://localhost:8000) after the server starts. To train your own weights from the text in `data/training.txt` (or your own dataset), run `python train.py`; this replaces `models/vamica_gpt.pt`.

Add original text you have permission to use to `data/training.txt`, then train again. See [PROGRESS.md](./PROGRESS.md) for what is implemented and what remains.
