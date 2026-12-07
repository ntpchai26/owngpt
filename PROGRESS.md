# VAMICA GPT — Development Tracker

## Project goal

Build a GPT-style language model from scratch for the VAMICA AI project. This means the model architecture and weights are created and trained in this repository from random initialization; no pretrained model or hosted AI API is used.

The current target is deliberately small: a character-level decoder-only Transformer that can be trained on a CPU for learning. It is not comparable to ChatGPT and will not produce reliably correct general-purpose answers.

## Implemented

- [x] Added a causal self-attention Transformer, learned token/position embeddings, feed-forward blocks, and next-character generation in [model.py](./model.py).
- [x] Added a character tokenizer that builds its vocabulary from the training text.
- [x] Added a training loop with random initialization, next-character loss, AdamW optimization, validation-loss reporting, and checkpoint saving in [train.py](./train.py).
- [x] Added an original starter dataset in [data/training.txt](./data/training.txt).
- [x] Included the trained starter checkpoint in `models/vamica_gpt.pt`.
- [x] Added a Python HTTP server and chat API in [server.py](./server.py).
- [x] Replaced the scripted learning companion with a chat interface for the locally trained model in [index.html](./index.html) and [app.js](./app.js).
- [x] Added project setup instructions and a starter model test suite.
- [x] Installed CPU-only PyTorch in `.venv`; all six model tests pass.
- [x] Trained and saved a 2,000-step run's best-validation checkpoint (selected at step 1,800).
- [x] Started the app and verified the status and chat API endpoints.

## In progress

- [ ] Improve the training corpus and evaluate generated answers; the current model output is still rough.
- [ ] Verify the interface visually in a browser and on Android.
- [ ] Replace or extend the starter corpus with text chosen and permitted by the project owner.

## Known limitations

- The included dataset is small and narrowly focused. A model trained on it will imitate text patterns, not acquire broad intelligence.
- The starter corpus has only 5,550 characters. The current model still generates heavily garbled text and is a training demo, not a useful general assistant.
- A prior 5,000-step experiment overfit (training loss 0.281, validation loss 3.151); the current script saves its best validation checkpoint instead.
- The tokenizer treats each character as a token, which is simple to understand but inefficient.
- The default model has about 112,000 parameters and CPU training takes several minutes.
- No benchmark, safety evaluation, or external browser/device test has been completed yet.
- Training and model generation require PyTorch; the browser interface alone cannot generate text.

## Exact next steps

1. Add more varied, original, permission-cleared training examples to reduce overfitting.
2. Train again and compare validation loss and several generated replies; the training script keeps the checkpoint with the best measured validation loss.
3. Open the running app at `http://localhost:8000` and verify the interface and mobile layout in a real browser.
4. Run `python -m unittest discover -s tests` after any model changes.
5. Once replies are useful on held-out examples, consider subword tokenization, a larger corpus, and appropriate training hardware.

## Roadmap

| Area | Status |
|---|---|
| Small GPT architecture and random initialization | Implemented and unit-tested |
| Tokenization and training | Trained 2,000 steps; best checkpoint selected at step 1,800 |
| Local chat application | Running at localhost:8000; API checked; generated text needs improvement |
| Larger and more capable model | Not started; needs substantially more data and compute |
| Deployment or hosted inference | Not started |
| Android application | Not started |
