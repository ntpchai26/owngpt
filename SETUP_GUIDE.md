# VAMICA GPT — Beginner's Setup and Build Guide

This project creates a **small GPT-style language model from scratch**. The model starts with random weights and learns next-character patterns from a text file. It does not use pretrained model weights and does not send prompts to an AI provider.

The project uses PyTorch for tensor operations and automatic differentiation, while the tokenizer, Transformer, training loop, and local chat server are written here. This is a learning-scale model, not a ChatGPT replacement: it has a tiny dataset and model, and its answers may be repetitive or wrong.

## 1. What is included

- A character tokenizer built from the training text
- A decoder-only Transformer with causal self-attention
- A training loop that predicts the next character and updates randomly initialized weights
- A small, original starter dataset
- A local Python web server with an API that runs the trained model
- A responsive browser chat interface

## 2. Prerequisites

- Python 3.11 or newer
- Git, if cloning the project
- An internet connection for the initial PyTorch install
- A modern browser
- Optional: Visual Studio Code

No GPU is required. The model is intentionally small enough for a CPU, although training can take several minutes. A GPU, if available and supported by PyTorch, can make training faster.

## 3. Get the code

Clone the repository or use your own fork:

```bash
git clone https://github.com/ntpchai26/owngpt.git
cd owngpt
```

Alternatively, download the repository ZIP from GitHub and extract it.

## 4. Create an environment and install PyTorch

Use a virtual environment so the project dependencies stay separate from other Python projects.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, open a new Command Prompt and use:

```bat
.venv\Scripts\activate.bat
```

Then continue with the `python -m pip` commands.

### Linux, macOS, or GitHub Codespaces

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that PyTorch is available:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The project requirements select PyTorch's CPU-only package index, which is sufficient for this starter model and avoids downloading GPU libraries. The first dependency installation downloads PyTorch and may take a while. If you have a supported NVIDIA GPU and want CUDA acceleration, use the matching install command from the official [PyTorch selector](https://pytorch.org/get-started/locally/) instead.

## 5. Understand the project files

```text
owngpt/
├── assets/
│   └── vamica-icon.svg       # App icon
├── data/
│   └── training.txt          # Original starter examples used for training
├── models/
│   └── vamica_gpt.pt         # Small trained starter checkpoint
├── tests/
│   └── test_model.py         # Tokenizer, model, and causal-mask tests
├── app.js                    # Browser chat, API calls, and local chat history
├── index.html                # Chat page structure
├── model.py                  # Tokenizer and GPT-style Transformer
├── requirements.txt          # PyTorch dependency
├── server.py                 # Local HTTP server and model inference API
├── styles.css                # Responsive visual design
└── train.py                  # Random initialization and training loop
```

`models/vamica_gpt.pt` is a small example checkpoint included in the repository so the chat can run immediately. Training again replaces this file with a newly trained checkpoint.

## 6. How the GPT model works

1. **Training text:** `data/training.txt` is a sequence of example conversations. You may add original text you have permission to use.
2. **Character tokenizer:** `CharacterTokenizer` maps each character to an integer. The vocabulary is derived from the training text; unseen input characters use an unknown-character ID.
3. **Embeddings:** The model turns token IDs and their positions into vectors.
4. **Causal self-attention:** Queries and keys determine which earlier characters matter. A causal mask prevents the model from looking at future characters.
5. **Transformer blocks:** Attention and a feed-forward network are combined with residual connections and normalization.
6. **Next-character training:** For each text window, the model predicts the next character. Cross-entropy measures prediction error; backpropagation and AdamW adjust the weights.
7. **Generation:** At chat time, the model repeatedly samples a next character, using the characters already generated as context.

All model weights begin randomly. PyTorch supplies tensor operations, gradients, and the optimizer, but this project does not import a pretrained GPT.

## 7. Train your model

Make sure your virtual environment is active, then run from the project directory:

```bash
python train.py
```

The default settings train a small two-block model for 2,000 update steps. The script prints training and validation loss, then saves the checkpoint with the lowest measured validation loss to `models/vamica_gpt.pt`. On a CPU, training may take several minutes.

For a quick pipeline check, use a much smaller run:

```bash
python train.py --steps 5 --batch-size 2 --block-size 32 --layers 1 --heads 2 --embedding-size 16 --output models/smoke.pt
```

This smoke model is not expected to produce useful replies. To use it for an API check, pass its path to the server as shown below.

### Train on your own text

Add text you created or have permission to use to `data/training.txt`, keeping examples in the `User:` / `Assistant:` format where practical. Then train again:

```bash
python train.py
```

You can specify a different text file:

```bash
python train.py --data path/to/your_training.txt
```

Do not include passwords, private messages, or personal data in a training corpus. This tiny model needs many varied examples to learn useful patterns, and more training steps alone cannot make a poor dataset into a capable assistant.

## 8. Run the chat application

The repository includes a small example checkpoint. To start chatting with it immediately, start the server:

```bash
python server.py
```

Open [http://localhost:8000](http://localhost:8000). The page sends prompts to the local Python API, which runs the trained model and returns generated text. Chat history is saved in the current browser's local storage.

To create a new checkpoint from random initialization, run `python train.py` before starting the server. For the smoke checkpoint instead:

```bash
python server.py --checkpoint models/smoke.pt --port 8000
```

Stop the server with **Ctrl+C**. Keep the virtual environment active in the terminal running it.

### GitHub Codespaces

Start the server so Codespaces can forward the port:

```bash
python server.py --host 0.0.0.0 --port 8000
```

Open the **Ports** panel and use **Open in Browser** for port `8000`. Keep the forwarded port private; the demo server does not include user accounts or authentication.

## 9. Run the tests

With the virtual environment active:

```bash
python -m unittest discover -s tests
```

The tests check tokenizer round-tripping, model output shape and loss, token generation, context-size validation, and that future characters do not affect earlier predictions.

## 10. Limitations and next learning steps

The included model is deliberately tiny, character-based, and trained on a small sample corpus. It is useful for studying the mechanics of a GPT-style Transformer, but it does not have broad knowledge or ChatGPT-level reasoning. Training a large general-purpose GPT requires enormous datasets, specialized hardware, distributed training, and extensive evaluation.

Once this version runs, useful next steps are to expand the training text, compare loss, inspect generated samples, learn subword tokenization, and experiment with context length or model size. Larger settings require more memory and training time.
