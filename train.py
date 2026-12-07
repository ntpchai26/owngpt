"""Train the VAMICA character-level GPT from randomly initialized weights."""

import argparse
import random
from pathlib import Path

import torch

from model import CharacterTokenizer, GPTConfig, GPTLanguageModel


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "training.txt"
DEFAULT_OUTPUT = ROOT / "models" / "vamica_gpt.pt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def get_batch(data, batch_size, block_size, device):
    starts = torch.randint(0, data.numel() - block_size, (batch_size,))
    offsets = torch.arange(block_size)
    positions = starts[:, None] + offsets
    inputs = data[positions].to(device)
    targets = data[positions + 1].to(device)
    return inputs, targets


@torch.no_grad()
def estimate_loss(model, train_data, validation_data, batch_size, block_size, device):
    model.eval()
    losses = {}
    for name, data in (("train", train_data), ("validation", validation_data)):
        batches = []
        for _ in range(4):
            inputs, targets = get_batch(data, batch_size, block_size, device)
            _, loss = model(inputs, targets)
            batches.append(loss.item())
        losses[name] = sum(batches) / len(batches)
    model.train()
    return losses


def main():
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1:
        raise SystemExit("--steps and --batch-size must be positive.")
    if not args.data.is_file():
        raise SystemExit(f"Training text not found: {args.data}")

    text = args.data.read_text(encoding="utf-8").strip()
    tokenizer = CharacterTokenizer(text)
    all_tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_at = int(0.9 * all_tokens.numel())
    train_data, validation_data = all_tokens[:split_at], all_tokens[split_at:]
    if min(train_data.numel(), validation_data.numel()) <= args.block_size:
        raise SystemExit(
            f"Training text is too short for block size {args.block_size}; "
            "add more text or choose a smaller --block-size."
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.layers,
        n_head=args.heads,
        n_embd=args.embedding_size,
    )
    model = GPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    interval = max(1, args.steps // 10)
    best_validation_loss = float("inf")
    best_step = 0
    best_model_state = None

    print(f"Training a randomly initialized character-level GPT on {device}.")
    print(f"Training characters: {train_data.numel():,}; vocabulary: {config.vocab_size}")
    print(f"Parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    model.train()
    for step in range(1, args.steps + 1):
        inputs, targets = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % interval == 0 or step == args.steps:
            losses = estimate_loss(
                model,
                train_data,
                validation_data,
                args.batch_size,
                args.block_size,
                device,
            )
            print(
                f"Step {step:>5}/{args.steps} | "
                f"train loss {losses['train']:.3f} | "
                f"validation loss {losses['validation']:.3f}"
            )
            if losses["validation"] < best_validation_loss:
                best_validation_loss = losses["validation"]
                best_step = step
                best_model_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "config": config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": best_model_state,
        "metadata": {
            "training_steps": args.steps,
            "best_step": best_step,
            "best_validation_loss": best_validation_loss,
            "training_characters": int(all_tokens.numel()),
            "device": str(device),
            "seed": args.seed,
        },
    }
    torch.save(checkpoint, args.output)
    print(
        f"Saved best checkpoint from step {best_step} "
        f"(validation loss {best_validation_loss:.3f}) to {args.output}"
    )


if __name__ == "__main__":
    main()
