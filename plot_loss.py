import argparse

import matplotlib.pyplot as plt

from src.utils import load_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    args = parser.parse_args()

    history = load_json(args.history_file)["loss_history"]
    steps = [x["step"] for x in history]
    losses = [x["loss"] for x in history]

    plt.figure(figsize=(7, 4.5))
    plt.plot(steps, losses)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Training loss curve")
    plt.tight_layout()
    plt.savefig(args.output_file, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
