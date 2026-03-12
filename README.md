# OFT Finetuning for Qwen2.5 --- Mini Project

This repository implements **Orthogonal Finetuning (OFT)**, a
parameter‑efficient finetuning (PEFT) method, on a pretrained
**Qwen2.5‑1.5B** model for **sentiment classification** using the **IMDb
movie review dataset**.

The project demonstrates that **large language models can be adapted to
downstream tasks while training only a very small fraction of
parameters**.

------------------------------------------------------------------------

# 1. Project Overview

Large pretrained models such as **GPT, LLaMA, and Qwen** achieve strong
performance across many tasks. However, fully finetuning these models
requires updating billions of parameters, which leads to:

-   High computational cost
-   Large memory usage
-   Long training time

Parameter‑Efficient Finetuning (PEFT) solves this by updating only a
**small subset of parameters** while keeping the base model frozen.

In this project we apply:

**Orthogonal Finetuning (OFT)**

to adapt **Qwen2.5‑1.5B** to the **IMDb sentiment classification task**.

------------------------------------------------------------------------

# 2. Downstream Task

Dataset: **IMDb Movie Review Dataset**

Task: **Sentiment Classification**

Labels:

-   positive
-   negative

Instead of adding a classification head, the task is formulated as a
**causal language modeling problem**.

Example prompt:

Review: This movie was amazing and emotional.

Sentiment:

Model output:

positive

------------------------------------------------------------------------

# 3. Key Experimental Results

After OFT finetuning:

  Metric               Value
  -------------------- -----------
  Evaluation samples   1000
  Final accuracy       **96.4%**

Despite updating only a very small number of parameters, the model
achieves strong performance.

------------------------------------------------------------------------

# 4. Parameter Efficiency

  Parameter Type         Count
  ---------------------- ------------
  Total parameters       **1.546B**
  Trainable parameters   **2.66M**
  Trainable ratio        **0.17%**

This demonstrates the effectiveness of **parameter‑efficient
finetuning**.

------------------------------------------------------------------------

# 5. Training Loss

Training loss decreases steadily during finetuning, showing stable
learning behaviour.

Place the generated loss curve here:

![Training Loss](loss_curve.png)

------------------------------------------------------------------------

# 6. Method: Orthogonal Finetuning (OFT)

Let

W ∈ R\^(d×d)

be a pretrained weight matrix.

Instead of directly updating W, OFT learns an **orthogonal
transformation matrix R** such that

RᵀR = I

The adapted weight becomes

W' = RW

Where:

  Symbol   Meaning
  -------- -------------------------------------
  W        pretrained weight
  R        learnable orthogonal transformation
  W'       adapted weight

This preserves the geometric structure of the pretrained weights while
allowing adaptation to the new task.

------------------------------------------------------------------------

# 7. Repository Structure

. ├── train.py ├── evaluate.py ├── inference_compare.py ├── plot_loss.py
├── run_train.sh ├── requirements.txt ├── README.md └── src/ ├── data.py
├── eval_utils.py ├── prompts.py └── utils.py

------------------------------------------------------------------------

# 8. Training

Run:

\`\`\`bash bash run_train.sh
