# GRU-Based Paraphrase Generation using BERT Embeddings

A lightweight paraphrasing system that operates in embedding space using BERT embeddings and a custom bidirectional GRU. Instead of generating text token-by-token, this model transforms sentence embeddings and retrieves semantically similar sentences.

---

## Overview

This project focuses on efficient paraphrase generation using deep learning while avoiding the heavy computational cost of transformer-based generative models.

The system:
- Converts input text into semantic embeddings using BERT
- Learns transformations using a bidirectional GRU
- Retrieves the closest paraphrased sentence via nearest-neighbor search

---

## Key Features

- Custom implementation of Bidirectional GRU from scratch
- Uses precomputed BERT embeddings (768-dim)
- Residual connections for stable learning
- Layer normalization and dropout for regularization
- Lightweight alternative to transformer-based paraphrasing

---

## Dataset

- **Size:** 62,588 sentences
- **Source:** Stack Overflow processed text dataset
- **Embeddings:** Precomputed BERT embeddings stored in CSV format

---

## Model Architecture

### ParaphraseGRU

| Parameter | Value |
|---|---|
| Input | 768-dimensional BERT embeddings |
| Architecture | 4-layer Bidirectional GRU |
| Hidden Size | 512 (per direction) |
| Regularization | Layer Normalization + Dropout (0.3) |
| Output | Fully Connected layer with Residual Connection |

---

## Training Details

| Parameter | Value |
|---|---|
| Loss Function | Mean Squared Error (MSE) |
| Optimizer | AdamW |
| Epochs | 5 |
| Batch Size | 64 |

The model is trained in an autoencoder-like setup, where it learns to reconstruct and slightly transform embeddings.

---

## How It Works
## How It Works

```
Input Sentence
      ↓
BERT Embedding (768-d)
      ↓
Bidirectional GRU
      ↓
Transformed Embedding
      ↓
Nearest Neighbor Search
      ↓
Paraphrased Sentence
```

---

## Inference Pipeline

1. Convert input sentence to BERT embedding
2. Pass embedding through trained GRU model
3. Compare output embedding with dataset embeddings
4. Retrieve closest sentence

---

## Example

```
Input:  "list in python can store multiple datatypes"
Output: "python list supports storing different data types"
```

---

## Project Structure

```
.
├── model.py
├── train.py
├── inference.py
├── data/
│   └── processed_sentences.csv
├── saved_model/
│   └── paraphrase_gru.pth
└── README.md
```

---

## Tech Stack

- Python
- PyTorch
- NumPy
- Pandas
- Transformers (BERT)

---

## Limitations

- Does not generate completely new sentences (retrieval-based)
- Depends on dataset quality
- Uses sequence length = 1 (embedding-level modeling)

---

## Future Improvements

- Replace retrieval with generative decoding
- Use full sequence modeling instead of single-step input
- Integrate contrastive learning for better embedding separation
- Fine-tune BERT instead of using static embeddings

---

## How to Run

```bash
pip install torch transformers pandas numpy

python train.py
python inference.py
```

---

## Author

**Siva Kumar** — [github.com/Siva-K67](https://github.com/Siva-K67)

---

## License

This project is for educational and research purposes.
