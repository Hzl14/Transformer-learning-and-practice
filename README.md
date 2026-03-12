# Transformer Learning and Practice

A minimal Transformer translation example (IWSLT14 De-En) with a Colab runner notebook.

This project is designed for learning: it keeps the model small and the training loop readable.

## Files
- `transformer_full.py`: end-to-end training script
- `colab_transformer.ipynb`: ready-to-run Colab notebook

## Quick start (Colab)
1. Open `colab_transformer.ipynb` in Colab.
2. Enable GPU: Runtime -> Change runtime type -> GPU.
3. Run the cells in order.

## Components and explanation

### 1) Tokenization and vocab
- Word-level tokenization is the fallback (split by spaces).
- Optional BPE via SentencePiece reduces `<unk>` by splitting words into subwords.
- In `transformer_full.py`, BPE is trained on the training set if `sentencepiece` is available.

Key pieces:
- `build_vocab(...)`: builds a word-level vocabulary (with `<pad> <bos> <eos> <unk>`).
- `build_spm_vocab(...)`: builds a vocab from SentencePiece model.
- `encode_sentence(...)`: converts a sentence into token ids.

### 2) Embeddings
- `TokenEmbedding`: word/subword embedding.
- `PositionalEmbedding`: sinusoidal positions, added to token embeddings.
- `TransformerEmbedding`: combines both and applies dropout.

### 3) Attention and FFN
- `MultiHeadAttention`: scaled dot-product attention with multiple heads.
- `PositionwiseFeedForward`: two linear layers with ReLU in between.
- `LayerNorm`: custom layer normalization (same math as standard).

### 4) Encoder / Decoder blocks
Encoder:
- `EncoderLayer`: self-attention -> Add & Norm -> FFN -> Add & Norm

Decoder:
- `DecoderLayer`: masked self-attention -> Add & Norm -> cross-attention -> Add & Norm -> FFN -> Add & Norm

### 5) Full Transformer
- `Transformer` ties encoder and decoder together.
- Creates padding masks and subsequent (causal) masks.
- `greedy_decode(...)` does a simple greedy decoding for demo.

### 6) Training loop
- Loads IWSLT14 De-En data (a small subset by default).
- Builds vocab (or BPE).
- Uses cross-entropy loss with padding ignored.
- Prints average train/val loss per epoch.

## Data
- The dataset is **not** tracked in git.
- In Colab, the notebook downloads IWSLT14 De-En automatically.
- Local training expects data under `data/de-en/` with:
  - `train.de`, `train.en`, `valid.de`, `valid.en`

## Notes
- This is a learning implementation, not optimized for speed or quality.
- For better quality, increase model size and train longer.

## License
For learning and practice.
