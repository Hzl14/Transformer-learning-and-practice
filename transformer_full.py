# Full, minimal Transformer training example (toy translation)
# ASCII-only for portability.

import math
import random
from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Vocab:
    stoi: dict
    itos: list
    pad: int
    bos: int
    eos: int
    unk: int


def build_vocab(sentences, min_freq=1):
    freq = {}
    for s in sentences:
        for tok in s.split():
            freq[tok] = freq.get(tok, 0) + 1
    itos = ["<pad>", "<bos>", "<eos>", "<unk>"]
    for tok, f in sorted(freq.items()):
        if f >= min_freq:
            itos.append(tok)
    stoi = {tok: i for i, tok in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos, pad=0, bos=1, eos=2, unk=3)


def encode_sentence(s, vocab: Vocab, add_bos_eos=True):
    ids = [vocab.stoi.get(tok, vocab.unk) for tok in s.split()]
    if add_bos_eos:
        return [vocab.bos] + ids + [vocab.eos]
    return ids


def build_spm_vocab(sp):
    itos = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    stoi = {tok: i for i, tok in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos, pad=sp.pad_id(), bos=sp.bos_id(), eos=sp.eos_id(), unk=sp.unk_id())


def pad_batch(seqs, pad_idx):
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_idx, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size, d_model):
        super().__init__(vocab_size, d_model, padding_idx=0)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len, device):
        super().__init__()
        self.encoding = torch.zeros(max_len, d_model, device=device)
        self.encoding.requires_grad = False
        pos = torch.arange(0, max_len, device=device).float().unsqueeze(1)
        div = torch.arange(0, d_model, 2, device=device).float()
        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (div / d_model)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (div / d_model)))

    def forward(self, x):
        return self.encoding[: x.size(1), :].unsqueeze(0)


class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, drop_prob, device):
        super().__init__()
        self.tok_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_emb = PositionalEmbedding(d_model, max_len, device)
        self.drop_out = nn.Dropout(p=drop_prob)
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        tok_emb = self.tok_emb(x) * self.scale
        pos_emb = self.pos_emb(x)
        return self.drop_out(tok_emb + pos_emb)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        self.d_k = d_model // n_head
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_combine = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        batch_size, q_len, _ = q.shape
        _, k_len, _ = k.shape

        q = self.w_q(q).view(batch_size, q_len, self.n_head, self.d_k)
        k = self.w_k(k).view(batch_size, k_len, self.n_head, self.d_k)
        v = self.w_v(v).view(batch_size, k_len, self.n_head, self.d_k)

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = self.softmax(scores)
        context = torch.matmul(attn, v)

        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(batch_size, q_len, -1)
        return self.w_combine(context)


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-12):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        out = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * out + self.beta


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, hidden, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        return self.fc2(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, dropout)
        self.norm2 = LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        _x = x
        x = self.attention(x, x, x, mask)
        x = self.dropout1(x)
        x = self.norm1(x + _x)

        _x = x
        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + _x)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, drop_prob):
        super().__init__()
        self.attention1 = MultiHeadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(drop_prob)

        self.cross_attention = MultiHeadAttention(d_model, n_head)
        self.norm2 = LayerNorm(d_model)
        self.dropout2 = nn.Dropout(drop_prob)

        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.norm3 = LayerNorm(d_model)
        self.dropout3 = nn.Dropout(drop_prob)

    def forward(self, dec, enc, t_mask, s_mask):
        _x = dec
        x = self.attention1(dec, dec, dec, t_mask)
        x = self.dropout1(x)
        x = self.norm1(x + _x)

        _x = x
        x = self.cross_attention(x, enc, enc, s_mask)
        x = self.dropout2(x)
        x = self.norm2(x + _x)

        _x = x
        x = self.ffn(x)
        x = self.dropout3(x)
        x = self.norm3(x + _x)
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size, max_len, d_model, ffn_hidden, n_head, n_layers, drop_prob, device):
        super().__init__()
        self.emb = TransformerEmbedding(vocab_size, d_model, max_len, drop_prob, device)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, ffn_hidden, n_head, drop_prob) for _ in range(n_layers)
        ])

    def forward(self, x, s_mask):
        x = self.emb(x)
        for layer in self.layers:
            x = layer(x, s_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size, max_len, d_model, ffn_hidden, n_head, n_layers, drop_prob, device):
        super().__init__()
        self.emb = TransformerEmbedding(vocab_size, d_model, max_len, drop_prob, device)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, ffn_hidden, n_head, drop_prob) for _ in range(n_layers)
        ])
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, dec, enc, t_mask, s_mask):
        x = self.emb(dec)
        for layer in self.layers:
            x = layer(x, enc, t_mask, s_mask)
        return self.fc_out(x)


class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, max_len, d_model=128, ffn_hidden=256, n_head=4, n_layers=2, drop_prob=0.1, device="cpu"):
        super().__init__()
        self.src_pad = src_vocab.pad
        self.tgt_pad = tgt_vocab.pad
        self.encoder = Encoder(len(src_vocab.itos), max_len, d_model, ffn_hidden, n_head, n_layers, drop_prob, device)
        self.decoder = Decoder(len(tgt_vocab.itos), max_len, d_model, ffn_hidden, n_head, n_layers, drop_prob, device)
        self.device = device

    def make_pad_mask(self, seq, pad_idx):
        return (seq != pad_idx).unsqueeze(1).unsqueeze(2)

    def make_subsequent_mask(self, size):
        # OPT: use bool mask to avoid CUDA bitwise_and dtype errors
        return torch.tril(torch.ones((size, size), device=self.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)

    def forward(self, src, tgt_in):
        s_mask = self.make_pad_mask(src, self.src_pad)
        t_mask = self.make_pad_mask(tgt_in, self.tgt_pad) & self.make_subsequent_mask(tgt_in.size(1))
        enc = self.encoder(src, s_mask)
        out = self.decoder(tgt_in, enc, t_mask, s_mask)
        return out

    @torch.no_grad()
    def greedy_decode(self, src, max_len, bos_idx, eos_idx):
        self.eval()
        s_mask = self.make_pad_mask(src, self.src_pad)
        enc = self.encoder(src, s_mask)
        ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
        for _ in range(max_len):
            t_mask = self.make_pad_mask(ys, self.tgt_pad) & self.make_subsequent_mask(ys.size(1))
            out = self.decoder(ys, enc, t_mask, s_mask)
            next_token = out[:, -1, :].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_token], dim=1)
            if (next_token == eos_idx).all():
                break
        return ys


def read_parallel(src_path, tgt_path, max_lines=None, max_len=100):
    pairs = []
    with open(src_path, "r", encoding="utf-8") as f_src, open(tgt_path, "r", encoding="utf-8") as f_tgt:
        for i, (s, t) in enumerate(zip(f_src, f_tgt)):
            if max_lines is not None and i >= max_lines:
                break
            s = s.strip()
            t = t.strip()
            if not s or not t:
                continue
            if len(s.split()) > max_len or len(t.split()) > max_len:
                continue
            pairs.append((s, t))
    return pairs


def make_batches(pairs, src_vocab, tgt_vocab, batch_size=64, shuffle=True):
    if shuffle:
        random.shuffle(pairs)
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        src = [encode_sentence(s, src_vocab, True) for s, _ in batch]
        tgt = [encode_sentence(t, tgt_vocab, True) for _, t in batch]
        src = pad_batch(src, src_vocab.pad)
        tgt = pad_batch(tgt, tgt_vocab.pad)
        yield src, tgt


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path("data") / "de-en"
    train_src = data_dir / "train.de"
    train_tgt = data_dir / "train.en"
    valid_src = data_dir / "valid.de"
    valid_tgt = data_dir / "valid.en"

    # Small-scale training subset for learning
    max_train_lines = 20000
    max_valid_lines = 2000
    max_len = 100

    train_pairs = read_parallel(train_src, train_tgt, max_lines=max_train_lines, max_len=max_len)
    valid_pairs = read_parallel(valid_src, valid_tgt, max_lines=max_valid_lines, max_len=max_len)

    # OPT: try BPE (SentencePiece) to reduce <unk>
    use_spm = False
    sp = None
    try:
        import sentencepiece as spm
        use_spm = True
    except Exception:
        use_spm = False

    if use_spm:
        # OPT: train/load a small BPE model from the training data
        spm_prefix = str(data_dir / "spm_bpe")
        spm_model = spm_prefix + ".model"
        if not Path(spm_model).exists():
            spm_input = data_dir / "spm_input.txt"
            with open(spm_input, "w", encoding="utf-8") as f:
                for s, t in train_pairs:
                    f.write(s + "\n")
                    f.write(t + "\n")
            spm.SentencePieceTrainer.Train(
                input=str(spm_input),
                model_prefix=spm_prefix,
                vocab_size=8000,
                model_type="bpe",
                character_coverage=1.0,
                pad_id=0,
                bos_id=1,
                eos_id=2,
                unk_id=3,
            )
        sp = spm.SentencePieceProcessor()
        sp.Load(spm_model)
        src_vocab = build_spm_vocab(sp)
        tgt_vocab = build_spm_vocab(sp)

        def encode_sentence_spm(s, vocab, add_bos_eos=True):
            ids = sp.EncodeAsIds(s)
            if add_bos_eos:
                return [vocab.bos] + ids + [vocab.eos]
            return ids

        global encode_sentence
        encode_sentence = encode_sentence_spm
    else:
        src_sentences = [s for s, _ in train_pairs]
        tgt_sentences = [t for _, t in train_pairs]
        src_vocab = build_vocab(src_sentences, min_freq=2)
        tgt_vocab = build_vocab(tgt_sentences, min_freq=2)
        print("sentencepiece not found, using word-level vocab with <unk>.")

    # OPT: larger max_len to avoid position-encoding length mismatch
    model = Transformer(src_vocab, tgt_vocab, max_len=256, d_model=128, ffn_hidden=256, n_head=4, n_layers=2, drop_prob=0.1, device=device)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad)

    for epoch in range(1, 11):
        model.train()
        total_loss = 0.0
        num_batches = 0
        for src, tgt in make_batches(train_pairs, src_vocab, tgt_vocab, batch_size=64, shuffle=True):
            src = src.to(device)
            tgt = tgt.to(device)
            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            val_batches = 0
            for src, tgt in make_batches(valid_pairs, src_vocab, tgt_vocab, batch_size=64, shuffle=False):
                src = src.to(device)
                tgt = tgt.to(device)
                tgt_in = tgt[:, :-1]
                tgt_out = tgt[:, 1:]
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                val_loss += loss.item()
                val_batches += 1

        # OPT: report both summed loss and average loss
        avg_train = total_loss / max(1, num_batches)
        avg_val = val_loss / max(1, val_batches)
        print(f"epoch {epoch} train_loss {total_loss:.4f} (avg {avg_train:.4f}) avg_val {avg_val:.4f} (avg {avg_val:.4f})")

    # Quick greedy decode demo
    model.eval()
    test_src = "ich mag aepfel"
    src_ids = pad_batch([encode_sentence(test_src, src_vocab, True)], src_vocab.pad).to(device)
    out_ids = model.greedy_decode(src_ids, max_len=10, bos_idx=tgt_vocab.bos, eos_idx=tgt_vocab.eos)
    out_tokens = [tgt_vocab.itos[i] for i in out_ids[0].tolist()]
    print("src:", test_src)
    print("pred:", " ".join(out_tokens))


if __name__ == "__main__":
    main()
