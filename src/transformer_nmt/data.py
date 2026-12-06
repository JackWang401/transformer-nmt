"""Binarised parallel data + token-based batching ("batched together by approximate sequence length",
paper sec. 5.1)."""
import numpy as np
import torch

from transformer_nmt.model import PAD, BOS, EOS


class Mono:
    def __init__(self, prefix):
        self.data = np.fromfile(prefix + ".bin", dtype=np.uint16)
        self.off = np.load(prefix + ".idx.npy")
        self.lens = np.diff(self.off)

    def __len__(self):
        return len(self.lens)

    def __getitem__(self, i):
        return self.data[self.off[i]:self.off[i + 1]].astype(np.int64)


class ParallelData:
    """src = x + </s>;  tgt_in = <s> + y;  tgt_out = y + </s>."""

    def __init__(self, data_dir, split, src="en", tgt="de", max_len=256):
        self.src = Mono(f"{data_dir}/{split}.{src}")
        self.tgt = Mono(f"{data_dir}/{split}.{tgt}")
        assert len(self.src) == len(self.tgt)
        keep = (self.src.lens + 1 <= max_len) & (self.tgt.lens + 1 <= max_len) & \
               (self.src.lens > 0) & (self.tgt.lens > 0)
        self.ids = np.nonzero(keep)[0]
        self.src_len = self.src.lens[self.ids] + 1
        self.tgt_len = self.tgt.lens[self.ids] + 1

    def __len__(self):
        return len(self.ids)

    def batches(self, max_tokens, shuffle=True, seed=0, pad_multiple=8):
        """Lists of indices whose PADDED size max(S,T)_max * n stays <= max_tokens."""
        rng = np.random.default_rng(seed)
        n = len(self.ids)
        noise = rng.random(n) if shuffle else np.zeros(n)
        order = np.lexsort((noise, self.src_len, self.tgt_len))   # sort by tgt, then src length
        out, cur, cur_max = [], [], 0
        rnd = lambda x: (x + pad_multiple - 1) // pad_multiple * pad_multiple
        for i in order:
            L = rnd(max(self.src_len[i], self.tgt_len[i]))
            new_max = max(cur_max, L)
            if cur and new_max * (len(cur) + 1) > max_tokens:
                out.append(cur)
                cur, new_max = [], L
            cur.append(i)
            cur_max = new_max
        if cur:
            out.append(cur)
        if shuffle:
            rng.shuffle(out)
        return out

    def collate(self, idx, pad_multiple=8):
        srcs = [np.append(self.src[self.ids[i]], EOS) for i in idx]
        tgts = [self.tgt[self.ids[i]] for i in idx]
        rnd = lambda x: (x + pad_multiple - 1) // pad_multiple * pad_multiple
        S = rnd(max(len(s) for s in srcs))
        T = rnd(max(len(t) for t in tgts) + 1)
        src = torch.full((len(idx), S), PAD, dtype=torch.long)
        tgt_in = torch.full((len(idx), T), PAD, dtype=torch.long)
        tgt_out = torch.full((len(idx), T), PAD, dtype=torch.long)
        for b, (s, t) in enumerate(zip(srcs, tgts)):
            src[b, :len(s)] = torch.from_numpy(s)
            tgt_in[b, 0] = BOS
            tgt_in[b, 1:len(t) + 1] = torch.from_numpy(t)
            tgt_out[b, :len(t)] = torch.from_numpy(t)
            tgt_out[b, len(t)] = EOS
        return src, tgt_in, tgt_out
