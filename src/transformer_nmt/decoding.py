"""Batched beam search with the GNMT length penalty (paper sec. 6.1: beam 4, alpha 0.6, max len = src + 50)."""
import torch

from transformer_nmt.model import BOS, EOS, PAD


@torch.no_grad()
def beam_search(model, src, beam=4, alpha=0.6, max_extra=50):
    """Batched beam search. src: (B, S) incl. </s> and padding. Returns list of token lists."""
    device = src.device
    B = src.size(0)
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)                         # encoder runs once
    src_lens = (src != PAD).sum(1)
    max_len = (src_lens + max_extra).tolist()

    memory = memory.repeat_interleave(beam, 0)                   # (B*K, S, d)
    src_mask = src_mask.repeat_interleave(beam, 0)
    ys = torch.full((B * beam, 1), BOS, dtype=torch.long, device=device)
    scores = torch.zeros(B, beam, device=device)
    scores[:, 1:] = float("-inf")                                # all beams start identical
    finished = [[] for _ in range(B)]                            # (normalised score, tokens)
    done = [False] * B
    lp = lambda n: ((5 + n) / 6) ** alpha                       # GNMT length penalty

    for t in range(1, max(max_len) + 1):
        logits = model.decode(ys, memory, src_mask)[:, -1]       # outer loop: one word per pass
        logp = logits.float().log_softmax(-1)                    # (B*K, V)
        V = logp.size(-1)
        cand = (scores.view(-1, 1) + logp).view(B, beam * V)
        top_s, top_i = cand.topk(2 * beam, dim=1)
        top_s, top_i = top_s.tolist(), top_i.tolist()

        new_rows, new_tok, new_scores = [], [], []
        for b in range(B):
            kept = []
            if not done[b]:
                for s, i in zip(top_s[b], top_i[b]):
                    k, tok = divmod(i, V)
                    if s == float("-inf"):
                        break
                    if tok == EOS or t >= max_len[b]:
                        seq = ys[b * beam + k, 1:].tolist() + ([] if tok == EOS else [tok])
                        finished[b].append((s / lp(len(seq) + 1), seq))
                    else:
                        kept.append((b * beam + k, tok, s))
                    if len(kept) == beam:
                        break
                if len(finished[b]) >= beam or t >= max_len[b] or not kept:
                    done[b] = True
            if done[b]:                                          # keep shapes; dead rows are ignored
                kept = [(b * beam, PAD, float("-inf"))] * beam
            kept += [kept[-1][:2] + (float("-inf"),)] * (beam - len(kept))
            for r, tok, s in kept:
                new_rows.append(r)
                new_tok.append(tok)
                new_scores.append(s)
        if all(done):
            break
        rows = torch.tensor(new_rows, device=device)
        ys = torch.cat([ys[rows], torch.tensor(new_tok, device=device).unsqueeze(1)], 1)
        scores = torch.tensor(new_scores, device=device).view(B, beam)

    return [max(f)[1] if f else [] for f in finished]
