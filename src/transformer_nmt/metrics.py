"""BLEU, two ways: sacreBLEU (modern standard) and the paper's tokenized + compound-split BLEU."""
import re

import sacrebleu


def compound_split_tokenize(lines):
    """13a tokenisation then a-b -> a ##AT##-##AT## b, as in tensor2tensor's get_ende_bleu.sh."""
    tok = sacrebleu.tokenizers.tokenizer_13a.Tokenizer13a()
    return [re.sub(r"(\S)-(\S)", r"\1 ##AT##-##AT## \2", tok(l)) for l in lines]


def sacre_bleu(hyps, refs):
    return sacrebleu.corpus_bleu(hyps, [refs])


def paper_bleu(hyps, refs):
    return sacrebleu.corpus_bleu(compound_split_tokenize(hyps), [compound_split_tokenize(refs)],
                                 tokenize="none")
