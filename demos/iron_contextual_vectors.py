"""
Iron in context: does BERT give one word different vectors in different sentences?

In fold1 train.txt the word Iron/iron gets several labels (B-PER, I-PER, B-MAT
and I-MAT). This script takes a few real sentences for each case and pulls the
vector of that word out of the model two times:
  - static: input embedding of the token, before any layer has run
  - contextual: output of the last layer, after the whole sentence was seen
Then it compares all pairs with cosine similarity.

Run from the repo root:
    python demos/iron_contextual_vectors.py
    python demos/iron_contextual_vectors.py --model <folder of the fine-tuned model>
    python demos/iron_contextual_vectors.py --examples-only    (no torch needed)

Needs torch and transformers. First run downloads bert-base-cased (about 440 MB)
into the Hugging Face cache, unless it is there already from the tutorial.
"""

import argparse
import os
import sys
from pathlib import Path

# no usage pings to the hub, only the model download itself
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    torch = None

TRAIN = Path(__file__).resolve().parent.parent / 'data' / 'raw_not_converted' / 'train.txt'

# spelling matters here because the model is cased
CASES = [('Iron', 'B-PER'), ('Iron', 'I-PER'), ('iron', 'B-MAT'), ('iron', 'I-MAT')]


def read_iob(path):
    """List of sentences, each one a list of (word, label). Blank line ends a sentence."""
    sentences, current = [], []
    for line in path.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if not parts:
            if current:
                sentences.append(current)
            current = []
            continue
        current.append((parts[0], parts[-1]))
    if current:
        sentences.append(current)
    return sentences


def pick_examples(sentences, per_case, max_words=40):
    """First few short sentences for every case. Same sentence is never taken twice."""
    picked, seen = [], set()
    for word, label in CASES:
        count = 0
        for sent in sentences:
            if count == per_case:
                break
            text = ' '.join(w for w, _ in sent)
            if len(sent) > max_words or text in seen:
                continue
            for pos, (w, l) in enumerate(sent):
                if w == word and l == label:
                    count += 1
                    seen.add(text)
                    picked.append({'name': f'{label}#{count}', 'word': word, 'label': label,
                                   'sent': sent, 'pos': pos})
                    break
    return picked


def snippet(sent, pos, width=5):
    words = [w for w, _ in sent]
    left = words[max(0, pos - width):pos]
    right = words[pos + 1:pos + 1 + width]
    return ' '.join(left + [f'[{words[pos]}]'] + right)


def word_vectors(model, tokenizer, example):
    words = [w for w, _ in example['sent']]
    enc = tokenizer(words, is_split_into_words=True, return_tensors='pt')
    with torch.no_grad():
        last = model(**enc).last_hidden_state[0]
    # a word can be split in several pieces, so I take the mean over its pieces
    pieces = [i for i, wid in enumerate(enc.word_ids()) if wid == example['pos']]
    static = model.get_input_embeddings()(enc['input_ids'][0, pieces]).mean(dim=0)
    return static, last[pieces].mean(dim=0)


def cosine_matrix(vectors):
    v = torch.stack(vectors)
    v = v / v.norm(dim=1, keepdim=True)
    return (v @ v.T).tolist()


def print_matrix(title, names, sims):
    print(f'\n{title}')
    print(' ' * 9 + ''.join(f'{n:>9}' for n in names))
    for name, row in zip(names, sims):
        print(f'{name:<9}' + ''.join(f'{s:9.2f}' for s in row))


def group_means(examples, sims):
    """Mean cosine per kind of pair. The middle one is the interesting one."""
    groups = {'same label': [], 'same spelling, other label': [], 'other spelling': []}
    for a in range(len(examples)):
        for b in range(a + 1, len(examples)):
            ea, eb = examples[a], examples[b]
            if ea['label'] == eb['label']:
                key = 'same label'
            elif ea['word'] == eb['word']:
                key = 'same spelling, other label'
            else:
                key = 'other spelling'
            groups[key].append(sims[a][b])
    return {k: sum(v) / len(v) for k, v in groups.items() if v}


def main():
    parser = argparse.ArgumentParser(description='Static vs contextual vectors of Iron/iron')
    parser.add_argument('--model', default='bert-base-cased', help='hub name or local folder')
    parser.add_argument('--data', type=Path, default=TRAIN)
    parser.add_argument('--per-case', type=int, default=2)
    parser.add_argument('--examples-only', action='store_true', help='only print the sentences')
    args = parser.parse_args()

    examples = pick_examples(read_iob(args.data), args.per_case)
    print('Examples (target word in brackets)')
    for ex in examples:
        print(f"  {ex['name']:<9}{snippet(ex['sent'], ex['pos'])}")
    if args.examples_only:
        return
    if torch is None:
        sys.exit('\ntorch and transformers are missing, e.g. pip install torch transformers')

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval()

    static, contextual = zip(*(word_vectors(model, tokenizer, ex) for ex in examples))
    names = [ex['name'] for ex in examples]
    means = {}
    for kind, title, vecs in (('static', 'Static (input embedding)', static),
                              ('contextual', 'Contextual (last layer)', contextual)):
        sims = cosine_matrix(list(vecs))
        print_matrix(f'{title}, cosine similarity', names, sims)
        means[kind] = group_means(examples, sims)

    print(f"\n{'Mean cosine per kind of pair':<30}{'static':>10}{'contextual':>12}")
    for key in means['static']:
        print(f"{key:<30}{means['static'][key]:>10.2f}{means['contextual'][key]:>12.2f}")


if __name__ == '__main__':
    main()
