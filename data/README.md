# Multi30k data

This directory contains the evaluation data for the three language pairs, in the
format the code expects:

```
data/
├── en-de/{train,val,test}.{en,de}
├── en-fr/{train,val,test}.{en,fr}
├── en-cs/{train,val,test}.{en,cs}
└── dataset_card.json
```

Each `.en` file contains one English sentence per line; each target file contains
the aligned translation on the same line. All files are UTF-8 with LF line
endings.

## Provenance

The pairs were built from the public
[Multi30k](https://github.com/multi30k/dataset) release (task 1, raw):

| Pair | Source splits |
|---|---|
| En→De | `train`, `val`, `test_2016_flickr` (1,000 test pairs) |
| En→Fr | `train`, `val`, `test_2017_flickr` (1,071 test pairs) |
| En→Cs | `train`, `val`, `test_2017_flickr` (1,071 test pairs) |

Sentence pairs were verified to be line-aligned; empty pairs were dropped and
no other filtering was applied at this stage (length filtering happens in the
pipeline and is recorded in each run's configuration).

The **training and validation English sentences are identical across the three
pairs**, which is what makes the cross-pair comparison meaningful. The test sets
follow the official release of each pair and therefore contain different
sentences.

## Integrity

`dataset_card.json` records, for every pair and split, the number of pairs, the
average token counts and a truncated SHA-1 of each file. To verify the files:

```bash
python - <<'PY'
import hashlib, json, os

card = json.load(open("data/dataset_card.json", encoding="utf-8"))
for pair, splits in card["pairs"].items():
    tgt = pair.split("-")[1]
    for split, meta in splits.items():
        for side, ext in (("src", "en"), ("tgt", tgt)):
            path = os.path.join("data", pair, f"{split}.{ext}")
            digest = hashlib.sha1(open(path, "rb").read()).hexdigest()[:16]
            expected = meta[f"sha1_{side}"]
            status = "ok" if digest == expected else "MISMATCH"
            print(f"{pair:6s} {split:5s} {ext}: {status}")
PY
```

## Terms

Multi30k is a research dataset built from Flickr30k images and crowd-sourced
captions; the images are **not** included here. The text is redistributed only so
that the reported results can be reproduced without an additional download
step. If you use it, cite:

```
Elliott, Frank, Sima'an & Specia (2016). Multi30k: Multilingual English–German
  Image Descriptions. ACL Workshop on Vision and Language.
Elliott et al. (2017). Findings of the Second Workshop on Storytelling.
```

The dataset is included so that the reported results can be reproduced directly,
without an additional download or preprocessing step.