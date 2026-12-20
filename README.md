# disaster-tweets

Is this tweet about a real disaster or not? A small text classifier for the Kaggle [NLP with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) competition, built from scratch in PyTorch. No pretrained embeddings, no transformers. Just a bag of words, then a tiny neural net, and an honest look at whether the neural net actually helps.

**Kaggle public leaderboard: 0.79650 F1.**

Everything is in one notebook, `disaster_tweets.ipynb`, top to bottom.

## the data

7,613 labeled training tweets and 3,263 test tweets. Each has an `id`, `keyword`, `location`, `text`, and (for train) a `target` of 1 = disaster, 0 = not.

Four decisions after looking at it:

- **drop `location`.** 33% missing, and the rest is junk free text: 3,341 different strings out of 5,080 (`Blogland`, `Loading...`, `????`). The disaster rate is about the same with it (0.432) or without it (0.424), so it carries no signal.
- **keep `keyword`, glue it to the front of the text.** Only 0.8% missing and very predictive: `aftershock` is 0% disasters, `derailment`, `wreckage` and `debris` are 100%.
- **clean the text lightly.** Unescape HTML, lowercase, URLs become `url`, `@mentions` become `user`, `#` is dropped but the hashtag word stays, punctuation and emoji go.
- **dedupe the training set.** Some identical tweets have different labels. Majority vote wins, exact ties are dropped. 7,613 → 6,893 rows. Test rows are never dropped.

Then a seeded 90/10 split: 6,203 train, 690 validation. The vocabulary comes from the train split only, keeping words seen at least twice, plus a pad and an unknown token: 5,804 tokens. 12% of the words in validation are unknown. Tweets are padded or cut to 36 words.

## the models

Same split, same vocabulary, val F1 for each:

| model | what it is | val F1 |
|---|---|---|
| logistic regression, by hand | bag-of-words counts, gradient descent written out, L2 1e-5 | 0.754 |
| logistic regression, sklearn | same features, as a sanity check | 0.766 |
| neural net, raw tensors | embeddings → mean → MLP, manual SGD, no regularization | overfits (see below) |
| neural net, `nn.Module` | same idea + dropout 0.45 + AdamW, 3 seeds | 0.742–0.755 |

A few things worth knowing:

- **the raw-tensor net overfits.** Val loss bottoms out at 0.628 around epoch 10 and then climbs to 0.664 while train loss keeps falling to 0.34. Adding dropout and weight decay (the `nn.Module` version) fixes that.
- **picking the epoch.** All three seeds (42, 0, 1) hit their lowest val loss at epoch 3 (0.457–0.466). F1 keeps wobbling a little after that (0.754–0.766 at epochs 6 and 8), but val loss is rising, so I stopped at 4 epochs.
- **L2 doesn't help the logistic regression.** I swept λ from 1e-5 to 0.1. Small values change nothing (F1 identical to no penalty), bigger values only hurt. Starting from zero weights and stopping after a fixed number of steps already regularizes it.
- **dropping rare words doesn't help either.** Keeping only words seen twice shrinks the vocabulary from about 13.8k to 5.8k with no gain in F1.

## the final model

```
token ids (B, 36)
  -> Embedding(vocab, 32, padding_idx=0)     # init N(0, 0.25^2), pad row zeroed
  -> mean over the real (non-pad) words      # (B, 32)
  -> Dropout(0.45)
  -> Linear(32, 64) -> ReLU -> Dropout(0.45)
  -> Linear(64, 2)                           # cross-entropy loss
```

Trained on all 6,893 cleaned tweets (vocabulary rebuilt on all of them), seed 42, 4 epochs, AdamW (lr 0.0015, weight decay 0.045), batch 32. This is the model behind the 0.79650 submission.

## what I learned

All the models land between 0.74 and 0.77 val F1, and that spread is noise. With 690 validation tweets, F1 moves by about ±0.02 by chance alone. The same unseeded neural net code gave 0.758 on one run and 0.770 on the next. So the honest conclusion: **logistic regression is as good as the neural net here.** The ceiling is the bag-of-words features, not the model on top of them. The public score (0.797) sits above val because the final model saw all the data and both numbers are noisy.

Next step would be a pretrained model (e.g. fine-tuning DistilBERT), which is where the real gains on this dataset are.

## run it

```
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [competition page](https://www.kaggle.com/competitions/nlp-getting-started/data) into `data/`, then run the notebook top to bottom. It writes `submission.csv`.

The data and the submission file are not in the repo.
