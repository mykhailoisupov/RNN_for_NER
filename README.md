# Transformers for Named Entity Recognition

KSE AI301 Deep Learning, Assignment 4: the Kaggle in-class competition
[`kse-ua-location-extraction-2026`](https://www.kaggle.com/competitions/kse-ua-location-extraction-2026), solved with
pretrained Transformer encoders. Assignment 3 (recurrent models) used the same competition, data and post-processing;
its report is [docs/lab3-rnn-report.md](docs/lab3-rnn-report.md), and this one points to it instead of repeating it.

**The task.**
- The input is a Telegram post, mostly in Ukrainian and sometimes in Russian.
- The output is every location in the post, written exactly as in the text: `Сьогодні з Києва до Хелма вперше вирушив новий поїзд` → `["Києва", "Хелма"]`.
- The score is micro F1 over the sets of strings.

The code uses Hugging Face `transformers` (`Trainer`, `AutoModelForTokenClassification`), not Lightning. Runs, weights,
word probabilities and submissions are tracked in Weights & Biases (project `whoresandbaddies/transformers-for-ner`).
The models were trained as Kaggle kernels on a T4 (`notebooks/transformer_kaggle.ipynb`).

## Results

We score every model four ways:
- **CV**: competition F1 on our validation posts (section 3), as the model alone, without the test label policy.
- **Sample**: `labeling_sample.csv`, the 26 hand-labelled posts that look like test.
- **Public LB**: 47% of the 477 test posts. **Private LB**: the other 53%, shown after the competition closed.

| Step | CV | Sample | Public | Private |
|---|---|---|---|---|
| Lab 3: ensemble of 4 BiLSTMs, best submission | – | 0.811 | 0.67155 | 0.72546 |
| XLM-R base (`ovr42pmq`) | 0.8673 | 0.816 | 0.68885 | 0.73191 |
| XLM-R large (`3x2o7f1n`) | 0.8734 | 0.873 | 0.69552 | 0.75107 |
| + three test-only label rules (section 7) | 0.8734 | 0.873 | 0.71181 | 0.76258 |
| 3 XLM-R large seeds vote, XLM-R base settles ties (section 8) | 0.8759 | 0.873 | 0.71720 | 0.75691 |
| **+ digest posts give no names (final submission)** | 0.8759 | 0.873 | **0.74108** | **0.75691** |

The final submission is **1st on the private leaderboard** (team RNN1gga, 0.75691; 2nd place 0.74000). The organisers'
reference scores 0.68986 there, last year's BERT baseline 0.64788.

A single XLM-R large beats the best RNN ensemble by 0.024 public and 0.026 private. The public gains after that
(+0.046) were bought with LB probes, and the private half kept +0.006 of them (section 9).

## 1. Data

The data is the one of Assignment 3 (report, section 1): 1M Ukrainian and 8M Russian news sentences with machine-made
labels, against 477 local Kyiv Telegram posts in test. `scripts/build_dataset.py` glues the sentences into test-like
posts and relabels them the way test labels names. The transformers use its version `normalized:v4`:

| Source (`lang`) | Train posts | Val posts | What it is |
|---|---|---|---|
| `uk` | 49.7% | 65.6% | Ukrainian news sentences glued into posts |
| `tg` | 23.1% | 24.5% | Telegram sentences (UberText-NER-Silver) |
| `ru` | 20.5% | 7.8% | Russian news sentences; the transformers sample 10% of train from it |
| `kyiv` | 5.1% (4,488 distinct posts, repeated) | 490 | **new:** whole posts of 28 Kyiv Telegram channels |
| `synth` | 1.5% (1,511 distinct) | – | **new:** Telegram-style posts written by an LLM |
| total | 486,695 | 24,050 | |

**Kyiv channel posts** (`scripts/kyiv_posts.py`). Train had no text like test: local Kyiv news with streets,
districts and channel signatures. We fetched 5,000 posts of public Kyiv channels from June 2023 to March 2024,
leaving out August and September 2023 (the months of test) and any post equal to a test post. LLM agents labelled them
after `scripts/labeling_guide.md`, the labelling rules we had derived from the 26 gold posts and from LB probes.
No test text was shown to a labeller.

Adversarial validation (the BiGRU classifier of Assignment 3, test vs one source) chose the channels: the kept ones
score ROC AUC 0.66–0.86 against test and 0.65 together, while our train posts score 0.76–0.77. Six channels at
0.91–0.99 (one template or signature in every post) were dropped.

**What matters for a subword encoder.**
- XLM-R subwords per test post: median 67, 99th percentile 527, max 919. Only 1.5% of test posts (about 7) are longer
  than 512, so one 512-subword window covers almost every post.
- XLM-R's sentencepiece tokenizer reads a line break as a plain space. Test posts are 85% multi-line, and the most
  common false positives are lists of names and headings, where line boundaries matter. We tried writing every line
  break as `¶` (one character for one, so offsets hold; section 4).
- 16% of capitalised test words never occur in uk train. A subword encoder has no unknown words, but it splits
  ALL-CAPS lines (`КРЕЩАТИК`) into 3.3 subwords per word against 2.3 for normal case.

## 2. Metric

The metric and its quirks are the same as in Assignment 3 (report, section 2): no lemmatisation, a broken punctuation
regex that keeps the comma, a boundary error costing both a false positive and a false negative. The proposed
alternative (entity F1 with proper normalisation and partial credit for token overlap) and the complementary metrics
(precision and recall separately, F1 per source) still hold. `src/transformer/train.py` logs P, R and F1 of val and
sample and F1 of each val source every epoch.

**How much an LB delta means.** The public half holds about 224 posts and about 370 of our answers, so one answer
moves the score by about 0.0027. If a change touches n answers, a delta below about 0.0018·√n (0.006 for 10
answers, 0.018 for 100) is within noise. The private half disagreed with the public one on several of our probes
(section 9).

## 3. Validation

**Val** is held-out posts of `normalized:v4`, split by a hash of the normalised sentence, so duplicates never cross it.
During training each epoch scores the first 3,000 val posts plus all 490 Kyiv channel posts (3,431 posts: uk 1,946,
tg 764, kyiv 490, ru 231). All CV numbers in this report are on those 3,431 posts.

**`val_f1_kyiv`**, F1 on the 490 Kyiv channel posts, is the part of val closest to test: the same kind of text,
labelled after the rules test seems to follow. In Assignment 3, val built from news sentences ranked models in reverse
order of the LB, so we no longer trust overall val F1 to choose models.

**The sample** has 32 names, one post holds 10 of them, so differences below about 0.05 are noise.

**Does CV agree with the LB?** For the transformers, it does in direction:

| Model | CV | CV Kyiv | Sample | Public | Private |
|---|---|---|---|---|---|
| XLM-R base, `¶` (`ovr42pmq`) | 0.8673 | 0.8960 | 0.816 | 0.68885 | 0.73191 |
| XLM-R large, seed 42 (`3x2o7f1n`) | 0.8734 | 0.9128 | 0.873 | 0.69552 | 0.75107 |

Every score ranks large above base, and the Kyiv part shows the gap best (+0.017). The level is another matter: CV is
0.87, public 0.70 and private 0.75. Val labels come from the same machine-made sources as train, so CV measures how well
a model reproduces their conventions, not test's. Choices that depend on how test labels names (label rules, the vote)
were therefore made on the public LB, one change per submission.

**Adversarial validation.** The Assignment 3 classifier still separates test from train posts (ROC AUC 0.82–0.85) and
cannot tell val from train (0.51). It also chose the Kyiv channels (section 1).

**Adversarial validation with a transformer** (`notebooks/transformer_adversarial_validation.ipynb`). XLM-R base with
a 2-class head, fine-tuned for one epoch (about 4 minutes on an M2), tells test from the competition train
(`uk_geo_dataset.csv`). Train is sentences and test is posts, so test posts are cut into sentences of 15+ characters:
2,384 test sentences (label 1) against 5,000 random train sentences (label 0), 80% to fit, 20% held out.

| Classifier, held-out 20% | ROC AUC |
|---|---|
| XLM-R base | **0.902** (95% bootstrap interval 0.884–0.919) |
| sentence length alone | 0.696 |
| BiGRU of Assignment 3, same comparison | 0.870 |

- The competition train and test are different domains, and most of the gap is content, not length. Three runs on
  `mps` gave 0.890, 0.896 and 0.902, all inside the interval.
- The transformer sees the gap a little better than the BiGRU; the conclusion is the same.
- Only 0.7% of held-out train sentences score above the median test sentence. The most test-like are Kyiv city news
  (municipal repairs, streets with house numbers), weather and shelling reports, the material the Kyiv channel posts
  of section 1 add.

## 4. Model

```
post text → prepare() (1:1 normalisation; line breaks as ¶ for XLM-R)
→ fast tokenizer, windows of 512 subwords, stride 128 (src/transformer/dataset.py)
→ pretrained encoder + linear O/B/I head on every subword (AutoModelForTokenClassification)
→ softmax → each word takes the probabilities of its first subword (src/transformer/word_probs.py)
→ [words, 3] per post → the decoding and post-processing of Assignment 3 (Viterbi, rampart, label policy)
```

- **Labels.** Gold character spans → O/B/I on every subword through the tokenizer's offsets. Gold → subword labels →
  spans gives F1 1.000 on sample and 0.999 on val, so the encoding loses almost nothing.
- **Word probabilities from the first subword.** A name's later pieces are labelled I, so a mean over the pieces blurs
  B: gold labels through the whole answers path score 0.94 on val with the first subword and 0.75 with the mean
  (0.94, not 1.0, because rampart joins adjacent gold names; section 7).
- **Long posts.** A subword seen by two windows takes the probabilities of the window where it is further from an
  edge.
- **Why words, not subwords, leave the model.** The `[words, 3]` output has the shape the RNNs give, so decoding,
  submission and the ensemble with the Assignment 3 RNNs work unchanged.
- **No CRF or BiLSTM head.** With a large encoder their gain is reported as unstable, they would break the
  `[words, 3]` output, and Viterbi with O→I forbidden already enforces valid BIO.

**Encoders.** The model must read Ukrainian, Russian and their mix. We trained:

| Model | Parameters | Trained | Why |
|---|---|---|---|
| `xlm-roberta-base` | 277 M | 85 M | cheap; used to test the `¶` marker; the referee of the vote |
| `FacebookAI/xlm-roberta-large` | 559 M | 303 M | strongest multilingual encoder that fits a T4; NER-UK F1 90.2 |

## 5. Training recipe and hyperparameters

The labels are silver (machine-made) and the test domain is different, so the recipe aims at not memorising label
noise:

| Setting | XLM-R base | XLM-R large | Why |
|---|---|---|---|
| Train posts | 50,000 | 80,000 | of 486,695; noisy labels are learnt after 1–2 epochs, so more data per epoch rather than more epochs |
| Epochs | 2 | 2 | the model of the last epoch: val chose models against the LB in Assignment 3 |
| Optimiser | AdamW, weight decay 0.01 | same | |
| Learning rate | 3e-5 | 1.2e-5 | large is unstable in the first steps at higher rates |
| Schedule | linear, warmup 10% | same | |
| Batch | 16 windows | 8 × 2 accumulation | T4 memory |
| Label smoothing | 0.05 | 0.05 | softer targets for noisy labels, and probabilities an ensemble can average |
| Word embeddings | frozen | frozen | subword rows silver never shows do not drift; in large it is 256 M of 559 M weights, whose AdamW state would not fit a T4 |
| Russian share | 10% | 10% | build_dataset gives 20%, test is 7% Russian |
| Gradient clipping | 1.0 | 1.0 | |
| Other | fp16, length-grouped batches | + gradient checkpointing | |
| Train time, T4 | 33 min | 3.5–3.75 h | |

Every setting is a flag (`src/transformer/config.py`), e.g. `--optim.lr 2e-5 --model.freeze_embeddings false`.

**The `¶` line-break marker**, two base runs differing only in it:

| XLM-R base | CV | CV Kyiv | Sample | Public |
|---|---|---|---|---|
| line breaks as spaces (`vgg9k380`) | 0.8664 | **0.9012** | 0.805 | – |
| line breaks as `¶` (`ovr42pmq`) | **0.8673** | 0.8960 | **0.816** | 0.68885 |

The differences are within noise either way; the marker changes the answers of 31 of 477 test posts. It was no worse,
so the large runs kept it. Only the `¶` run was submitted.

**Seeds.** Three large runs of the same recipe (seeds 42, 1, 2) reach CV 0.8734, 0.8733, 0.8718 and CV Kyiv 0.913,
0.911, 0.908. Seed variance is small on val; the sample (0.873, 0.838, 0.845) moves by one or two answers.

## 6. Training curves and gradient flow

Both figures are drawn by `python -m scripts.transformer_figures` from the W&B histories (`WANDB_WATCH=gradients`
logs gradient histograms every 50 steps).

![curves](docs/figures/transformer_curves.png)

- **Train loss** falls in the first ~300 steps (the warmup) and then flattens. With label smoothing 0.05 over three
  classes its floor is about 0.18, not 0, so the flat line is not a stall.
- **Gradient norm** reaches 15–37 in the first few hundred steps, during warmup, and settles around 1 after (median
  0.8–1.0). Clipping at 1.0 cuts the spikes; the largest, 72 at step ~2,200 of `3x2o7f1n`, left no mark on the loss.
- **Val F1 grows in epoch 2 for every run**, so a third epoch might still help. CV Kyiv
  (dotted) separates large from base more clearly than CV overall. The only drop is the Kyiv F1 of base with `¶`.
- Val loss (not drawn) goes from 0.193 to 0.192 for large and 0.198 to 0.196 for base; with label smoothing it says
  little.

![gradient flow](docs/figures/transformer_gradient_flow.png)

The figure shows the mean absolute gradient of each encoder layer's attention (query, value) and feed-forward weight
matrices, over the first and the last fifth of training. The hooks see fp16 gradients before the loss scale is undone,
so only layers within one curve compare, not the two curves with each other.
- **Nothing vanishes towards the input.** The lower and middle layers get gradients as large as the top ones or
  larger, in base and in large. Residual connections and layer normalisation keep every layer trained.
- **Nothing explodes.** No layer stands out, and the head (dashed) gets the largest gradient, as the newly initialised
  layer should.

## 7. Post-processing: thresholds, entity merging and label rules

The word probabilities go through the post-processing of Assignment 3 (report, section 8): Viterbi with O→I forbidden,
rampart span merging (anchor spans with mean probability ≥ 0.4, weaker spans ≥ 0.15 kept only when a space, hyphen or
apostrophe joins them to an anchor), span repairs, and the test label policy.

**Threshold and merging grid** on the mean of the three large runs (`python -m scripts.threshold_grid`). The bracket
is the 95% paired-bootstrap interval of the val delta against the submitted row.

| Decoder | CV | Δ CV, 95% | Sample | Test posts changed |
|---|---|---|---|---|
| **rampart 0.4 / 0.15 (submitted)** | 0.8774 | | 0.873 | |
| Viterbi, no rampart | **0.9147** | [+0.029, +0.046] | 0.873 | 6 |
| P(O) × 0.5 | 0.8735 | [−0.007, −0.001] | 0.838 | 24 |
| P(O) × 0.8 | 0.8762 | [−0.003, +0.000] | 0.861 | 8 |
| P(O) × 1.25 | 0.8763 | [−0.003, +0.001] | 0.873 | 9 |
| P(O) × 2.0 | 0.8726 | [−0.008, −0.002] | **0.886** | 25 |
| rampart 0.3 / 0.15 | 0.8774 | [−0.000, +0.000] | 0.873 | 0 |
| rampart 0.5 / 0.15 | 0.8769 | [−0.001, +0.000] | 0.873 | 2 |
| rampart 0.6 / 0.3 | 0.8745 | [−0.005, −0.001] | **0.886** | 16 |

- **Thresholds.** No O-weight or rampart threshold beats the submitted one on val beyond noise. The transformer's
  probabilities are sharp: a weight of 0.8 or 1.25 on P(O) changes only 8–9 test posts. We kept the thresholds tuned
  in Assignment 3.
- **Merging.** Viterbi alone scores 0.037 higher on val, the largest effect in the grid. For one large model it
  differs from rampart in 268 of 3,431 val posts, and in the ones we read rampart joins a chain of names that val labels separately:
  `Одрадівка Донецької області`, `Новодністровськ Сокирянського району Чернівецької області`,
  `Бердянськ-Маріуполь-Новоазовськ`. Test labels such chains as one name: splitting them on the LB cost 0.0049 public
  and 0.0044 private (`probe-chain-split`), and in Assignment 3 rampart gained +0.014 on the LB while losing on val. So
  this is a labelling convention where val and test disagree, and we kept rampart. Viterbi alone changes only 6 test
  posts and was not submitted.

**Test-only label rules** (`src/label_policy.py`, `TEST_ONLY`). After the first large submission we compared its
answers with the gold sample and tested four rules on the public LB. They rewrite the answers only; train labels are
unchanged.

| Rule | Example | Test posts | Public | Private |
|---|---|---|---|---|
| `split_plural_types` + `drop_rail_stations` | `Донецької та Херсонської областей` → `Донецької`, `Херсонської`; no `станції Васильків-Центр` | 8 | +0.0095 | +0.0137 |
| `join_parent_place` | `Деснянському районі` + `Києва` → `Деснянському районі міста Києва` | 5 | +0.0068 | −0.0022 |
| the opposite: split such chains in two | | | −0.0049 | −0.0044 |
| `drop_digests` | a post that opens with `Дайджест новин` (30 one-line news items) gives no names | 3 | +0.0239 | 0.0000 |
| remove facilities (cathedrals, parks, VDNH, embankments) | | 22 | −0.0164 | −0.0002 |

The first three were measured on the single large model, `drop_digests` and the facilities on the vote (section 8).
`drop_rail_stations` rests on one gold post, where none of seven station names is labelled. The digest rule removed 41
answers from three posts; all its gain was on the public half.

## 8. Ensembling

All members give `[words, 3]` for the same words, so ensembling averages probabilities word by word, then decodes
once (`src/ensemble.py`). No model is trained on other models' outputs: this is averaging and voting, not stacking.

**The vote** (`--referee`). The average of the three large runs gives the candidate answers. An answer stays if every
large run gives it on its own, or all but one do and XLM-R base gives it too. On the Kyiv val posts, a name that all
three large runs give is right 93% of the time; given by two, it is right 47% of the time when base agrees and 25% when
it does not. With F1 near 0.7, dropping an answer pays only when its chance of being right is below about F/2 ≈ 0.36,
hence the rule.

| Ensemble | CV | CV Kyiv | Sample | Public | Private |
|---|---|---|---|---|---|
| XLM-R large, seed 42 alone | 0.8734 | 0.9128 | 0.873 | 0.71181 ¹ | 0.76258 ¹ |
| mean of 3 large | **0.8774** | 0.9134 | 0.873 | 0.70430 ² | 0.77039 ² |
| 3 large, only answers all three give | 0.8720 | 0.9184 | 0.857 | 0.71597 ¹ | 0.75549 ¹ |
| **3 large vote, base as referee** | 0.8759 | **0.9197** | 0.873 | **0.71720** ¹ | 0.75691 ¹ |
| 4 RNNs of Assignment 3 | – | – | 0.811 | 0.67155 | 0.72546 |
| 4 RNNs + XLM-R base, equal weights | – | – | 0.816 | – | – |
| 4 RNNs (together one member) + XLM-R base | – | – | 0.827 | – | – |
| 4 RNNs + 3 large, equal weights | – | – | 0.849 | – | – |
| 4 RNNs (together one member) + 3 large | – | – | 0.861 | – | – |

¹ With the label rules of section 7, before `drop_digests`. ² Submitted after the deadline, with one more rule about
`Україн*` whose code is not in the repository; not comparable with the rows above.

- **Averaging seeds** gives the best CV (+0.004 over one run). The vote trades recall for precision (val P 0.918 vs
  0.908) and gains on the Kyiv posts, the part of val most like test.
- **The vote won on public (+0.0054) and lost on private (−0.0057)** against the single large model with the same
  rules. Both deltas are within noise. Plain averaging had the best CV but was not submitted before the deadline.
- **RNNs with transformers.** On the sample every mix is below XLM-R large alone.

## 9. All experiments: CV and LB

Submissions of Assignment 4, in order. CV and sample are of the model alone, without label rules, so rules leave them
unchanged.

| Date | Submission | CV | Sample | Public | Private |
|---|---|---|---|---|---|
| 11-22 | Lab 3 best: 4 BiLSTMs, rampart, pruned label policy | – | 0.811 | 0.67155 | 0.72546 |
| 11-28 | XLM-R base, `¶` (`ovr42pmq`) | 0.8673 | 0.816 | 0.68885 | 0.73191 |
| 11-29 | XLM-R large (`3x2o7f1n`) | 0.8734 | 0.873 | 0.69552 | 0.75107 |
| 11-29 | + `split_plural_types`, `drop_rail_stations` | 0.8734 | 0.873 | 0.70503 | 0.76479 |
| 11-29 | + chains split in two (probe) | 0.8734 | 0.873 | 0.70014 | 0.76040 |
| 11-29 | + `join_parent_place` | 0.8734 | 0.873 | 0.71181 | 0.76258 |
| 11-29 | 2 large runs, only answers both give | – | – | 0.71659 | 0.76273 |
| 11-29 | 3 large runs, only answers all three give | 0.8720 | 0.857 | 0.71597 | 0.75549 |
| 11-29 | 3 large vote, base as referee | 0.8759 | 0.873 | 0.71720 | 0.75691 |
| 11-29 | **+ `drop_digests` (final)** | 0.8759 | 0.873 | **0.74108** | 0.75691 |
| 11-29 | a variant of the digest rule ³ | 0.8759 | 0.873 | 0.73700 | **0.76809** |
| 11-29 | final minus 27 facility answers (probe) | 0.8759 | 0.873 | 0.72468 | 0.75667 |
| late | large + plural/station rules + an `Україн*` rule ³ | 0.8734 | 0.873 | 0.70133 | 0.78012 |
| late | mean of 3 large + the same rules ³ | 0.8774 | 0.873 | 0.70430 | 0.77039 |

³ The code of this variant is not in the repository; only the submission file and its name remain.

One run was not submitted: XLM-R base without `¶` (CV 0.8664, section 5).

**Public vs private.**

| Change | Δ public | Δ private |
|---|---|---|
| base → large | +0.0067 | +0.0192 |
| plural types and rail stations | +0.0095 | +0.0137 |
| `join_parent_place` | +0.0068 | −0.0022 |
| vote instead of one large model | +0.0054 | −0.0057 |
| `drop_digests` | +0.0239 | 0.0000 |

The model changes (base → large) and the rule with a clear mechanism held up on private. The rules and the vote that
were tuned on public posts did not: from the single large model to the final submission the public score rose by
0.046, the private by 0.006. The best submission we could have chosen on private scored 0.76809, and a later one
0.78012.

## 10. Conclusions

**Is the model adequate?** Yes. XLM-R large learns the task (CV 0.87, 0.91 on the Kyiv posts; 0.91 with Viterbi
decoding), trains stably (no exploding or vanishing gradients, three seeds within 0.002 CV), and beats the best RNN
ensemble by 0.024–0.026 on both halves of the LB as a single model. The final submission is first on the private LB.

**What made the difference:**

| Change | Public | Private |
|---|---|---|
| Lab 3 RNN ensemble → XLM-R base | 0.67155 → 0.68885 | 0.72546 → 0.73191 |
| base → large | → 0.69552 | → 0.75107 |
| label rules read from the large model's errors | → 0.71181 | → 0.76258 |
| vote of 3 large seeds, digest rule | → 0.74108 | → 0.75691 |

**What did not work or did not count:**
- Lowering or raising the O threshold, and other rampart thresholds: no gain on val beyond noise.
- Splitting chains of names, removing facilities: lost on both halves.
- The vote and the digest rule: large public gains that private did not confirm.

**Insights.**
- Domain and labelling conventions still dominate. CV is 0.87–0.91, the LB 0.70–0.78, and the biggest disagreements
  (rampart's chains) are conventions where silver val and test label differently.
- The bigger encoder helped most where text was most like test: +0.017 on the Kyiv posts against +0.006 overall,
  and +0.019 private.
- Public LB probes on 224 posts overfit. A rule needs a mechanism, not only a public delta; changes of a few answers
  are noise.

## Reproduce

```bash
uv sync --extra transformer
cp .env.example .env    # WANDB_API_KEY, KAGGLE_API_TOKEN
uv run --env-file .env kaggle competitions download -c kse-ua-location-extraction-2026 -p data
unzip data/kse-ua-location-extraction-2026.zip -d data
uv run python -m scripts.build_dataset --upload    # data/normalized/ (v4), as in Assignment 3

# a training run: one flag per field of src/transformer/config.py; weights, probs.npz and the submission go to W&B
uv run --env-file .env python -m src.transformer.train --model.name FacebookAI/xlm-roberta-large \
    --model.grad_checkpointing true --data.train_size 80000 --data.val_size 3000 --data.newline_marker true \
    --data.batch_size 8 --data.eval_batch_size 16 --optim.lr 1.2e-5 --optim.grad_accum 2 --seed 42
uv run python -m src.transformer.predict models/<run> --out models/<run>/probs.npz

# the final submission: three large runs vote, base is the referee. Their probabilities are the W&B artifacts
# probs-3x2o7f1n, submission-yucwabp8, submission-ypc6245r (large) and probs-ovr42pmq (base)
uv run python -m src.ensemble models/<large>/probs.npz models/<large>/probs.npz models/<large>/probs.npz \
    --referee models/<base>/probs.npz --name vote

uv run python -m scripts.threshold_grid models/<large>/probs.npz ...      # section 7
uv run --group eda --env-file .env python -m scripts.transformer_figures   # docs/figures/transformer_*.png
```

On Kaggle, `notebooks/transformer_kaggle.ipynb` clones the branch, runs a smoke test with a tiny model and then the
runs of this report (one kernel per large seed). `notebooks/transformer_kaggle_predict.ipynb` predicts the whole val
with the trained runs and logs `model-<run id>` and `probs-<run id>` to W&B. `notebooks/transformer_train.ipynb` is
the same for Colab.

## Structure

```
data/                    competition files, normalized/ (not in git)
docs/
├── lab3-rnn-report.md   Assignment 3 report: EDA, metric, validation, RNNs, post-processing
├── figures/             training curves and gradient flow (RNN and transformer)
└── historic/            BPE vs words; threshold, merging and policy ablations of Assignment 3
notebooks/               EDA, adversarial validation (BiGRU and transformer), Colab and Kaggle training
scripts/
├── build_dataset.py     sources → test-like posts → train/val
├── kyiv_posts.py        Kyiv channel posts: fetch, chunks for the LLM labellers, collect
├── labeling_guide.md    the labelling rules, with their gold and LB evidence
├── fetch_ubertext.py    Telegram sentences (UberText-NER-Silver)
├── realign_probs.py     RNN probs.npz of an older tokenizer → the current words
├── compare_decoders.py  post-processing ablations
├── threshold_grid.py    O threshold, rampart thresholds, Viterbi vs rampart
├── figures.py           RNN report figures from W&B
└── transformer_figures.py  transformer report figures from W&B
src/
├── config.py, cli_config.py, device.py   paths, Config ↔ CLI flags, device
├── tokenizer.py         1:1 normalisation, word tokens
├── tags.py              O/B/I, spans ↔ tags
├── dataset.py           files → posts
├── decoding.py          Viterbi, rampart, span repairs
├── label_policy.py      how test labels names; TEST_ONLY rules of section 7
├── submission.py        probabilities → answers → csv
├── ensemble.py          probs.npz, averaging, the vote
├── metric.py            competition metric
├── colab.py             Colab setup
├── rnn/                 Assignment 3 models
└── transformer/
    ├── config.py        run config, CLI flags
    ├── dataset.py       posts → windows of subwords with O/B/I labels
    ├── collator.py      padding, attention mask
    ├── models/token_classifier.py   encoder + linear head, frozen word embeddings
    ├── word_probs.py    subword probabilities → [words, 3]
    ├── train.py         HF Trainer, per-epoch val/sample/source F1, export to W&B
    └── predict.py       run directory → probs.npz
```
