# Darija Sentiment Analyzer

Sentiment analysis for **Algerian Arabic (Darija)**: is a comment negative, neutral or positive? Three models compared on 45,000 YouTube comments, tested on tweets from a second dataset, and published as a free live demo that runs in the browser.

**[Try the live demo](https://huggingface.co/spaces/idrisdrias/darija-sentiment-analyzer)** · [Model on Hugging Face](https://huggingface.co/idrisdrias/darija-sentiment) · [Training notebook](darija-sentiment-analyzer.ipynb)

![The live demo](demo.png)

**Best model: DziriBERT**, with 0.797 macro-F1 (0.817 accuracy) on held-out comments, and 0.5845 macro-F1 on Algerian tweets it never saw.

## Why Darija is hard

Darija mixes Arabic, French and Berber words, has no standard spelling, and is written in Arabic script or in Latin letters (Arabizi): 87% of the comments here use Arabic script, 13% Latin letters. Models built for Modern Standard Arabic struggle with it, so the project compares:

- **DziriBERT**: a BERT pretrained on about 1 million Algerian tweets, in both scripts
- **AraBERT v02**: a general Arabic BERT
- **TF-IDF + logistic regression**: a fast classic baseline on word and character n-grams

## Results

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy | AfriSenti macro-F1 |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.7614 | 0.7598 | 0.7795 | 0.4584 |
| **DziriBERT** | **0.8045** | **0.7970** | **0.8166** | **0.5845** |
| AraBERT v02 | 0.7927 | 0.7776 | 0.8012 | 0.5760 |

- **Test**: 3,048 comments held out from training and used once, at the end.
- **AfriSenti**: 958 Algerian tweets from another dataset (SemEval-2023), never used in training: different platform, topics and annotators.
- **Macro-F1** averages the F1 scores of the three classes, so the smaller neutral class counts as much as the others.

> **About the test split:** the notebook groups comments by their video link, but each link also contains the comment's own id, so almost every comment is its own group and the split is in practice random. Comments from the same video can be in both training and test, which may make the test scores slightly optimistic. AfriSenti, a separate dataset, is not affected. A split by video id is the next step.

DziriBERT on the test set, per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.874 | 0.790 | 0.830 |
| Neutral | 0.693 | 0.676 | 0.684 |
| Positive | 0.839 | 0.919 | 0.877 |

It scores about the same on comments in Arabic script (0.796 macro-F1, 2,666 comments) and in Latin letters (0.794, 382 comments).

## What I learned

- **A dialect model wins.** DziriBERT, pretrained on Algerian text, beats the general Arabic AraBERT in validation, test and AfriSenti macro-F1.
- **It learns fast, then overfits.** DziriBERT's best validation score came after 1 epoch (0.8045), then fell (0.7990, 0.7942), while AraBERT improved for all 3 epochs (0.7673 → 0.7888 → 0.7927). Keeping the best epoch on validation matters.
- **The baseline is strong at home but doesn't travel.** TF-IDF is only 0.037 behind DziriBERT on test comments, but 0.126 behind on tweets: n-grams memorise these comments' vocabulary, while pretraining brings broader knowledge of the dialect.
- **Domain shift is the real challenge.** Moving from YouTube comments to tweets costs the transformers about 0.2 macro-F1 and the baseline 0.3. An in-domain test alone would overstate how well a model works in the wild.
- **Neutral is the hardest class** (F1 0.684). Many of the most confident "mistakes" are praise labelled neutral, such as جميل جدا اشكر جهودك المباركة ("very beautiful, thank you for your blessed efforts"): ambiguous or noisy labels as much as model errors.
- **A free demo doesn't need a server.** Hugging Face now asks for a paid plan to host Gradio apps on its free hardware, so the model was converted to ONNX, shrunk to 8 bits (498 MB → 125 MB) and run in the browser with Transformers.js. The 8-bit model gives the same answer as the full one on 97.8% of the AfriSenti tweets, with a macro-F1 just as good (0.5876 vs 0.5845).

## Approach

1. **Data:** 45,000 labelled comments, 44,993 after removing duplicates. Five labels mapped to three (very negative + negative → negative, positive + very positive → positive). Cleaning: HTML entities, links and @mentions.
2. **Split:** 37,446 comments for training, 4,499 for validation (choosing epochs and the best model) and 3,048 for the test.
3. **Baseline:** TF-IDF on word 1–2-grams and character 2–5-grams, logistic regression with balanced class weights.
4. **Fine-tuning DziriBERT and AraBERT:** 3 epochs, batch size 32, up to 128 tokens, AdamW (learning rate 2e-5, weight decay 0.01), 10% warmup then linear decay, mixed precision on a Kaggle T4 GPU (about 4 minutes per epoch). The epoch with the best validation macro-F1 is kept.
5. **Evaluation:** macro-F1 and accuracy on validation, test and AfriSenti, per-class report, scores by script, and the most confident mistakes.
6. **Deployment:** the best model is published on Hugging Face, converted to ONNX (largest probability difference from PyTorch: 5e-8), quantized to 8 bits, and served by a static Hugging Face Space with Transformers.js. Comments are analysed on the visitor's device and never sent to a server.

## The live demo

- **One comment:** the probability of each class, with examples to try.
- **Many comments:** up to 100 lines at once, with a summary bar and a CSV download.
- The first visit downloads the 8-bit model (125 MB); after that, the browser keeps it in its cache.

## Repository

- `darija-sentiment-analyzer.ipynb`: data, baseline, fine-tuning, evaluation and model upload, committed from Kaggle with its outputs (runs on a Kaggle T4 GPU).
- The demo notebook (ONNX conversion, 8-bit quantization, checks and Space publishing) is in [Darija-Sentiment-Analyzer-free-live-demo](https://github.com/id-drias/Darija-Sentiment-Analyzer-free-live-demo).

## Next steps

- Split by video id, so that test comments come from videos never seen in training
- Review the neutral class, starting from the most confident mistakes
- Train on comments and tweets together, to reduce the drop on other platforms
- Compare with other Arabic dialect models, such as MARBERT

## Data and credits

- *Algerian Dialect*, Z. Benmounah and A. Boulesnane, Mendeley Data, [doi:10.17632/zzwg3nnhsz.2](https://doi.org/10.17632/zzwg3nnhsz.2), CC BY 4.0
- *AfriSenti*, Algerian Arabic test set (SemEval-2023 Task 12), [afrisent-semeval-2023](https://github.com/afrisenti-semeval/afrisent-semeval-2023), CC BY 4.0
- Pretrained models: [DziriBERT](https://huggingface.co/alger-ia/dziribert) and [AraBERT v02](https://huggingface.co/aubmindlab/bert-base-arabertv02)

## Tools

Python · pandas · scikit-learn · PyTorch · Hugging Face Transformers · ONNX Runtime · Transformers.js · Kaggle Notebooks · Hugging Face Hub
