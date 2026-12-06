"""Any HF encoder + a linear O/B/I head on every subword: AutoModelForTokenClassification, the same for XLM-R,
mDeBERTa, mBERT."""
from transformers import AutoModelForTokenClassification

from src.tags import TAGS


def load_model(name):
    """Pretrained encoder from the hub with a new head, or a fine-tuned one from its run directory."""
    return AutoModelForTokenClassification.from_pretrained(
        name, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id={t: i for i, t in enumerate(TAGS)})


def freeze_word_embeddings(model):
    """The subword vector table stays as pretrained: rows of words silver never shows don't drift, and in XLM-R large
    it is 256M of 560M weights, whose AdamW state a T4 then does not hold."""
    model.base_model.embeddings.word_embeddings.requires_grad_(False)


def count_params(model):
    """(trainable, all) weights."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())
