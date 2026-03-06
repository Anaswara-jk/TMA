from sklearn.datasets import fetch_20newsgroups
from .preprocess import clean_text

def load_dataset():

    """
    Load the 20 newsgroups dataset.

    We remove:
    headers
    footers
    quotes

    because they do not contribute to semantic meaning.
    """

    dataset = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes")
    )

    docs = []

    for text in dataset.data:

        if len(text) < 50:
            continue

        docs.append(clean_text(text))

    return docs