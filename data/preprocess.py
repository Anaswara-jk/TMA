import re

def clean_text(text):
    """
    The 20 Newsgroups dataset contains noise including:
    - Email headers
    - Reply chains
    - Signatures
    - URLs
    - Special characters

    These artifacts introduce noise and reduce embedding quality.
    We remove them to focus on semantic content.
    """

    text = text.lower()

    text = re.sub(r'from:.*', '', text)
    text = re.sub(r'subject:.*', '', text)
    text = re.sub(r'path:.*', '', text)

    text = re.sub(r'>.*', '', text)

    text = re.sub(r'http\S+', '', text)

    text = re.sub(r'[^a-zA-Z ]', ' ', text)

    text = re.sub(r'\s+', ' ', text)

    return text.strip()