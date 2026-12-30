
import re

def clean_text(text):

    # 1. Remove leading and trailing whitespace
    text = text.strip()

    # 2. Replace tabs and multiple spaces with one space
    text = re.sub(r"[ \t]+", " ", text)

    # 3. Replace 3 or more consecutive newlines with 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text
