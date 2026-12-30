
from collections import Counter
import re


def find_repeated_lines(pages, threshold=0.6):
    """
    Find lines repeated across multiple PDF pages.
    """
    if not pages:
        return set()
    line_frequency = Counter()

    for page in pages:

        # Normalize each line before counting
        lines = set(
            line.strip()
            for line in page["text"].splitlines()
            if line.strip()
        )

        line_frequency.update(lines)

    total_pages = len(pages)

    repeated_lines = {
        line
        for line, count in line_frequency.items()
        if count / total_pages >= threshold
    }

    return repeated_lines


def remove_repeated_lines(pages, repeated_lines):

    cleaned_pages = []

    for page in pages:

        lines = page["text"].splitlines()

        filtered_lines = [
            line for line in lines
            if line.strip() not in repeated_lines
        ]

        cleaned_pages.append({
            "page_number": page["page_number"],
            "text": "\n".join(filtered_lines)
        })

    return cleaned_pages
