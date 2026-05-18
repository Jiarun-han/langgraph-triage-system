import logging
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
import re


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def sent_tokenize(input_string):
    """Split Chinese text into sentences on punctuation marks."""
    sentences = re.split(r'(?<=[。！？；?!])', input_string)
    return [s for s in sentences if s.strip()]


def extract_text_from_pdf(filename, page_numbers, min_line_length):
    """Extract text from a PDF file, optionally limited to specific pages.

    Args:
        filename: Path to the PDF file.
        page_numbers: List of 0-based page indices to process, or None for all pages.
        min_line_length: Minimum character length for a line to be included.

    Returns:
        list: List of paragraph strings.
    """
    paragraphs = []
    buffer = ''
    full_text = ''

    for i, page_layout in enumerate(extract_pages(filename)):
        if page_numbers is not None and i not in page_numbers:
            continue
        for element in page_layout:
            if isinstance(element, LTTextContainer):
                full_text += element.get_text() + '\n'

    lines = full_text.split('\n')

    # Merge lines into paragraphs:
    # - Lines longer than min_line_length are appended to the buffer.
    # - Lines ending with '-' have the hyphen stripped (word wrap).
    # - Short lines flush the buffer as a new paragraph.
    for text in lines:
        if len(text) >= min_line_length:
            buffer += (' ' + text) if not text.endswith('-') else text.strip('-')
        elif buffer:
            paragraphs.append(buffer)
            buffer = ''
    if buffer:
        paragraphs.append(buffer)

    return paragraphs


def split_text(paragraphs, chunk_size=800, overlap_size=200):
    """Split paragraphs into overlapping chunks for better context coverage.

    Args:
        paragraphs: List of paragraph strings.
        chunk_size: Target size of each chunk in characters (default 800).
        overlap_size: Overlap between consecutive chunks in characters (default 200).

    Returns:
        list: List of text chunk strings.
    """
    sentences = [s.strip() for p in paragraphs for s in sent_tokenize(p)]
    chunks = []
    i = 0
    while i < len(sentences):
        chunk = sentences[i]
        overlap = ''
        prev = i - 1
        # Build leading overlap from previous sentences
        while prev >= 0 and len(sentences[prev]) + len(overlap) <= overlap_size:
            overlap = sentences[prev] + ' ' + overlap
            prev -= 1
        chunk = overlap + chunk
        nxt = i + 1
        # Extend chunk forward until chunk_size is reached
        while nxt < len(sentences) and len(sentences[nxt]) + len(chunk) <= chunk_size:
            chunk = chunk + ' ' + sentences[nxt]
            nxt += 1
        chunks.append(chunk)
        i = nxt
    return chunks


def getParagraphs(filename, page_numbers, min_line_length):
    """Parse a Chinese PDF and return overlapping text chunks."""
    paragraphs = extract_text_from_pdf(filename, page_numbers, min_line_length)
    return split_text(paragraphs, 800, 200)


if __name__ == "__main__":
    paragraphs = getParagraphs(
        "../input/健康档案.pdf",
        page_numbers=None,  # None = all pages
        min_line_length=1
    )
    logger.info("Showing first 3 chunks:")
    logger.info(f"Chunk 1: {paragraphs[0]}")
    logger.info(f"Chunk 2: {paragraphs[2]}")
    logger.info(f"Chunk 3: {paragraphs[3]}")
