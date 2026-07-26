import fitz


def extract_text(pdf_path: str):
    """
    Extract text page by page from a PDF.

    Returns:
        [
            {
                "page": 1,
                "text": "..."
            },
            ...
        ]
    """

    document = fitz.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text().strip()

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text
                }
            )

    document.close()

    return pages