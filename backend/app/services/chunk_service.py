from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


def chunk_text(pages):
    """
    Split each page into chunks while preserving metadata.

    Args:
        pages: [
            {
                "page": 1,
                "text": "..."
            },
            ...
        ]

    Returns:
        [
            {
                "text": "...",
                "page": 1,
                "chunk_id": 0
            },
            ...
        ]
    """

    chunks = []
    chunk_id = 0

    for page in pages:

        page_chunks = splitter.split_text(page["text"])

        for chunk in page_chunks:

            chunks.append({
                "text": chunk,
                "page": page["page"],
                "chunk_id": chunk_id
            })

            chunk_id += 1

    return chunks