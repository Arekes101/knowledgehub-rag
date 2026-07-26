from pathlib import Path
import json


class RegistryService:

    def __init__(self):

        self.registry_dir = Path("vector_store")
        self.registry_dir.mkdir(exist_ok=True)

        self.registry_path = self.registry_dir / "registry.json"

        if not self.registry_path.exists():
            self.save([])

    # -------------------------
    # Load Registry
    # -------------------------

    def load(self):

        with open(self.registry_path, "r") as f:
            return json.load(f)

    # -------------------------
    # Save Registry
    # -------------------------

    def save(self, registry):

        with open(self.registry_path, "w") as f:
            json.dump(registry, f, indent=4)

    # -------------------------
    # Check Duplicate
    # -------------------------

    def document_exists(self, filename):

        registry = self.load()

        return any(
            doc["filename"] == filename
            for doc in registry
        )

    # -------------------------
    # Add Document
    # -------------------------

    def add_document(
        self,
        filename,
        pages,
        chunks
    ):

        registry = self.load()

        registry.append({
            "filename": filename,
            "pages": pages,
            "chunks": chunks
        })

        self.save(registry)

    # -------------------------
    # List Documents
    # -------------------------

    def list_documents(self):

        return self.load()

    def remove_document(self, filename: str):
        """
        Remove a document from the registry.
        """

        registry = self.load()

        registry = [
            document
            for document in registry
            if document["filename"] != filename
        ]

        self.save(registry)