from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter


class NoOpTextSplitter(TextSplitter):
    def split_text(self, text: str):
        return [text]

    def split_documents(self, documents: list[Document]) -> list[Document]:
        return documents
