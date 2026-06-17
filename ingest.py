import os
import re
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DATA_FOLDER = "data"
CHROMA_PATH = "chroma_db"

NOISE_TOKENS = {
    "sa", "su", "m", "mo", "tu", "we", "w", "th", "fr", "f",
    "date", "description"
}


def is_noise_line(line, threshold=0.6):
    tokens = line.split()
    if not tokens:
        return True

    noise_count = 0
    for token in tokens:
        cleaned = token.strip().lower()
        if cleaned.isdigit() and 1 <= int(cleaned) <= 31:
            noise_count += 1
        elif cleaned in NOISE_TOKENS:
            noise_count += 1

    return (noise_count / len(tokens)) > threshold


def detect_academic_year(text):
    """
    Looks for a pattern like '2025-26' or '2026-27' anywhere in the
    document's own text and uses that as a label, so each chunk gets
    tagged with which academic year calendar it actually came from.
    """
    match = re.search(r"20\d{2}-\d{2}", text)
    if match:
        return f"AY {match.group()}"
    return "General Document"


all_chunks = []
all_metadatas = []

splitter = RecursiveCharacterTextSplitter(
    chunk_size=2500,
    chunk_overlap=300
)

for filename in os.listdir(DATA_FOLDER):
    if filename.endswith(".pdf"):
        path = os.path.join(DATA_FOLDER, filename)
        print("Reading:", filename)
        reader = PdfReader(path)

        file_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                lines = text.split("\n")
                clean_lines = [line for line in lines if not is_noise_line(line)]
                clean_text = " ".join(" ".join(clean_lines).split())
                file_text += clean_text + "\n"

        year_label = detect_academic_year(file_text)
        print(f"  -> Detected: {year_label}")

        file_chunks = splitter.split_text(file_text)

        for chunk in file_chunks:
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": filename,
                "year_label": year_label
            })

print(f"Total Chunks Created: {len(all_chunks)}")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_texts(
    texts=all_chunks,
    embedding=embeddings,
    metadatas=all_metadatas,
    persist_directory=CHROMA_PATH
)

vectorstore.persist()
print("Vector DB created successfully 🚀")