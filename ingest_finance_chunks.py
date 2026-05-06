import argparse
import os
from pathlib import Path

from milvus_client import MilvusFinanceClient


def split_text(text: str, max_chars: int = 800) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf = ""

    for p in paragraphs:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = f"{buf}\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf)
            buf = p

    if buf:
        chunks.append(buf)

    return chunks


def load_text_files(input_dir: str) -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    for root, _, names in os.walk(input_dir):
        for name in names:
            if name.lower().endswith(".txt"):
                file_path = os.path.join(root, name)
                with open(file_path, "r", encoding="utf-8") as f:
                    files.append((file_path, f.read()))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="财报文本分块并入库 Chroma")

    parser.add_argument("--input_dir", required=True, help="财报文本目录（txt）")
    parser.add_argument("--company_id", required=True, type=int, help="公司ID")
    parser.add_argument("--year", required=True, type=int, help="年份")
    args = parser.parse_args()

    Path("./vector_store").mkdir(parents=True, exist_ok=True)

    vector_store_dir = os.getenv("VECTOR_STORE_DIR", "./vector_store/chroma")

    client = MilvusFinanceClient(uri=vector_store_dir)


    docs = load_text_files(args.input_dir)
    chunks = []
    for _, text in docs:
        for chunk in split_text(text):
            chunks.append(
                {
                    "company_id": args.company_id,
                    "year": args.year,
                    "text": chunk,
                }
            )

    client.add_chunks(chunks)
    print(f"入库完成，总片段数: {len(chunks)}")


if __name__ == "__main__":
    main()
