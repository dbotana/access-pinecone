"""
Offline script to build and upload a corpus.npz from a folder of PDFs.

Usage:
    python scripts/build_corpus.py \
        --pdf-dir /path/to/pdfs \
        --repo owner/access-pinecone \
        --token ghp_xxx \
        --openai-key sk-xxx \
        [--chunk-size 3000] \
        [--dims 512] \
        [--dry-run]

Prerequisites:
    1. pip install openai numpy pypdf2 requests
    2. Create a GitHub Release in your repo (any tag, e.g. v0.1).
       No assets are needed at creation time.
"""

import argparse
import os
import pathlib
import sys
import tempfile

import numpy as np
import requests

try:
    import PyPDF2
except ImportError:
    print("ERROR: PyPDF2 not installed. Run: pip install pypdf2")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai not installed. Run: pip install openai")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Text utilities (mirrors streamlit_app.py logic)
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: pathlib.Path) -> str:
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ""
                text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            except Exception as e:
                text += f"\n--- Page {page_num + 1} (Error: {e}) ---\n"
    return text


def chunk_text(text: str, max_chars: int = 3000) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks = []
    words = text.split()
    current = ""
    for word in words:
        if len(current) + 1 + len(word) <= max_chars:
            current = current + (" " if current else "") + word
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# GitHub upload helpers (mirrors github_rag.py logic)
# ---------------------------------------------------------------------------

def _gh_headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }


def get_release_info(repo: str, token: str) -> tuple[int, int | None]:
    resp = requests.get(
        f"https://api.github.com/repos/{repo}/releases/latest",
        headers=_gh_headers(token),
        timeout=30,
    )
    if resp.status_code == 404:
        print(f"ERROR: No GitHub release found.\n"
              f"Create one at https://github.com/{repo}/releases/new then retry.")
        sys.exit(1)
    if resp.status_code in (401, 403):
        print(f"ERROR: GitHub token rejected ({resp.status_code}). "
              "Ensure the token has 'repo' scope.")
        sys.exit(1)
    resp.raise_for_status()
    release = resp.json()
    asset = next((a for a in release.get("assets", []) if a["name"] == "corpus.npz"), None)
    return release["id"], (asset["id"] if asset else None)


def delete_asset(repo: str, token: str, asset_id: int) -> None:
    resp = requests.delete(
        f"https://api.github.com/repos/{repo}/releases/assets/{asset_id}",
        headers=_gh_headers(token),
        timeout=30,
    )
    if resp.status_code != 204:
        print(f"WARNING: Could not delete old asset ({resp.status_code}): {resp.text}")


def upload_asset(repo: str, token: str, release_id: int, data: bytes) -> None:
    headers = {**_gh_headers(token), "Content-Type": "application/octet-stream"}
    resp = requests.post(
        f"https://uploads.github.com/repos/{repo}/releases/{release_id}/assets",
        params={"name": "corpus.npz"},
        headers=headers,
        data=data,
        timeout=300,
    )
    if resp.status_code == 422:
        # Asset appeared between our check and upload — delete and retry
        release_id2, asset_id2 = get_release_info(repo, token)
        if asset_id2:
            delete_asset(repo, token, asset_id2)
        resp = requests.post(
            f"https://uploads.github.com/repos/{repo}/releases/{release_id2}/assets",
            params={"name": "corpus.npz"},
            headers=headers,
            data=data,
            timeout=300,
        )
    if resp.status_code != 201:
        print(f"ERROR: Upload failed ({resp.status_code}): {resp.text}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build corpus.npz from PDFs and upload to a GitHub Release."
    )
    parser.add_argument("--pdf-dir", required=True, help="Folder of PDF files to embed")
    parser.add_argument("--repo", required=True, help="GitHub repo, e.g. owner/access-pinecone")
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN"), help="GitHub PAT (repo scope)")
    parser.add_argument("--openai-key", default=os.environ.get("OPENAI_API_KEY"), help="OpenAI API key")
    parser.add_argument("--chunk-size", type=int, default=3000)
    parser.add_argument("--dims", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true", help="Build corpus.npz locally, skip upload")
    args = parser.parse_args()

    if not args.token:
        print("ERROR: --token or GITHUB_TOKEN env var required.")
        sys.exit(1)
    if not args.openai_key:
        print("ERROR: --openai-key or OPENAI_API_KEY env var required.")
        sys.exit(1)

    pdf_dir = pathlib.Path(args.pdf_dir)
    if not pdf_dir.is_dir():
        print(f"ERROR: {pdf_dir} is not a directory.")
        sys.exit(1)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}")
        sys.exit(1)

    client = OpenAI(api_key=args.openai_key)

    all_embeddings: list[list[float]] = []
    all_texts: list[str] = []
    all_filenames: list[str] = []
    all_chunks: list[int] = []
    all_total_chunks: list[int] = []

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name} ...", end=" ", flush=True)
        try:
            text = extract_text_from_pdf(pdf_path)
            chunks = chunk_text(text, max_chars=args.chunk_size)
            total = len(chunks)

            for i, chunk in enumerate(chunks):
                chunk_clean = chunk.replace("\n", " ")
                resp = client.embeddings.create(
                    input=chunk_clean,
                    model="text-embedding-3-small",
                    dimensions=args.dims,
                )
                all_embeddings.append(resp.data[0].embedding)
                all_texts.append(chunk)
                all_filenames.append(pdf_path.name)
                all_chunks.append(i)
                all_total_chunks.append(total)

            print(f"{total} chunks")
        except Exception as e:
            print(f"FAILED: {e}")

    if not all_embeddings:
        print("No chunks produced — exiting.")
        sys.exit(1)

    embeddings_arr = np.array(all_embeddings, dtype=np.float32)

    output_path = pathlib.Path("corpus.npz")
    np.savez_compressed(
        str(output_path),
        embeddings=embeddings_arr,
        texts=np.array(all_texts, dtype=object),
        filenames=np.array(all_filenames, dtype=object),
        chunks=np.array(all_chunks, dtype=np.int32),
        total_chunks=np.array(all_total_chunks, dtype=np.int32),
    )
    n_chunks = embeddings_arr.shape[0]
    n_files = len(pdf_files)
    print(f"\nBuilt corpus.npz: {n_chunks} chunks from {n_files} file(s)")

    if args.dry_run:
        print("Dry run — skipping upload.")
        return

    print("Uploading to GitHub Release ...", end=" ", flush=True)
    release_id, asset_id = get_release_info(args.repo, args.token)
    if asset_id is not None:
        delete_asset(args.repo, args.token, asset_id)
    upload_asset(args.repo, args.token, release_id, output_path.read_bytes())
    print("done.")
    print(f"Uploaded corpus.npz: {n_chunks} chunks from {n_files} file(s)")


if __name__ == "__main__":
    main()
