import logging
import pathlib
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from openai import OpenAI

logger = logging.getLogger(__name__)

CACHE_PATH = pathlib.Path.home() / ".cache" / "access-pinecone" / "corpus.npz"


class GitHubRAG:
    def __init__(
        self,
        openai_api_key: str,
        github_token: str,
        repo: str,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-5-nano",
        embedding_dims: int = 512,
    ):
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.github_token = github_token
        self.repo = repo
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.embedding_dims = embedding_dims

        self.embeddings: np.ndarray = np.empty((0, embedding_dims), dtype=np.float32)
        self.texts: np.ndarray = np.array([], dtype=object)
        self.filenames: np.ndarray = np.array([], dtype=object)
        self.chunks: np.ndarray = np.array([], dtype=np.int32)
        self.total_chunks: np.ndarray = np.array([], dtype=np.int32)

        self._load_corpus()
        logger.info(
            f"GitHubRAG initialized: {self.embeddings.shape[0]} chunks, "
            f"model={llm_model}, dims={embedding_dims}"
        )

    # ------------------------------------------------------------------
    # Corpus I/O
    # ------------------------------------------------------------------

    def _load_corpus(self) -> None:
        """Load corpus from local cache or download from GitHub Release. Never raises."""
        try:
            if CACHE_PATH.exists():
                self._populate_from_npz(str(CACHE_PATH))
                logger.info(f"Corpus loaded from cache: {self.embeddings.shape[0]} chunks")
                return

            headers = {
                "Authorization": f"Bearer {self.github_token}",
                "Accept": "application/vnd.github+json",
            }
            url = f"https://api.github.com/repos/{self.repo}/releases/latest"
            resp = requests.get(url, headers=headers, timeout=30)

            if resp.status_code == 404:
                logger.info("No GitHub release found — corpus is empty.")
                return
            if resp.status_code != 200:
                logger.warning(f"GitHub API returned {resp.status_code} — corpus is empty.")
                return

            asset = next(
                (a for a in resp.json().get("assets", []) if a["name"] == "corpus.npz"),
                None,
            )
            if asset is None:
                logger.info("No corpus.npz asset in release — corpus is empty.")
                return

            download_resp = requests.get(asset["browser_download_url"], timeout=120)
            download_resp.raise_for_status()

            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_bytes(download_resp.content)
            self._populate_from_npz(str(CACHE_PATH))
            logger.info(f"Corpus downloaded and cached: {self.embeddings.shape[0]} chunks")

        except Exception as e:
            logger.warning(f"Could not load corpus (app will start empty): {e}")

    def _populate_from_npz(self, path: str) -> None:
        data = np.load(path, allow_pickle=True)
        self.embeddings = data["embeddings"].astype(np.float32)
        self.texts = data["texts"]
        self.filenames = data["filenames"]
        self.chunks = data["chunks"].astype(np.int32)
        self.total_chunks = data["total_chunks"].astype(np.int32)

    def _get_release_info(self) -> Tuple[int, Optional[int]]:
        """Return (release_id, corpus_asset_id_or_None). Raises RuntimeError on failure."""
        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
        }
        resp = requests.get(
            f"https://api.github.com/repos/{self.repo}/releases/latest",
            headers=headers,
            timeout=30,
        )
        if resp.status_code == 404:
            raise RuntimeError(
                f"No GitHub release found. Create one at https://github.com/{self.repo}/releases/new"
            )
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"GitHub token rejected ({resp.status_code}). "
                "Check github_token in secrets.toml — it needs 'repo' scope."
            )
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub API error {resp.status_code}: {resp.text}")

        release = resp.json()
        release_id = release["id"]
        asset = next(
            (a for a in release.get("assets", []) if a["name"] == "corpus.npz"),
            None,
        )
        return release_id, (asset["id"] if asset else None)

    def _delete_asset(self, asset_id: int) -> None:
        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
        }
        resp = requests.delete(
            f"https://api.github.com/repos/{self.repo}/releases/assets/{asset_id}",
            headers=headers,
            timeout=30,
        )
        if resp.status_code != 204:
            raise RuntimeError(f"Failed to delete old asset ({resp.status_code}): {resp.text}")

    def _upload_asset(self, release_id: int, data: bytes) -> None:
        headers = {
            "Authorization": f"Bearer {self.github_token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/octet-stream",
        }
        resp = requests.post(
            f"https://uploads.github.com/repos/{self.repo}/releases/{release_id}/assets",
            params={"name": "corpus.npz"},
            headers=headers,
            data=data,
            timeout=300,
        )
        if resp.status_code == 422:
            # Race condition: asset already exists — retry once after deletion
            release_id2, asset_id2 = self._get_release_info()
            if asset_id2:
                self._delete_asset(asset_id2)
            resp = requests.post(
                f"https://uploads.github.com/repos/{self.repo}/releases/{release_id2}/assets",
                params={"name": "corpus.npz"},
                headers=headers,
                data=data,
                timeout=300,
            )
        if resp.status_code != 201:
            raise RuntimeError(f"Asset upload failed ({resp.status_code}): {resp.text}")

    def _save_and_upload_corpus(self) -> None:
        """Serialize corpus to npz, upload to GitHub Release, update local cache. Raises on failure."""
        tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        tmp_path = pathlib.Path(tmp.name)
        tmp.close()

        try:
            np.savez_compressed(
                str(tmp_path),
                embeddings=self.embeddings,
                texts=self.texts,
                filenames=self.filenames,
                chunks=self.chunks,
                total_chunks=self.total_chunks,
            )

            release_id, asset_id = self._get_release_info()

            if asset_id is not None:
                self._delete_asset(asset_id)

            data = tmp_path.read_bytes()
            self._upload_asset(release_id, data)

            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(tmp_path), str(CACHE_PATH))
            logger.info(f"Corpus uploaded: {self.embeddings.shape[0]} chunks")

        except Exception:
            logger.error("Corpus upload failed", exc_info=True)
            raise
        finally:
            tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Embedding & search
    # ------------------------------------------------------------------

    def get_embedding(self, text: str) -> List[float]:
        text = text.replace("\n", " ")
        response = self.openai_client.embeddings.create(
            input=text,
            model=self.embedding_model,
            dimensions=self.embedding_dims,
        )
        return response.data[0].embedding

    def search_documents(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        try:
            if self.embeddings.shape[0] == 0:
                return []

            query_vec = np.array(self.get_embedding(query), dtype=np.float32)
            query_norm = float(np.linalg.norm(query_vec)) + 1e-10

            row_norms = np.linalg.norm(self.embeddings, axis=1)
            safe_norms = np.where(row_norms == 0, 1e-10, row_norms)
            scores = (self.embeddings @ query_vec) / (safe_norms * query_norm)

            top_indices = np.argsort(scores)[::-1][:top_k]

            return [
                {
                    "content": str(self.texts[i]),
                    "score": float(scores[i]),
                    "source": {
                        "file_name": str(self.filenames[i]),
                        "chunk": int(self.chunks[i]),
                        "total_chunks": int(self.total_chunks[i]),
                        "source_type": "PDF",
                        "score": float(scores[i]),
                    },
                }
                for i in top_indices
            ]
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return []

    def add_documents(
        self,
        texts: List[str],
        filenames: List[str],
        chunk_indices: List[int],
        total_chunks: List[int],
    ) -> None:
        """Embed new chunks, append to corpus, and upload updated corpus to GitHub Release."""
        new_vecs = np.array(
            [self.get_embedding(t) for t in texts], dtype=np.float32
        )

        self.embeddings = (
            np.concatenate([self.embeddings, new_vecs], axis=0)
            if self.embeddings.shape[0] > 0
            else new_vecs
        )
        self.texts = np.concatenate([self.texts, np.array(texts, dtype=object)])
        self.filenames = np.concatenate([self.filenames, np.array(filenames, dtype=object)])
        self.chunks = np.concatenate(
            [self.chunks, np.array(chunk_indices, dtype=np.int32)]
        )
        self.total_chunks = np.concatenate(
            [self.total_chunks, np.array(total_chunks, dtype=np.int32)]
        )

        self._save_and_upload_corpus()

    # ------------------------------------------------------------------
    # LLM response generation (verbatim from PineconeRAG)
    # ------------------------------------------------------------------

    def get_model_config(self, model: str) -> dict:
        model_configs = {
            "gpt-5-nano": {
                "supports_temperature": True,
                "token_parameter": "max_completion_tokens",
                "endpoint": "chat/completions",
                "description": "✅ Full chat features",
            },
            "gpt-4o-mini-search-preview": {
                "supports_temperature": False,
                "token_parameter": "max_tokens",
                "endpoint": "chat/completions",
                "description": "🔍 Search the internet for additional sources",
            },
            "o4-mini": {
                "supports_temperature": True,
                "token_parameter": "max_completion_tokens",
                "endpoint": "chat/completions",
                "description": "⚡ Reasoning model for complex questions",
            },
            "o4-mini-deep-research": {
                "supports_temperature": True,
                "token_parameter": "max_tokens",
                "endpoint": "responses",
                "description": "🔬 Research model for generating long text outputs",
            },
        }
        return model_configs.get(
            model,
            {
                "supports_temperature": True,
                "token_parameter": "max_completion_tokens",
                "endpoint": "chat/completions",
                "description": "❓ Unknown model",
            },
        )

    def generate_response(
        self, query: str, documents: List[Dict], chat_history: List = None
    ) -> Dict[str, Any]:
        try:
            context = "\n\n".join(
                [
                    f"Document {i+1} (Score: {doc['score']:.3f}):\n{doc['content']}"
                    for i, doc in enumerate(documents)
                ]
            )

            config = self.get_model_config(self.llm_model)

            system_content = """You are a helpful assistant specializing in disability science research.
Use the provided context to answer questions about disability data, research, employment,
education, and related topics. If the information isn't in the context, say so clearly."""

            messages = [{"role": "system", "content": system_content}]

            if chat_history:
                for msg in chat_history[-10:]:
                    messages.append(msg)

            messages.append(
                {
                    "role": "user",
                    "content": f"""Context from disability science documents:

{context}

Question: {query}

Please answer based on the provided context.""",
                }
            )

            if config["endpoint"] == "responses":
                full_prompt = f"{system_content}\n\nContext: {context}\n\nQuestion: {query}"
                try:
                    request_params = {
                        "model": self.llm_model,
                        "prompt": full_prompt,
                        config["token_parameter"]: 1500,
                    }
                    if self.llm_model == "gpt-5-nano":
                        request_params["temperature"] = 1
                    elif config["supports_temperature"]:
                        request_params["temperature"] = 0.1
                    response = self.openai_client.responses.create(**request_params)
                    response_content = response.choices[0].text
                except AttributeError:
                    request_params = {
                        "model": self.llm_model,
                        "prompt": full_prompt,
                        config["token_parameter"]: 1500,
                    }
                    if self.llm_model == "gpt-5-nano":
                        request_params["temperature"] = 1
                    elif config["supports_temperature"]:
                        request_params["temperature"] = 0.1
                    response = self.openai_client.completions.create(**request_params)
                    response_content = response.choices[0].text
            else:
                request_params = {
                    "model": self.llm_model,
                    "messages": messages,
                    config["token_parameter"]: 1500,
                }
                if self.llm_model == "gpt-5-nano":
                    request_params["temperature"] = 1
                elif config["supports_temperature"]:
                    request_params["temperature"] = 0.1
                response = self.openai_client.chat.completions.create(**request_params)
                response_content = response.choices[0].message.content

            return {
                "response": response_content,
                "sources": [doc["source"] for doc in documents],
                "total_documents": len(documents),
            }

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "response": f"Error generating response: {str(e)}",
                "sources": [],
                "total_documents": 0,
            }

    def chat(
        self, query: str, chat_history: List = None, top_k: int = 20
    ) -> Dict[str, Any]:
        is_specific_query = any(
            keyword in query.lower()
            for keyword in ["first", "name", "title", "list", "which"]
        )

        search_k = min(50, top_k * 3) if is_specific_query else top_k

        documents = self.search_documents(query, search_k)

        if is_specific_query and "JPED" in query:
            volume_match = re.search(r"JPED[_\s]*(\d+)[_\s]*(\d+)", query)
            if volume_match:
                additional_query = (
                    f"table of contents volume {volume_match.group(1)} "
                    f"issue {volume_match.group(2)}"
                )
                additional_docs = self.search_documents(additional_query, 10)
                seen_chunks = set()
                combined_docs = []
                for doc in documents + additional_docs:
                    key = (doc["source"]["file_name"], doc["source"]["chunk"])
                    if key not in seen_chunks:
                        combined_docs.append(doc)
                        seen_chunks.add(key)
                documents = combined_docs[:search_k]

        return self.generate_response(query, documents, chat_history)
