import pickle
import logging
import numpy as np
import faiss
import os
import tempfile
import shutil
import re
from typing import List, Tuple
from openai import OpenAI
from zhipuai import ZhipuAI
from app.config import settings

logger = logging.getLogger("RAG")

class RAGEngine:
    def __init__(self):
        self.llm_client = OpenAI(
            api_key=settings.ZHIPU_API_KEY,
            base_url=settings.OPENAI_BASE_URL
        )
        self.embed_client = ZhipuAI(api_key=settings.ZHIPU_API_KEY)
        
        self.index = None
        self.chunks = []
        self._load_index()

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        try:
            response = self.embed_client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=texts
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"Embedding API Error: {e}")
            raise e

    def _split_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        text = re.sub(r'\s+', ' ', text).strip()
        if not text:
            return []

        # Regex for splitting: Chinese period/exclamation/question + English . ! ? + Newline
        pattern = r'([\u3002\uff01\uff1f\.\!\?\n])'
        
        sentences = re.split(pattern, text)
        chunks = []
        current_chunk = ""
        
        for part in sentences:
            if len(current_chunk) + len(part) < chunk_size:
                current_chunk += part
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = part
        
        if current_chunk:
            chunks.append(current_chunk)
            
        return chunks

    def add_document(self, filename: str, content: str) -> int:
        print(f"\n[DEBUG] Processing: {filename}")
        print(f"[DEBUG] Content Preview: {content[:50]}...\n")

        chunks = self._split_text(content)
        if not chunks:
            return 0
            
        logger.info(f"Processing {filename}, split into {len(chunks)} chunks...")
        
        batch_size = 10
        all_embeddings = []
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            embeddings = self._get_embeddings(batch)
            all_embeddings.extend(embeddings)
            
        vectors = np.array(all_embeddings).astype('float32')
        
        if self.index is None:
            self.index = faiss.IndexFlatL2(settings.EMBEDDING_DIM)
            
        self.index.add(vectors)
        self.chunks.extend(chunks)
        self._save_index_atomic()
        return len(chunks)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        if not self.index or self.index.ntotal == 0:
            return []
            
        query_vec = np.array(self._get_embeddings([query])).astype('float32')
        distances, indices = self.index.search(query_vec, top_k)
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.chunks) and idx >= 0:
                results.append((self.chunks[idx], float(dist)))
        return results

    def chat(self, query: str) -> dict:
        contexts = self.search(query)
        if not contexts:
            return {"answer": "No relevant info found.", "contexts": []}

        context_str = "\n".join([f"- {c[0]}" for c in contexts])
        
        system_prompt = f"""You are a helpful assistant.
Answer based strictly on the Reference Materials.

[Reference Materials]
{context_str}
"""
        try:
            response = self.llm_client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.3
            )
            return {
                "answer": response.choices[0].message.content,
                "contexts": [c[0] for c in contexts]
            }
        except Exception as e:
            logger.error(f"LLM Error: {e}")
            return {"answer": "Service Error.", "contexts": []}

    def _save_index_atomic(self):
        tmp_dir = tempfile.mkdtemp()
        try:
            tmp_idx = os.path.join(tmp_dir, "index")
            tmp_meta = os.path.join(tmp_dir, "meta")
            faiss.write_index(self.index, tmp_idx)
            with open(tmp_meta, 'wb') as f:
                pickle.dump(self.chunks, f)
            shutil.move(tmp_idx, str(settings.INDEX_FILE))
            shutil.move(tmp_meta, str(settings.METADATA_FILE))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _load_index(self):
        if settings.INDEX_FILE.exists() and settings.METADATA_FILE.exists():
            try:
                self.index = faiss.read_index(str(settings.INDEX_FILE))
                with open(settings.METADATA_FILE, 'rb') as f:
                    self.chunks = pickle.load(f)
            except Exception:
                self.index = None
                self.chunks = []