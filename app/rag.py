import pickle
import logging
import hashlib
import time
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
        # documents 是文档级元数据列表，每个元素是一个 dict：
        # {
        #   "filename": 文件名,
        #   "upload_time": 上传时间(字符串),
        #   "chunk_count": 该文档切出的片段数,
        #   "hash": 文件内容的 sha256,
        #   "chunks": 该文档的片段文本列表,
        #   "vectors": 该文档每个片段对应的向量(二维 list, 用于删除时重建索引)
        # }
        self.documents = []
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
        pattern = r'([。！？\.\!\?\n])'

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

    @property
    def chunks(self) -> List[str]:
        # 把所有文档的片段平铺成一个列表。
        # 顺序必须和 FAISS 索引里向量的顺序一致：按 documents 顺序依次展开。
        # 保留这个属性是为了兼容原有 search/health 等代码对 self.chunks 的引用。
        flat = []
        for doc in self.documents:
            flat.extend(doc["chunks"])
        return flat

    @staticmethod
    def _content_hash(content: str) -> str:
        # 用内容的 sha256 做去重指纹，对 utf-8 编码后的字节做哈希。
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def find_by_hash(self, content_hash: str):
        # 按内容 hash 查已入库文档，命中返回该文档元数据，否则返回 None。
        for doc in self.documents:
            if doc["hash"] == content_hash:
                return doc
        return None

    def add_document(self, filename: str, content: str) -> dict:
        # 返回一个 dict，告诉调用方结果：
        # {"status": "success"/"duplicate", "chunks_added": n, "filename": ...}
        print(f"\n[DEBUG] Processing: {filename}")
        print(f"[DEBUG] Content Preview: {content[:50]}...\n")

        content_hash = self._content_hash(content)

        # 去重：内容 hash 已存在则直接跳过，不重复入库。
        existing = self.find_by_hash(content_hash)
        if existing is not None:
            logger.info(f"Skip duplicate: {filename} (same hash as {existing['filename']})")
            return {
                "status": "duplicate",
                "chunks_added": 0,
                "filename": existing["filename"]
            }

        chunks = self._split_text(content)
        if not chunks:
            return {"status": "success", "chunks_added": 0, "filename": filename}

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

        # 记录文档级元数据。vectors 转成普通 list 存进去，
        # 删除文档时可以用剩余文档的向量重建索引，无需再调用 embedding API。
        upload_time = time.strftime("%Y-%m-%d %H:%M:%S")
        self.documents.append({
            "filename": filename,
            "upload_time": upload_time,
            "chunk_count": len(chunks),
            "hash": content_hash,
            "chunks": chunks,
            "vectors": vectors.tolist()
        })

        self._save_index_atomic()
        return {"status": "success", "chunks_added": len(chunks), "filename": filename}

    def list_documents(self) -> List[dict]:
        # 返回文档列表，不带 chunks/vectors 这种大字段，只给前端展示需要的元数据。
        result = []
        for doc in self.documents:
            result.append({
                "filename": doc["filename"],
                "upload_time": doc["upload_time"],
                "chunk_count": doc["chunk_count"],
                "hash": doc["hash"]
            })
        return result

    def delete_document(self, filename: str) -> bool:
        # 按文件名删除文档及其向量。删除后重建 FAISS 索引（用剩余文档的向量）。
        # 删除成功返回 True，没找到返回 False。
        target_index = -1
        for i, doc in enumerate(self.documents):
            if doc["filename"] == filename:
                target_index = i
                break

        if target_index == -1:
            return False

        # 从元数据里移除该文档
        del self.documents[target_index]

        # 用剩余文档的向量重建索引
        self._rebuild_index()
        self._save_index_atomic()

        # 顺便删掉磁盘上的原始 txt 文件（如果存在）
        doc_path = settings.DOCS_DIR / filename
        try:
            if doc_path.exists():
                doc_path.unlink()
        except Exception as e:
            logger.error(f"Delete file failed: {e}")

        return True

    def _rebuild_index(self):
        # 用 self.documents 里所有向量重建 FAISS 索引。
        # 没有任何文档时把 index 置空。
        all_vectors = []
        for doc in self.documents:
            all_vectors.extend(doc["vectors"])

        if not all_vectors:
            self.index = None
            return

        vectors = np.array(all_vectors).astype('float32')
        self.index = faiss.IndexFlatL2(settings.EMBEDDING_DIM)
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        if not self.index or self.index.ntotal == 0:
            return []

        # 平铺所有片段，下标要和索引里向量顺序一致
        flat_chunks = self.chunks

        query_vec = np.array(self._get_embeddings([query])).astype('float32')
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(flat_chunks) and idx >= 0:
                results.append((flat_chunks[idx], float(dist)))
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
            tmp_meta = os.path.join(tmp_dir, "meta")
            # metadata 里保存的是文档级结构（documents）
            with open(tmp_meta, 'wb') as f:
                pickle.dump(self.documents, f)
            shutil.move(tmp_meta, str(settings.METADATA_FILE))

            # 索引可能为空（所有文档都被删了），为空时删掉磁盘上的索引文件
            if self.index is not None:
                tmp_idx = os.path.join(tmp_dir, "index")
                faiss.write_index(self.index, tmp_idx)
                shutil.move(tmp_idx, str(settings.INDEX_FILE))
            else:
                if settings.INDEX_FILE.exists():
                    settings.INDEX_FILE.unlink()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _load_index(self):
        if not settings.METADATA_FILE.exists():
            return

        try:
            with open(settings.METADATA_FILE, 'rb') as f:
                data = pickle.load(f)
        except Exception:
            self.index = None
            self.documents = []
            return

        # 兼容旧格式：旧 metadata.pkl 是一个 list[str]（平铺的片段）。
        # 新格式是 list[dict]（文档级元数据）。
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            self.documents = data
        elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], str):
            # 旧数据迁移：没有逐文档信息，整体当成一个 "legacy" 文档。
            # 注意旧格式没有存向量，无法支持后续删除时重建，
            # 这里直接读旧的 faiss.index，向量字段留空。
            logger.warning("Migrating legacy metadata (flat chunk list) into single legacy document.")
            self.documents = [{
                "filename": "legacy_documents",
                "upload_time": "unknown",
                "chunk_count": len(data),
                "hash": "legacy",
                "chunks": data,
                "vectors": []
            }]
        else:
            self.documents = []

        # 读取 FAISS 索引
        if settings.INDEX_FILE.exists():
            try:
                self.index = faiss.read_index(str(settings.INDEX_FILE))
            except Exception:
                self.index = None
