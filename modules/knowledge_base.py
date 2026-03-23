"""
数据层：知识库构建与向量化
负责学习模块的加载、结构化存储、文本嵌入和向量检索。
"""
import json
import os
import hashlib
import numpy as np
from typing import List, Dict, Optional


class KnowledgeBase:
    """学习计划知识库 — 支持向量检索与元数据过滤"""

    def __init__(self, data_path: str = "data/learning_plans.json"):
        self.data_path = data_path
        self.modules: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self._model = None
        self._chroma_client = None
        self._collection = None

    # ── 嵌入模型 ──────────────────────────────────────────────
    def _get_model(self):
        """延迟加载 sentence-transformers 模型"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            # 使用轻量级多语言模型，中文效果好
            self._model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        return self._model

    # ── 数据加载 ──────────────────────────────────────────────
    def load_modules(self) -> List[Dict]:
        """从 JSON 文件加载学习模块"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"知识库文件不存在: {self.data_path}")
        with open(self.data_path, "r", encoding="utf-8") as f:
            self.modules = json.load(f)
        print(f"✅ 已加载 {len(self.modules)} 个学习模块")
        return self.modules

    # ── 向量化 & 索引 ────────────────────────────────────────
    def build_index(self):
        """构建 ChromaDB 向量索引"""
        import chromadb

        if not self.modules:
            self.load_modules()

        # 为每个模块构造检索文本
        texts = []
        for m in self.modules:
            text = f"{m['title']} {m['description']} {' '.join(m['tags'])} {m['domain']}"
            texts.append(text)

        # 生成嵌入向量
        model = self._get_model()
        self.embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

        # 初始化 ChromaDB（内存模式）
        self._chroma_client = chromadb.Client()
        # 如果 collection 已存在则先删除
        try:
            self._chroma_client.delete_collection("learning_modules")
        except Exception:
            pass
        self._collection = self._chroma_client.create_collection(
            name="learning_modules",
            metadata={"hnsw:space": "cosine"}
        )

        # 批量写入
        ids = [m["id"] for m in self.modules]
        metadatas = [
            {
                "domain": m["domain"],
                "difficulty": m["difficulty"],
                "duration_hours": str(m["duration_hours"]),
                "tags": ",".join(m["tags"]),
            }
            for m in self.modules
        ]
        self._collection.add(
            ids=ids,
            embeddings=self.embeddings.tolist(),
            metadatas=metadatas,
            documents=texts,
        )
        print(f"✅ 向量索引构建完成，共 {len(ids)} 条记录")

    # ── 语义检索 ──────────────────────────────────────────────
    def vector_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """根据查询文本进行语义相似度检索"""
        if self._collection is None:
            self.build_index()

        model = self._get_model()
        query_embedding = model.encode([query], normalize_embeddings=True).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, len(self.modules)),
            include=["distances", "metadatas", "documents"]
        )

        found = []
        for i, mid in enumerate(results["ids"][0]):
            module = self._get_module_by_id(mid)
            if module:
                score = 1 - results["distances"][0][i]  # cosine similarity
                found.append({**module, "relevance_score": round(score, 4)})
        return found

    # ── 标签过滤 ──────────────────────────────────────────────
    def tag_filter(
        self,
        domain: Optional[str] = None,
        difficulty: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> List[Dict]:
        """根据标签和元数据过滤学习模块"""
        results = self.modules[:]
        if domain:
            results = [m for m in results if m["domain"] == domain]
        if difficulty:
            diff_order = {"入门": 0, "中级": 1, "进阶": 2, "高级": 3}
            allowed = set()
            for d in difficulty:
                allowed.add(d)
            results = [m for m in results if m["difficulty"] in allowed]
        if tags:
            tag_set = set(tags)
            results = [m for m in results if tag_set & set(m["tags"])]
        return results

    # ── 工具方法 ──────────────────────────────────────────────
    def _get_module_by_id(self, module_id: str) -> Optional[Dict]:
        for m in self.modules:
            if m["id"] == module_id:
                return m
        return None

    def get_all_domains(self) -> List[str]:
        return sorted(set(m["domain"] for m in self.modules))

    def get_all_difficulties(self) -> List[str]:
        return sorted(set(m["difficulty"] for m in self.modules), key=lambda d: {"入门": 0, "中级": 1, "进阶": 2, "高级": 3}.get(d, 99))

    def get_modules_by_ids(self, ids: List[str]) -> List[Dict]:
        return [m for m in self.modules if m["id"] in ids]
