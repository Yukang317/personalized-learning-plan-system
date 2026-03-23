"""
检索层：双路召回策略
第一路：标签过滤（按领域、难度、标签筛选）
第二路：向量检索（语义相似度匹配）
最终：最大最小距离算法确保种群多样性
"""
import numpy as np
from typing import List, Dict, Tuple
from .knowledge_base import KnowledgeBase
from .user_profile import UserProfile


class DualRetriever:
    """双路召回检索器"""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def retrieve(self, profile: UserProfile, top_k: int = 20) -> List[Dict]:
        """执行双路召回，返回候选学习模块集合"""
        # ── 第一路：标签过滤 ──
        tag_results = self._tag_filter(profile)

        # ── 第二路：向量检索 ──
        vector_results = self._vector_search(profile, top_k)

        # ── 合并去重 ──
        merged = self._merge_results(tag_results, vector_results)

        # ── 过滤已掌握模块 ──
        if profile.known_modules:
            known_set = set(profile.known_modules)
            merged = [m for m in merged if m["id"] not in known_set]

        # ── 最大最小距离选择 ──
        selected = self._maxmin_selection(merged, k=min(top_k, len(merged)))

        return selected

    def _tag_filter(self, profile: UserProfile) -> List[Dict]:
        """第一路：标签过滤"""
        # 难度范围：当前水平及以下一个级别
        diff_order = ["入门", "中级", "进阶", "高级"]
        try:
            idx = diff_order.index(profile.current_level)
        except ValueError:
            idx = 0
        allowed_diff = diff_order[: min(idx + 2, len(diff_order))]

        results = self.kb.tag_filter(
            domain=profile.target_domain if profile.target_domain else None,
            difficulty=allowed_diff,
        )
        return results

    def _vector_search(self, profile: UserProfile, top_k: int) -> List[Dict]:
        """第二路：向量语义检索"""
        query = profile.to_search_query()
        return self.kb.vector_search(query, top_k=top_k)

    def _merge_results(self, list_a: List[Dict], list_b: List[Dict]) -> List[Dict]:
        """合并两个结果列表，去重"""
        seen = set()
        merged = []
        for m in list_a + list_b:
            if m["id"] not in seen:
                seen.add(m["id"])
                merged.append(m)
        return merged

    def _maxmin_selection(self, modules: List[Dict], k: int = 10) -> List[Dict]:
        """
        最大最小距离算法 (Max-Min Distance)
        从候选集中挑选 K 个彼此差异最大的模块，保证种群多样性。
        """
        if len(modules) <= k:
            return modules

        # 构造特征向量（基于 tag overlap 的简单距离度量）
        n = len(modules)
        tag_sets = [set(m.get("tags", [])) for m in modules]

        # 计算 Jaccard 距离矩阵
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                union = tag_sets[i] | tag_sets[j]
                if union:
                    jaccard_sim = len(tag_sets[i] & tag_sets[j]) / len(union)
                else:
                    jaccard_sim = 0
                dist = 1 - jaccard_sim
                dist_matrix[i][j] = dist
                dist_matrix[j][i] = dist

        # 贪心最大最小选择
        selected_indices = [0]  # 从第一个开始
        min_dists = dist_matrix[0].copy()

        for _ in range(k - 1):
            # 找到离已选集合最远的点
            candidates = [i for i in range(n) if i not in selected_indices]
            if not candidates:
                break
            best = max(candidates, key=lambda i: min_dists[i])
            selected_indices.append(best)
            # 更新最小距离
            for i in range(n):
                min_dists[i] = min(min_dists[i], dist_matrix[best][i])

        return [modules[i] for i in selected_indices]

    def build_initial_population(
        self, profile: UserProfile, pop_size: int = 20
    ) -> List[List[Dict]]:
        """
        为遗传算法构建初始种群。
        每个个体是一个学习模块序列（即一条学习路径）。
        """
        candidates = self.retrieve(profile, top_k=max(pop_size * 2, 30))

        if not candidates:
            return []

        # 按前置知识关系排序，生成合理的初始路径
        population = []

        # 个体 1：按难度排序的路径
        sorted_by_diff = sorted(
            candidates,
            key=lambda m: {"入门": 0, "中级": 1, "进阶": 2, "高级": 3}.get(m["difficulty"], 99),
        )
        population.append(sorted_by_diff[: self._estimate_plan_length(profile)])

        # 其余个体：随机打乱生成变体
        for i in range(pop_size - 1):
            arr = candidates.copy()
            np.random.shuffle(arr)
            plan_len = self._estimate_plan_length(profile) + np.random.randint(-2, 3)
            plan_len = max(3, min(plan_len, len(arr)))
            population.append(arr[:plan_len])

        return population

    def _estimate_plan_length(self, profile: UserProfile) -> int:
        """根据用户可用时间估计计划包含的模块数"""
        total_hours = profile.total_available_hours
        avg_module_hours = 50
        return max(4, min(int(total_hours / avg_module_hours), 12))
