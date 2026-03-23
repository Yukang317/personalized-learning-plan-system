"""
进化层：遗传算法驱动的学习计划生成引擎
核心模块 — 通过选择、交叉、变异迭代优化学习路径。
"""
import random
import numpy as np
from typing import List, Dict, Tuple, Callable
from .user_profile import UserProfile


class GeneticEngine:
    """遗传算法引擎"""

    DIFF_ORDER = {"入门": 0, "中级": 1, "进阶": 2, "高级": 3}

    def __init__(
        self,
        profile: UserProfile,
        population: List[List[Dict]],
        pop_size: int = 30,
        generations: int = 40,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.15,
        elite_count: int = 3,
        tournament_size: int = 3,
    ):
        self.profile = profile
        self.population = population
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_count = elite_count
        self.tournament_size = tournament_size

        # 所有可用模块（变异素材池）
        self._module_pool: List[Dict] = []
        # 适应度历史
        self.fitness_history: List[Dict] = []

    def set_module_pool(self, pool: List[Dict]):
        """设置变异操作可用的模块素材池"""
        self._module_pool = pool

    # ══════════════════════════════════════════════════════════
    # 适应度函数
    # ══════════════════════════════════════════════════════════
    def fitness(self, individual: List[Dict]) -> float:
        """
        综合适应度评分 = 加权求和
          - 难度匹配度
          - 时长契合度
          - 领域覆盖度
          - 资源偏好吻合度
          - 前置知识冲突惩罚
        """
        if not individual:
            return 0.0

        p = self.profile

        # 1. 难度匹配度 (0~1)
        score_diff = self._difficulty_match(individual)

        # 2. 时长契合度 (0~1)
        score_dur = self._duration_fit(individual)

        # 3. 领域覆盖度 (0~1)
        score_cov = self._coverage_score(individual)

        # 4. 资源偏好吻合度 (0~1)
        score_pref = self._preference_match(individual)

        # 5. 前置知识冲突惩罚 (0~1, 1=无冲突)
        score_prereq = self._prerequisite_score(individual)

        total = (
            p.weight_difficulty * score_diff
            + p.weight_duration * score_dur
            + p.weight_coverage * score_cov
            + p.weight_preference * score_pref
            + p.weight_prerequisite * score_prereq
        )
        return total

    def _difficulty_match(self, ind: List[Dict]) -> float:
        """难度应从低到高递进，匹配用户当前水平"""
        if not ind:
            return 0
        user_level = self.DIFF_ORDER.get(self.profile.current_level, 0)
        scores = []
        for i, m in enumerate(ind):
            m_level = self.DIFF_ORDER.get(m["difficulty"], 0)
            # 理想情况：开始 ≈ 用户水平，结束略高
            ideal = user_level + (i / max(len(ind) - 1, 1)) * 1.5
            diff = abs(m_level - ideal)
            scores.append(max(0, 1 - diff / 3))
        return np.mean(scores)

    def _duration_fit(self, ind: List[Dict]) -> float:
        """计划总时长与用户可用时间的契合度"""
        total_hours = sum(m["duration_hours"] for m in ind)
        available = self.profile.total_available_hours
        if available == 0:
            return 0.5
        ratio = total_hours / available
        if 0.7 <= ratio <= 1.1:
            return 1.0
        elif ratio < 0.7:
            return 0.5 + ratio / 1.4  # 偏短，部分利用
        else:
            return max(0, 1 - (ratio - 1.1) * 2)  # 偏长，惩罚

    def _coverage_score(self, ind: List[Dict]) -> float:
        """领域覆盖度：模块所属领域是否覆盖用户目标"""
        target = self.profile.target_domain
        if not target:
            return 0.7
        covered = sum(1 for m in ind if m["domain"] == target)
        return min(1.0, covered / max(len(ind) * 0.6, 1))

    def _preference_match(self, ind: List[Dict]) -> float:
        """资源类型与用户偏好的吻合度"""
        pref = self.profile.learning_preference
        if not pref:
            return 0.7
        match = sum(1 for m in ind if m.get("resource_type") == pref)
        return match / len(ind) if ind else 0

    def _prerequisite_score(self, ind: List[Dict]) -> float:
        """前置知识冲突检查：前置模块应出现在当前模块之前"""
        if len(ind) <= 1:
            return 1.0
        id_order = {m["id"]: i for i, m in enumerate(ind)}
        violations = 0
        total_deps = 0
        for m in ind:
            for prereq in m.get("prerequisites", []):
                total_deps += 1
                if prereq in id_order:
                    # 前置必须在前
                    if id_order[prereq] >= id_order[m["id"]]:
                        violations += 1
                # 如果前置不在计划中也不算冲突（可能已掌握）
        if total_deps == 0:
            return 1.0
        return 1 - violations / total_deps

    # ══════════════════════════════════════════════════════════
    # 遗传算子
    # ══════════════════════════════════════════════════════════
    def _tournament_select(self, pop_with_fitness: List[Tuple]) -> List[Dict]:
        """锦标赛选择"""
        candidates = random.sample(pop_with_fitness, min(self.tournament_size, len(pop_with_fitness)))
        winner = max(candidates, key=lambda x: x[1])
        return winner[0].copy()

    def _crossover(self, parent1: List[Dict], parent2: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """交叉操作：单点交叉 + 模块级交叉混合"""
        if len(parent1) < 2 or len(parent2) < 2:
            return parent1.copy(), parent2.copy()

        if random.random() < 0.5:
            # 单点交叉
            pt1 = random.randint(1, len(parent1) - 1)
            pt2 = random.randint(1, len(parent2) - 1)
            child1 = parent1[:pt1] + [m for m in parent2[pt2:] if m["id"] not in {x["id"] for x in parent1[:pt1]}]
            child2 = parent2[:pt2] + [m for m in parent1[pt1:] if m["id"] not in {x["id"] for x in parent2[:pt2]}]
        else:
            # 模块级交叉：从两个父代中随机抽取模块组成子代
            all_modules = parent1 + parent2
            seen = set()
            unique = []
            for m in all_modules:
                if m["id"] not in seen:
                    seen.add(m["id"])
                    unique.append(m)
            random.shuffle(unique)
            mid = len(unique) // 2
            child1 = unique[:mid]
            child2 = unique[mid:]

        return child1, child2

    def _mutate(self, individual: List[Dict]) -> List[Dict]:
        """变异操作：随机插入/删除/替换模块"""
        if not self._module_pool:
            return individual

        ind = individual.copy()
        op = random.choice(["insert", "delete", "replace"])

        if op == "insert" and len(ind) < 15:
            # 随机插入一个新模块
            candidates = [m for m in self._module_pool if m["id"] not in {x["id"] for x in ind}]
            if candidates:
                new_mod = random.choice(candidates)
                pos = random.randint(0, len(ind))
                ind.insert(pos, new_mod)

        elif op == "delete" and len(ind) > 3:
            # 随机删除一个模块
            pos = random.randint(0, len(ind) - 1)
            ind.pop(pos)

        elif op == "replace" and ind and self._module_pool:
            # 随机替换一个模块
            candidates = [m for m in self._module_pool if m["id"] not in {x["id"] for x in ind}]
            if candidates:
                pos = random.randint(0, len(ind) - 1)
                ind[pos] = random.choice(candidates)

        return ind

    # ══════════════════════════════════════════════════════════
    # 主进化循环
    # ══════════════════════════════════════════════════════════
    def evolve(self, progress_callback: Callable = None) -> Tuple[List[Dict], float]:
        """
        执行遗传算法进化。
        返回 (最优个体, 最优适应度)。
        """
        if not self.population:
            return [], 0.0

        # 初始化
        pop = self.population[:self.pop_size]
        while len(pop) < self.pop_size and self._module_pool:
            arr = random.sample(self._module_pool, min(6, len(self._module_pool)))
            pop.append(arr)

        best_ever = None
        best_ever_fitness = -1

        for gen in range(self.generations):
            # 计算适应度
            pop_with_fitness = [(ind, self.fitness(ind)) for ind in pop]

            # 记录历史
            fitnesses = [f for _, f in pop_with_fitness]
            self.fitness_history.append({
                "generation": gen,
                "best": max(fitnesses),
                "avg": np.mean(fitnesses),
                "worst": min(fitnesses),
            })

            # 更新全局最优
            gen_best_idx = np.argmax(fitnesses)
            if fitnesses[gen_best_idx] > best_ever_fitness:
                best_ever_fitness = fitnesses[gen_best_idx]
                best_ever = pop[gen_best_idx].copy()

            # 进度回调
            if progress_callback:
                progress_callback(gen, self.generations, max(fitnesses), np.mean(fitnesses))

            # 精英保留
            sorted_pop = sorted(pop_with_fitness, key=lambda x: x[1], reverse=True)
            new_pop = [ind.copy() for ind, _ in sorted_pop[:self.elite_count]]

            # 生成新个体
            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(pop_with_fitness)
                p2 = self._tournament_select(pop_with_fitness)

                if random.random() < self.crossover_rate:
                    c1, c2 = self._crossover(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                if random.random() < self.mutation_rate:
                    c1 = self._mutate(c1)
                if random.random() < self.mutation_rate:
                    c2 = self._mutate(c2)

                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            pop = new_pop[:self.pop_size]

        # 最终适应度检查
        final_fitnesses = [(ind, self.fitness(ind)) for ind in pop]
        final_best = max(final_fitnesses, key=lambda x: x[1])
        if final_best[1] > best_ever_fitness:
            best_ever = final_best[0]
            best_ever_fitness = final_best[1]

        # 按前置知识排序最终结果
        best_ever = self._topological_sort(best_ever)

        return best_ever, best_ever_fitness

    def _topological_sort(self, modules: List[Dict]) -> List[Dict]:
        """根据前置知识关系对模块进行拓扑排序"""
        if len(modules) <= 1:
            return modules

        id_set = {m["id"] for m in modules}
        module_map = {m["id"]: m for m in modules}

        # 构建入度表
        in_degree = {m["id"]: 0 for m in modules}
        for m in modules:
            for prereq in m.get("prerequisites", []):
                if prereq in id_set:
                    in_degree[m["id"]] += 1

        # Kahn 算法
        queue = [mid for mid, deg in in_degree.items() if deg == 0]
        result = []
        while queue:
            # 难度低的优先
            queue.sort(key=lambda x: self.DIFF_ORDER.get(module_map[x]["difficulty"], 99))
            current = queue.pop(0)
            result.append(module_map[current])
            for m in modules:
                if current in m.get("prerequisites", []) and m["id"] not in {x["id"] for x in result}:
                    in_degree[m["id"]] -= 1
                    if in_degree[m["id"]] == 0:
                        queue.append(m["id"])

        # 把未排入的（循环依赖）追加
        placed = {m["id"] for m in result}
        for m in modules:
            if m["id"] not in placed:
                result.append(m)

        return result
