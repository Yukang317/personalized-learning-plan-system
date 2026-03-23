"""
交互层：计划精调模块
支持用户对生成的计划进行增、删、改操作，并实时更新计划状态。
"""
from typing import List, Dict, Optional
from .knowledge_base import KnowledgeBase
from .user_profile import UserProfile


class PlanRefiner:
    """学习计划精调器"""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.plan: List[Dict] = []
        self.history: List[Dict] = []  # 操作历史

    def load_plan(self, plan: List[Dict]):
        """加载初始计划"""
        self.plan = [m.copy() for m in plan]
        self.history.append({
            "action": "init",
            "description": "加载初始计划",
            "modules": [m["id"] for m in self.plan],
        })

    # ── 增 ──────────────────────────────────────────────────
    def add_module(self, module: Dict, position: Optional[int] = None) -> bool:
        """在指定位置添加模块"""
        if module["id"] in {m["id"] for m in self.plan}:
            return False  # 已存在

        if position is None:
            position = len(self.plan)

        position = max(0, min(position, len(self.plan)))
        self.plan.insert(position, module)

        self.history.append({
            "action": "add",
            "module_id": module["id"],
            "title": module["title"],
            "position": position,
        })
        return True

    def get_recommendations(self, profile: UserProfile, count: int = 5) -> List[Dict]:
        """根据当前计划上下文推荐可添加的模块"""
        current_ids = {m["id"] for m in self.plan}
        current_domains = {m["domain"] for m in self.plan}

        # 找出相关的模块
        all_modules = self.kb.modules
        candidates = [m for m in all_modules if m["id"] not in current_ids]

        # 优先推荐：同领域 + 相关前置
        related_ids = set()
        for m in self.plan:
            related_ids.update(m.get("prerequisites", []))
            # 找依赖当前模块的
            for cand in candidates:
                if m["id"] in cand.get("prerequisites", []):
                    related_ids.add(cand["id"])

        prioritized = [m for m in candidates if m["id"] in related_ids]
        others = [m for m in candidates if m["id"] not in related_ids]

        result = prioritized + others
        return result[:count]

    # ── 删 ──────────────────────────────────────────────────
    def remove_module(self, module_id: str) -> bool:
        """删除指定模块"""
        before_len = len(self.plan)
        removed = None
        for i, m in enumerate(self.plan):
            if m["id"] == module_id:
                removed = self.plan.pop(i)
                break

        if removed:
            self.history.append({
                "action": "remove",
                "module_id": module_id,
                "title": removed["title"],
            })
            return True
        return False

    # ── 改 ──────────────────────────────────────────────────
    def move_module(self, module_id: str, new_position: int) -> bool:
        """调整模块顺序"""
        idx = None
        for i, m in enumerate(self.plan):
            if m["id"] == module_id:
                idx = i
                break
        if idx is None:
            return False

        module = self.plan.pop(idx)
        new_position = max(0, min(new_position, len(self.plan)))
        self.plan.insert(new_position, module)

        self.history.append({
            "action": "move",
            "module_id": module_id,
            "from": idx,
            "to": new_position,
        })
        return True

    def update_module_intensity(self, module_id: str, hours_per_week: int) -> Optional[Dict]:
        """调整模块学习强度，返回更新后的模块信息"""
        for m in self.plan:
            if m["id"] == module_id:
                old_hours = m["duration_hours"]
                # 按新强度重新计算时长（假设原计划是均匀分布）
                m["_custom_hours_per_week"] = hours_per_week
                self.history.append({
                    "action": "update_intensity",
                    "module_id": module_id,
                    "old_hours": old_hours,
                    "new_intensity": hours_per_week,
                })
                return m
        return None

    # ── 计划分析 ────────────────────────────────────────────
    def analyze_plan(self, profile: UserProfile) -> Dict:
        """分析当前计划的统计信息"""
        if not self.plan:
            return {"total_modules": 0, "total_hours": 0, "weeks": 0}

        total_hours = sum(m["duration_hours"] for m in self.plan)
        weeks = total_hours / max(profile.available_hours_per_week, 1)

        domain_dist = {}
        diff_dist = {}
        resource_dist = {}

        for m in self.plan:
            domain_dist[m["domain"]] = domain_dist.get(m["domain"], 0) + 1
            diff_dist[m["difficulty"]] = diff_dist.get(m["difficulty"], 0) + 1
            rt = m.get("resource_type", "未知")
            resource_dist[rt] = resource_dist.get(rt, 0) + 1

        return {
            "total_modules": len(self.plan),
            "total_hours": total_hours,
            "weeks": round(weeks, 1),
            "domain_distribution": domain_dist,
            "difficulty_distribution": diff_dist,
            "resource_distribution": resource_dist,
        }

    # ── 时间线生成 ──────────────────────────────────────────
    def generate_timeline(self, profile: UserProfile) -> List[Dict]:
        """生成时间线数据，每个模块的起止周次"""
        if not self.plan:
            return []

        hours_per_week = profile.available_hours_per_week
        timeline = []
        current_week = 1
        accumulated_hours = 0

        for m in self.plan:
            module_hours = m["duration_hours"]
            start_week = current_week
            weeks_needed = module_hours / max(hours_per_week, 1)
            end_week = start_week + weeks_needed

            timeline.append({
                "module": m,
                "start_week": round(start_week, 1),
                "end_week": round(end_week, 1),
                "duration_hours": module_hours,
                "weeks": round(weeks_needed, 1),
            })

            current_week = end_week

        return timeline

    # ── 导出 ────────────────────────────────────────────────
    def export_plan(self, profile: UserProfile) -> Dict:
        """导出完整计划"""
        return {
            "user_profile": profile.to_dict(),
            "modules": self.plan,
            "timeline": self.generate_timeline(profile),
            "analysis": self.analyze_plan(profile),
            "history": self.history,
        }
