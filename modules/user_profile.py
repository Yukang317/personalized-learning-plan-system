"""
用户画像模块
收集和管理用户的学习偏好、基础水平、可用时间等信息。
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class UserProfile:
    """用户学习画像"""

    # 基本信息
    name: str = ""
    target_domain: str = ""  # 目标学习领域
    current_level: str = "入门"  # 当前水平: 入门/中级/进阶/高级
    available_hours_per_week: int = 10  # 每周可用学习时间（小时）
    total_weeks: int = 12  # 计划总周数
    learning_preference: str = "视频"  # 学习偏好: 视频/书籍/文档/项目实践
    known_modules: List[str] = field(default_factory=list)  # 已掌握的模块ID
    free_text_goal: str = ""  # 自由文本描述的学习目标

    # 偏好权重（用于适应度计算）
    weight_difficulty: float = 0.25
    weight_duration: float = 0.20
    weight_coverage: float = 0.25
    weight_preference: float = 0.15
    weight_prerequisite: float = 0.15

    @property
    def total_available_hours(self) -> int:
        return self.available_hours_per_week * self.total_weeks

    def to_search_query(self) -> str:
        """构造语义检索查询文本"""
        parts = [
            f"学习领域：{self.target_domain}",
            f"当前水平：{self.current_level}",
            f"学习目标：{self.free_text_goal}",
            f"偏好资源：{self.learning_preference}",
        ]
        return " ".join(parts)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "target_domain": self.target_domain,
            "current_level": self.current_level,
            "available_hours_per_week": self.available_hours_per_week,
            "total_weeks": self.total_weeks,
            "learning_preference": self.learning_preference,
            "known_modules": self.known_modules,
            "free_text_goal": self.free_text_goal,
            "total_available_hours": self.total_available_hours,
        }
