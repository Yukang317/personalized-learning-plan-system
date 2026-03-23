# 个性化学习计划智能生成系统
# Personalized Learning Plan Intelligent Generation System

基于 RAG（检索增强生成）与遗传算法的个性化学习计划智能生成系统。

## 系统架构

```
├── app.py                  # Streamlit 主入口
├── modules/
│   ├── __init__.py
│   ├── knowledge_base.py   # 数据层：知识库构建与向量化
│   ├── user_profile.py     # 用户画像模块
│   ├── retrieval.py        # 检索层：双路召回策略
│   ├── genetic_engine.py   # 进化层：遗传算法引擎
│   └── plan_refiner.py     # 交互层：计划精调模块
├── data/
│   └── learning_plans.json # 知识库数据
├── requirements.txt
└── README.md
```

## 技术栈

- **前端**: Streamlit
- **向量数据库**: ChromaDB
- **文本嵌入**: sentence-transformers (all-MiniLM-L6-v2)
- **遗传算法**: DEAP
- **可视化**: Plotly

## 快速启动

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 功能特性

1. **多源知识库** — 结构化学习模块，含标题、时长、难度、前置知识、资源链接等
2. **双路检索** — 标签过滤 + 语义向量检索，确保候选全面性
3. **遗传算法优化** — 通过选择、交叉、变异迭代生成最优学习路径
4. **交互式精调** — 用户可增删改模块，实时调整计划
5. **可视化时间线** — 直观展示学习计划进度
