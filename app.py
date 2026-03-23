"""
个性化学习计划智能生成系统 — Streamlit 主入口
================================================================
四层架构：数据层 → 检索层 → 进化层 → 交互层
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.knowledge_base import KnowledgeBase
from modules.user_profile import UserProfile
from modules.retrieval import DualRetriever
from modules.genetic_engine import GeneticEngine
from modules.plan_refiner import PlanRefiner

# ══════════════════════════════════════════════════════════════
# 页面配置
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="个性化学习计划智能生成系统",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
# 自定义样式
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
    /* 整体主题 */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    /* 标题 */
    .main-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        color: #888;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }

    /* 卡片 */
    .module-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.6rem;
        border-left: 4px solid #667eea;
        transition: transform 0.2s;
    }
    .module-card:hover {
        transform: translateX(4px);
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .module-title {
        font-weight: 600;
        font-size: 1.05rem;
        color: #333;
    }
    .module-meta {
        color: #666;
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }
    .module-desc {
        color: #555;
        font-size: 0.9rem;
        margin-top: 0.3rem;
    }

    /* 难度标签 */
    .diff-entry { background: #e8f5e9; color: #2e7d32; padding: 2px 8px; border-radius: 10px; font-size: 0.8rem; }
    .diff-mid   { background: #fff3e0; color: #e65100; padding: 2px 8px; border-radius: 10px; font-size: 0.8rem; }
    .diff-adv   { background: #fce4ec; color: #c62828; padding: 2px 8px; border-radius: 10px; font-size: 0.8rem; }
    .diff-high  { background: #f3e5f5; color: #6a1b9a; padding: 2px 8px; border-radius: 10px; font-size: 0.8rem; }

    /* 统计数字 */
    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .stat-label {
        color: #888;
        font-size: 0.85rem;
    }

    /* 时间线 */
    .timeline-item {
        display: flex;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    .timeline-dot {
        width: 12px; height: 12px;
        border-radius: 50%;
        background: #667eea;
        margin-right: 10px;
        flex-shrink: 0;
    }
    .timeline-bar {
        height: 6px;
        border-radius: 3px;
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# 知识库初始化（缓存）
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def init_knowledge_base():
    kb = KnowledgeBase()
    kb.load_modules()
    kb.build_index()
    return kb


# ══════════════════════════════════════════════════════════════
# 页面：用户画像采集
# ══════════════════════════════════════════════════════════════
def page_user_profile(kb: KnowledgeBase):
    st.markdown('<div class="main-title">🎓 个性化学习计划智能生成系统</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">基于 RAG 检索增强 + 遗传算法优化 · 为你量身定制学习路径</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📋 第一步：完善你的学习画像")

    domains = kb.get_all_domains()

    with st.form("user_profile_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("你的名字", value=st.session_state.get("user_name", ""))
            target_domain = st.selectbox(
                "🎯 目标学习领域",
                domains,
                index=domains.index(st.session_state.get("target_domain", domains[0])) if st.session_state.get("target_domain") in domains else 0,
            )
            current_level = st.select_slider(
                "📊 当前水平",
                options=["入门", "中级", "进阶", "高级"],
                value=st.session_state.get("current_level", "入门"),
            )

        with col2:
            hours_per_week = st.slider(
                "⏰ 每周可用学习时间（小时）",
                min_value=2, max_value=40,
                value=st.session_state.get("hours_per_week", 10),
            )
            total_weeks = st.slider(
                "📅 计划总时长（周）",
                min_value=4, max_value=52,
                value=st.session_state.get("total_weeks", 12),
            )
            learning_pref = st.selectbox(
                "📚 学习资源偏好",
                ["视频", "书籍", "文档", "项目实践"],
                index=["视频", "书籍", "文档", "项目实践"].index(st.session_state.get("learning_pref", "视频")),
            )

        free_text = st.text_area(
            "✏️ 用一句话描述你的学习目标",
            value=st.session_state.get("free_text", ""),
            placeholder="例如：我想在3个月内学会React并能独立完成一个项目",
            height=80,
        )

        # 已掌握知识（多选）
        all_modules = kb.modules
        module_options = {f"{m['title']} ({m['domain']})": m["id"] for m in all_modules}
        known = st.multiselect(
            "✅ 已掌握的知识（可跳过这些模块）",
            list(module_options.keys()),
            default=[k for k, v in module_options.items() if v in st.session_state.get("known_modules", [])],
        )

        submitted = st.form_submit_button("🚀 生成个性化学习计划", use_container=True, type="primary")

    if submitted:
        st.session_state.user_name = name
        st.session_state.target_domain = target_domain
        st.session_state.current_level = current_level
        st.session_state.hours_per_week = hours_per_week
        st.session_state.total_weeks = total_weeks
        st.session_state.learning_pref = learning_pref
        st.session_state.free_text = free_text
        st.session_state.known_modules = [module_options[k] for k in known]

        # 构建用户画像
        profile = UserProfile(
            name=name,
            target_domain=target_domain,
            current_level=current_level,
            available_hours_per_week=hours_per_week,
            total_weeks=total_weeks,
            learning_preference=learning_pref,
            known_modules=[module_options[k] for k in known],
            free_text_goal=free_text,
        )
        st.session_state.profile = profile
        st.session_state.page = "generating"
        st.rerun()


# ══════════════════════════════════════════════════════════════
# 页面：遗传算法生成过程
# ══════════════════════════════════════════════════════════════
def page_generating(kb: KnowledgeBase):
    profile: UserProfile = st.session_state.profile

    st.markdown('<div class="main-title">⏳ 正在生成你的个性化学习计划...</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sub-title">
        目标领域：{profile.target_domain} · 当前水平：{profile.current_level} ·
        每周 {profile.available_hours_per_week} 小时 · 共 {profile.total_weeks} 周
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # 进度展示
    progress_bar = st.progress(0)
    status_text = st.empty()
    chart_placeholder = st.empty()

    # ── 执行检索 ──
    status_text.info("🔍 第一步：双路召回检索中...")
    retriever = DualRetriever(kb)
    population = retriever.build_initial_population(profile, pop_size=30)
    status_text.success(f"✅ 检索完成，初始种群包含 {len(population)} 条学习路径")

    if not population:
        st.error("❌ 未找到匹配的学习模块，请调整学习领域或目标描述。")
        if st.button("← 返回修改"):
            st.session_state.page = "profile"
            st.rerun()
        return

    # ── 执行遗传算法 ──
    status_text.info("🧬 第二步：遗传算法优化中...")
    engine = GeneticEngine(
        profile=profile,
        population=population,
        pop_size=30,
        generations=40,
    )
    engine.set_module_pool(kb.modules)

    # 实时更新进度
    gen_data = {"gens": [], "best": [], "avg": []}

    def progress_cb(gen, total, best_fit, avg_fit):
        pct = (gen + 1) / total
        progress_bar.progress(pct)
        status_text.info(f"🧬 第 {gen + 1}/{total} 代 | 最优适应度: {best_fit:.4f} | 平均适应度: {avg_fit:.4f}")
        gen_data["gens"].append(gen)
        gen_data["best"].append(best_fit)
        gen_data["avg"].append(avg_fit)

        # 实时更新收敛曲线
        if len(gen_data["gens"]) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=gen_data["gens"], y=gen_data["best"],
                mode="lines", name="最优适应度",
                line=dict(color="#667eea", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=gen_data["gens"], y=gen_data["avg"],
                mode="lines", name="平均适应度",
                line=dict(color="#a0aec0", width=1, dash="dash"),
            ))
            fig.update_layout(
                title="适应度收敛曲线",
                xaxis_title="进化代数",
                yaxis_title="适应度",
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True)

    best_plan, best_fitness = engine.evolve(progress_callback=progress_cb)

    progress_bar.progress(1.0)
    status_text.success(f"🎉 优化完成！最优适应度: {best_fitness:.4f}，共 {len(best_plan)} 个模块")

    # 保存结果
    refiner = PlanRefiner(kb)
    refiner.load_plan(best_plan)
    st.session_state.refiner = refiner
    st.session_state.genetic_engine = engine
    st.session_state.page = "result"
    st.rerun()


# ══════════════════════════════════════════════════════════════
# 页面：结果展示与交互精调
# ══════════════════════════════════════════════════════════════
def page_result(kb: KnowledgeBase):
    profile: UserProfile = st.session_state.profile
    refiner: PlanRefiner = st.session_state.refiner
    engine: GeneticEngine = st.session_state.get("genetic_engine")

    st.markdown('<div class="main-title">📋 你的个性化学习计划</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-title">为 {profile.name or "你"} 定制 · {profile.target_domain}方向 · 适应度 {engine.fitness(refiner.plan):.4f}</div>', unsafe_allow_html=True)

    # ── 统计概览 ──
    analysis = refiner.analyze_plan(profile)
    timeline = refiner.generate_timeline(profile)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="stat-number">{analysis["total_modules"]}</div><div class="stat-label">学习模块</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-number">{analysis["total_hours"]}h</div><div class="stat-label">总学习时长</div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-number">{analysis["weeks"]}</div><div class="stat-label">预计周数</div>', unsafe_allow_html=True)
    with col4:
        fitness = engine.fitness(refiner.plan) if engine else 0
        st.markdown(f'<div class="stat-number">{fitness:.2f}</div><div class="stat-label">适应度评分</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Tab 切换 ──
    tab1, tab2, tab3, tab4 = st.tabs(["📖 学习路径", "📊 可视化分析", "✏️ 编辑调整", "🔄 重新生成"])

    # ── Tab 1: 学习路径时间线 ──
    with tab1:
        st.subheader("学习路径总览")
        for i, item in enumerate(timeline):
            m = item["module"]
            diff_class = {
                "入门": "diff-entry", "中级": "diff-mid",
                "进阶": "diff-adv", "高级": "diff-high"
            }.get(m["difficulty"], "diff-entry")

            st.markdown(f"""
            <div class="module-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="color:#667eea;font-weight:600;">第{i+1}步</span> &nbsp;
                        <span class="module-title">{m['title']}</span>
                        <span class="{diff_class}" style="margin-left:8px;">{m['difficulty']}</span>
                    </div>
                    <div class="module-meta">
                        ⏱ {item['duration_hours']}h · 第{item['start_week']}~{item['end_week']}周
                    </div>
                </div>
                <div class="module-desc">{m['description']}</div>
                <div class="module-meta">
                    🏷 {', '.join(m['tags'])} &nbsp;|&nbsp; 📚 {m.get('resource_type', '混合')}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 资源链接
            with st.expander(f"📚 {m['title']} 学习资源"):
                for res in m.get("resources", []):
                    st.markdown(f"- [{res['name']}]({res['url']})")
                if m.get("prerequisites"):
                    st.markdown(f"- **前置知识:** {', '.join(m['prerequisites'])}")

    # ── Tab 2: 可视化分析 ──
    with tab2:
        c1, c2 = st.columns(2)

        with c1:
            # 领域分布
            if analysis["domain_distribution"]:
                fig = px.pie(
                    names=list(analysis["domain_distribution"].keys()),
                    values=list(analysis["domain_distribution"].values()),
                    title="📚 领域分布",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig.update_layout(height=350, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            # 难度分布
            if analysis["difficulty_distribution"]:
                diff_colors = {"入门": "#4caf50", "中级": "#ff9800", "进阶": "#f44336", "高级": "#9c27b0"}
                fig = px.bar(
                    x=list(analysis["difficulty_distribution"].keys()),
                    y=list(analysis["difficulty_distribution"].values()),
                    title="📊 难度分布",
                    color=list(analysis["difficulty_distribution"].keys()),
                    color_discrete_map=diff_colors,
                )
                fig.update_layout(height=350, showlegend=False, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)

        # 时间线甘特图
        st.subheader("📅 学习时间线（甘特图）")
        if timeline:
            gantt_data = []
            for item in timeline:
                gantt_data.append({
                    "模块": item["module"]["title"],
                    "开始周": item["start_week"],
                    "结束周": item["end_week"],
                    "难度": item["module"]["difficulty"],
                    "时长": f"{item['duration_hours']}h",
                })
            df = pd.DataFrame(gantt_data)

            fig = px.timeline(
                df, x_start="开始周", x_end="结束周", y="模块",
                color="难度",
                color_discrete_map={"入门": "#4caf50", "中级": "#ff9800", "进阶": "#f44336", "高级": "#9c27b0"},
                hover_data=["时长"],
                title="学习进度甘特图",
            )
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(height=max(300, len(timeline) * 45), margin=dict(t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

        # 遗传算法收敛曲线
        if engine and engine.fitness_history:
            st.subheader("🧬 遗传算法收敛曲线")
            hist_df = pd.DataFrame(engine.fitness_history)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hist_df["generation"], y=hist_df["best"],
                mode="lines+markers", name="最优适应度",
                line=dict(color="#667eea", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=hist_df["generation"], y=hist_df["avg"],
                mode="lines", name="平均适应度",
                line=dict(color="#a0aec0", width=1, dash="dash"),
            ))
            fig.update_layout(
                xaxis_title="进化代数", yaxis_title="适应度",
                height=350, margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3: 编辑调整 ──
    with tab3:
        st.subheader("✏️ 交互式精调")
        st.caption("你可以添加、删除或重新排序学习模块，系统会实时更新计划。")

        # 当前计划列表（可排序）
        st.markdown("#### 当前计划模块")
        for i, m in enumerate(refiner.plan):
            c1, c2, c3 = st.columns([6, 2, 1])
            with c1:
                st.markdown(f"**{i+1}. {m['title']}** · {m['difficulty']} · {m['duration_hours']}h")
            with c2:
                new_pos = st.number_input(
                    "顺序", min_value=1, max_value=len(refiner.plan),
                    value=i+1, key=f"pos_{m['id']}", label_visibility="collapsed"
                )
                if new_pos != i + 1:
                    refiner.move_module(m["id"], new_pos - 1)
                    st.rerun()
            with c3:
                if st.button("🗑", key=f"del_{m['id']}"):
                    refiner.remove_module(m["id"])
                    st.rerun()

        st.markdown("---")

        # 添加模块
        st.markdown("#### ➕ 添加学习模块")
        recommendations = refiner.get_recommendations(profile, count=8)
        if recommendations:
            rec_options = {f"{m['title']} ({m['domain']}·{m['difficulty']})": m for m in recommendations}
            selected = st.selectbox("推荐模块", list(rec_options.keys()))
            if st.button("添加到计划"):
                refiner.add_module(rec_options[selected])
                st.rerun()
        else:
            st.info("暂无可推荐的额外模块。")

        # 手动搜索添加
        search_query = st.text_input("🔍 搜索模块（输入关键词）")
        if search_query:
            search_results = kb.vector_search(search_query, top_k=5)
            existing_ids = {m["id"] for m in refiner.plan}
            addable = [m for m in search_results if m["id"] not in existing_ids]
            if addable:
                add_options = {f"{m['title']} ({m['domain']}) — 相关度 {m.get('relevance_score', 0):.2f}": m for m in addable}
                add_sel = st.selectbox("搜索结果", list(add_options.keys()))
                if st.button("添加选中模块"):
                    refiner.add_module(add_options[add_sel])
                    st.rerun()
            else:
                st.info("未找到可添加的匹配模块。")

    # ── Tab 4: 重新生成 ──
    with tab4:
        st.subheader("🔄 重新生成计划")
        st.warning("调整参数后重新运行遗传算法，生成全新的学习计划。")

        new_gens = st.slider("进化代数", 10, 100, 40)
        new_pop = st.slider("种群大小", 10, 50, 30)

        if st.button("🧬 重新生成", type="primary"):
            st.session_state.page = "generating"
            st.session_state.ga_gens = new_gens
            st.session_state.ga_pop = new_pop
            st.rerun()

    # ── 底部：导出 & 返回 ──
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("← 重新填写画像"):
            st.session_state.page = "profile"
            st.rerun()
    with col_b:
        export_data = refiner.export_plan(profile)
        import json
        st.download_button(
            "📥 导出学习计划 (JSON)",
            data=json.dumps(export_data, ensure_ascii=False, indent=2),
            file_name="learning_plan.json",
            mime="application/json",
        )


# ══════════════════════════════════════════════════════════════
# 主程序入口
# ══════════════════════════════════════════════════════════════
def main():
    # 初始化知识库
    kb = init_knowledge_base()

    # 初始化 session state
    if "page" not in st.session_state:
        st.session_state.page = "profile"

    # 页面路由
    if st.session_state.page == "profile":
        page_user_profile(kb)
    elif st.session_state.page == "generating":
        page_generating(kb)
    elif st.session_state.page == "result":
        page_result(kb)

    # 侧边栏
    with st.sidebar:
        st.markdown("### 🎓 系统信息")
        st.markdown(f"**知识库模块数:** {len(kb.modules)}")
        st.markdown(f"**覆盖领域:** {', '.join(kb.get_all_domains())}")
        st.markdown("---")
        st.markdown("### 🔧 技术栈")
        st.markdown("- **检索:** ChromaDB + Sentence-Transformers")
        st.markdown("- **优化:** 遗传算法 (GA)")
        st.markdown("- **前端:** Streamlit")
        st.markdown("---")
        st.markdown("### 📖 系统说明")
        st.markdown("""
        本系统采用 **RAG + 遗传算法** 双引擎架构：
        1. **双路检索** — 标签过滤 + 语义向量匹配
        2. **遗传优化** — 选择/交叉/变异迭代进化
        3. **交互精调** — 增删改操作实时调整
        """)


if __name__ == "__main__":
    main()
