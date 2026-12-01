from pathlib import Path

import streamlit as st

from src.router.intent_router import IntentRouter
from src.inference.token_usage import count_turn_tokens


# =========================================================
# Page
# =========================================================

st.set_page_config(
    page_title="电商智能客服",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CSS
# =========================================================

st.markdown(
    "<style>" + (Path(__file__).parent / "assets" / "dashboard.css").read_text(encoding="utf-8") + "</style>",
    unsafe_allow_html=True,
)


# =========================================================
# Load Model
# =========================================================

@st.cache_resource
def load_router():
    return IntentRouter()


router = load_router()


# =========================================================
# Session
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "您好，我是电商智能客服，请问有什么可以帮您？"
        }
    ]

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# =========================================================
# Header
# =========================================================

st.markdown(
    """<div class="hero">
    <div class="eyebrow"><i class="live-dot"></i>INTELLIGENCE AT YOUR SERVICE</div>
    <h1>每一句咨询，<span>都被读懂。</span></h1>
    <p>电商智能客服工作台 · 从自然语言到精准意图，让服务先懂你一步。</p>
    <div class="hero-tags"><span>✦ 语义理解</span><span>◈ 细粒度识别</span><span>↗ 智能业务路由</span></div>
    </div>""",
    unsafe_allow_html=True,
)
turn_count = sum(message["role"] == "user" for message in st.session_state.messages)
st.markdown(
    f"""<div class="stat-strip">
    <div class="stat"><strong>{router.classifier.num_classes}<span style="color:#237b99;font-size:13px"> INTENTS</span></strong><small>细粒度意图覆盖</small></div>
    <div class="stat"><strong>{len(router.DOMAIN_NAMES):02d}<span style="color:#7952b8;font-size:13px"> DOMAINS</span></strong><small>电商业务领域</small></div>
    <div class="stat"><strong>{turn_count:02d}<span style="color:#237b99;font-size:13px"> MESSAGES</span></strong><small>本次已分析咨询</small></div>
    </div>""",
    unsafe_allow_html=True,
)
title_col, clear_col = st.columns([6, 1])
with title_col:
    st.caption("WORKSPACE / 智能服务空间")

with clear_col:
    st.write("")

    if st.button(
        "清空对话",
        use_container_width=True
    ):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "您好，我是电商智能客服，请问有什么可以帮您？"
            }
        ]

        st.session_state.analysis_result = None

        st.rerun()


st.divider()


# 先预留对话和分析面板的位置，让参数区显示在两个面板下方。
chat_col, analysis_col = st.columns(
    [1.7, 1],
    gap="large"
)


# =========================================================
# Prediction Controls
# =========================================================

with st.expander("⚙  模型控制台 · 预测参数", expanded=False):
    temperature_col, top_k_col = st.columns(2)

    with temperature_col:
        temperature = st.number_input(
            "温度（Temperature）",
            min_value=0.01,
            value=float(router.classifier.temperature),
            step=0.05,
            format="%.4f",
            key="prediction_temperature",
            help="默认使用模型校准温度。温度越低，概率越集中；越高，概率越平缓。",
        )

    with top_k_col:
        top_k = st.slider(
            "候选意图数量（Top-K）",
            min_value=1,
            max_value=router.classifier.num_classes,
            value=min(5, router.classifier.num_classes),
            key="prediction_top_k",
            help="控制展示的候选数量；即使只展示 1 个，系统仍使用前两名计算 Margin。",
        )

    st.caption(
        "调整参数后，右侧会重新分析最近一条消息，历史对话保持原样。"
        "温度影响置信度和系统决策，不改变意图排名；Top-K 只控制候选展示数量。"
    )

prediction_settings = (temperature, top_k)
if (
    st.session_state.analysis_result is not None
    and st.session_state.get("analysis_settings") != prediction_settings
):
    with st.spinner("正在按新参数分析…"):
        st.session_state.analysis_result = router.route(
            st.session_state.analysis_result["text"],
            top_k=top_k,
            temperature=temperature,
        )
    st.session_state.analysis_settings = prediction_settings


# =========================================================
# Main Layout
# =========================================================

# =========================================================
# LEFT：Chat
# =========================================================

with chat_col:

    st.markdown('<div class="panel-title"><span>◈ 客服对话</span><small>CONVERSATION</small></div>', unsafe_allow_html=True)
    sample_prompt = None
    sample_columns = st.columns(3)
    for column, label, example in zip(
        sample_columns,
        ["📦 查物流", "↩ 申请退款", "✦ 问优惠"],
        ["我的快递怎么还没有到？", "这个商品我想申请退款", "现在下单有什么优惠活动吗？"],
    ):
        if column.button(label, use_container_width=True):
            sample_prompt = example

    chat_container = st.container(
        height=610,
        border=True,
    )

    with chat_container:

        with st.container(height=500, border=False):

            for message in st.session_state.messages:

                with st.chat_message(
                    message["role"]
                ):
                    st.markdown(
                        message["content"]
                    )
                    usage = message.get("token_usage")
                    if usage is not None:
                        st.caption(
                            f"本轮 Token · 提问 {usage['prompt_tokens']} · "
                            f"回复 {usage['response_tokens']} · 合计 {usage['total_tokens']}"
                        )
                        st.caption(
                            f"模型实际输入 {usage['model_input_tokens']} Token（含特殊标记，不含填充）"
                            + (f" · 提问已截断 {usage['truncated_tokens']} Token" if usage['truncated_tokens'] else "")
                        )

        prompt = st.chat_input(
            "请输入买家咨询内容，例如：我的快递怎么还没有到"
        )
    st.caption("Token 按 MacBERT 分词器统计；提问与模板回复不含特殊标记，合计为文本长度统计，并非 API 计费量。")


# =========================================================
# RIGHT：Analysis
# =========================================================

with analysis_col:

    st.markdown('<div class="panel-title"><span>✦ 意图洞察</span><small>INTENT INTELLIGENCE</small></div>', unsafe_allow_html=True)
    st.caption("语义识别 → 置信度评估 → 业务路由")

    result = st.session_state.analysis_result

    analysis_container = st.container(
        height=610,
        border=True
    )

    with analysis_container:

        # =================================================
        # No Prediction
        # =================================================

        if result is None:

            st.markdown(
                """<div class="scan-empty">
                <div class="scanner"><span>AI</span></div>
                <div class="eyebrow">READY TO UNDERSTAND</div>
                <h3>等待你的第一条咨询</h3>
                <p>输入买家消息，或点击左侧的快捷示例。<br>在这里，看到一句话背后的业务意图。</p>
                <div class="engine"><small>POWERED BY</small><br>Label Semantic MacBERT<br>语义理解 · 置信度评估 · 候选意图排序</div>
                </div>""",
                unsafe_allow_html=True,
            )

        # =================================================
        # Prediction
        # =================================================

        else:

            st.caption(f"本次分析：Temperature = {temperature:.4f} · Top-K = {top_k}")

            # ---------------------------------------------
            # Intent
            # ---------------------------------------------

            st.caption(
                "FINE-GRAINED INTENT"
            )

            st.markdown(
                f"### {result['intent']}"
            )

            st.divider()

            # ---------------------------------------------
            # Domain
            # ---------------------------------------------

            st.caption(
                "BUSINESS DOMAIN"
            )

            st.markdown(
                f"### {result['domain_name']}"
            )

            st.divider()

            # ---------------------------------------------
            # Metrics
            # ---------------------------------------------

            col1, col2 = st.columns(2)

            col1.metric(
                "Confidence",
                f"{result['confidence']:.4f}"
            )

            col2.metric(
                "Top1-Top2 Margin",
                f"{result['margin']:.4f}"
            )

            # ---------------------------------------------
            # Decision
            # ---------------------------------------------

            st.markdown("### 系统决策")

            status = result["status"]

            if status == "accepted":

                st.success(
                    "✓ ACCEPTED\n\n"
                    "高置信度预测，可以进入业务路由。"
                )

            elif status == "ambiguous":

                st.error(
                    "⚠ AMBIGUOUS\n\n"
                    "Top1 与 Top2 过于接近，需要进一步澄清。"
                )

            else:

                st.warning(
                    "△ UNCERTAIN\n\n"
                    "当前预测置信度不足，暂不自动执行。"
                )

            # ---------------------------------------------
            # Meta
            # ---------------------------------------------

            col1, col2 = st.columns(2)

            with col1:
                st.caption("LABEL")
                st.write(
                    f"**{result['label']}**"
                )

            with col2:
                st.caption("ACTION")
                st.write(
                    f"**{result['action'].upper()}**"
                )

            st.divider()

            # ---------------------------------------------
            # Top-K
            # ---------------------------------------------

            st.markdown("### Top-K 候选意图")

            for index, item in enumerate(
                result["top_k"],
                start=1
            ):

                confidence = float(
                    item["confidence"]
                )

                # Top1 单独突出
                if index == 1:
                    prefix = "🥇"
                elif index == 2:
                    prefix = "🥈"
                elif index == 3:
                    prefix = "🥉"
                else:
                    prefix = f"{index}."

                st.write(
                    f"{prefix} **{item['intent']}**"
                )

                st.progress(
                    min(
                        max(
                            confidence,
                            0.0
                        ),
                        1.0
                    )
                )

                st.caption(
                    f"Confidence {confidence:.4f}"
                )


# =========================================================
# Prediction
# =========================================================

prompt = prompt or sample_prompt

if prompt:

    # User
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    # Model
    result = router.route(
        prompt,
        top_k=top_k,
        temperature=temperature,
    )

    st.session_state.analysis_result = result
    st.session_state.analysis_settings = prediction_settings

    status = result["status"]

    # =====================================================
    # Demo Response
    # =====================================================

    if status == "accepted":

        response = (
            f"已识别您的问题属于「{result['domain_name']}」业务，"
            f"具体意图为「{result['intent']}」。"
        )

    elif status == "ambiguous":

        response = (
            f"我理解您的问题可能与"
            f"「{result['intent']}」或"
            f"「{result['second_intent']}」有关，"
            f"请问您具体想咨询哪一种？"
        )

    else:

        response = (
            f"我初步判断您的问题可能是"
            f"「{result['intent']}」，"
            f"但当前置信度不足，"
            f"暂不自动执行后续业务操作。"
        )

    # Assistant
    token_usage = count_turn_tokens(
        router.classifier.tokenizer, prompt, response, router.classifier.max_length
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "token_usage": token_usage,
        }
    )

    st.rerun()


st.markdown('<div class="footer">SEMANTIC INTELLIGENCE · 电商智能客服工作台</div>', unsafe_allow_html=True)
