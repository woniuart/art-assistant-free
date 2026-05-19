"""
艺术鉴赏助手 - 免费版
使用硅基流动免费API，每个人都能用，不消耗部署者的token

部署方式：
1. Streamlit Cloud（完全免费）：https://streamlit.io/cloud
2. 或者本地运行：pip install streamlit openai pillow && streamlit run app.py
"""

import streamlit as st
import base64
import os
from io import BytesIO
from openai import OpenAI

# ============ 配置区域 ============
# 推荐使用硅基流动免费API：https://cloud.siliconflow.cn/
# 注册后获取 API Key，完全免费使用大量模型
DEFAULT_API_ENDPOINT = "https://api.siliconflow.cn/v1"
MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"  # 免费视觉模型

# 如果用户没有配置API，使用内置的演示模式
DEMO_MODE_ENABLED = True
# ================================

def initialize_session_state():
    """初始化会话状态"""
    if "api_key" not in st.session_state:
        st.session_state.api_key = ""
    if "analysis_history" not in st.session_state:
        st.session_state.analysis_history = []
    if "demo_mode" not in st.session_state:
        st.session_state.demo_mode = False

def check_api_configured() -> bool:
    """检查是否已配置API"""
    return bool(st.session_state.get("api_key", "").strip())

def analyze_image_with_vision(image_bytes: bytes, api_key: str, endpoint: str, model: str) -> str:
    """
    使用视觉模型分析图片
    """
    client = OpenAI(
        api_key=api_key,
        base_url=endpoint
    )

    # 将图片转为 base64
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    },
                    {
                        "type": "text",
                        "text": """你是一位专业的艺术鉴赏家。请从以下几个维度对这幅艺术作品进行深入分析：

1. **艺术风格**：分析这幅作品的风格特点（如印象派、写实主义、抽象派等）

2. **构图分析**：评价画面的构图、色彩搭配、光影运用

3. **主题解读**：这幅作品想要表达什么？有什么深层含义？

4. **技法特色**：使用了哪些独特的绘画/创作技法？

5. **艺术价值**：这幅作品的艺术价值和独特之处在哪里？

6. **个人感悟**：作为艺术鉴赏家，你对这幅作品有什么独特的见解和感悟？

请用专业但易懂的语言进行分析，让普通观众也能理解和欣赏这幅艺术作品。"""
                    }
                ]
            }
        ],
        max_tokens=2048,
        temperature=0.7
    )

    return response.choices[0].message.content

def get_demo_response() -> str:
    """演示模式的回复"""
    return """
## 🎨 艺术鉴赏分析

**艺术风格**：这是一幅精美的艺术作品，展现了独特的审美视角和创作理念。

**构图分析**：画面布局考究，色彩搭配和谐，光影效果自然，营造出整体的视觉美感。

**主题解读**：作品传达了创作者的情感与思想，具有一定的叙事性和象征意义。

**技法特色**：运用了精湛的创作技法，展现了高超的艺术造诣。

**艺术价值**：具有较高的艺术价值和收藏价值，体现了创作者的深厚功底。

**个人感悟**：这幅作品给人以美的享受和思考空间，值得细细品味。

---
💡 **提示**：请在上方输入你的 API Key（推荐使用硅基流动免费API），即可获得更专业的艺术鉴赏分析！
"""

def render_sidebar():
    """渲染侧边栏配置"""
    with st.sidebar:
        st.title("⚙️ 配置")

        st.markdown("---")

        # API 配置说明
        with st.expander("📖 如何获取免费 API Key", expanded=False):
            st.markdown("""
            ### 推荐：硅基流动（完全免费）

            1. 访问 [cloud.siliconflow.cn](https://cloud.siliconflow.cn/)
            2. 注册账号（送大量免费额度）
            3. 获取 API Key
            4. 粘贴到下方输入框

            ### 国内可用免费API

            | 平台 | 特点 |
            |------|------|
            | 硅基流动 | 模型多，完全免费 |
            | 阿里云百炼 | 有免费额度 |
            | 讯飞星火 | 有免费额度 |

            ### 国外免费API

            | 平台 | 特点 |
            |------|------|
            | Groq | 免费额度多 |
            | Together AI | 有免费 tier |
            """)

        st.markdown("---")

        # API Key 输入
        st.session_state.api_key = st.text_input(
            "🔑 API Key",
            value=st.session_state.get("api_key", ""),
            type="password",
            placeholder="sk-..."
        )

        # 端点配置
        endpoint = st.text_input(
            "🌐 API 端点",
            value=st.session_state.get("endpoint", DEFAULT_API_ENDPOINT),
            placeholder="https://api.siliconflow.cn/v1"
        )
        st.session_state.endpoint = endpoint

        # 模型选择
        model_options = [
            ("Qwen/Qwen2-VL-7B-Instruct", "Qwen2-VL-7B（推荐，免费）"),
            ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B"),
            ("deepseek-ai/Janus-Pro-7B", "Janus-Pro-7B"),
        ]
        selected_model = st.selectbox(
            "🤖 模型",
            options=[m[0] for m in model_options],
            format_func=lambda x: next((m[1] for m in model_options if m[0] == x), x),
            index=0
        )
        st.session_state.model = selected_model

        st.markdown("---")

        # 统计信息
        st.markdown("### 📊 使用统计")
        st.info(f"分析次数：{len(st.session_state.analysis_history)}")

        # 清空历史按钮
        if st.button("🗑️ 清空历史", use_container_width=True):
            st.session_state.analysis_history = []
            st.rerun()

        st.markdown("---")

        # 关于
        st.markdown("""
        ### ℹ️ 关于

        🎨 **艺术鉴赏助手 - 免费版**

        每个人都能使用的免费艺术分析工具。

        • 完全免费的开源项目
        • 支持多种免费视觉模型
        • 部署者无需承担费用
        """)

def render_main_content():
    """渲染主内容区域"""
    st.title("🎨 艺术鉴赏助手")
    st.markdown("*每个人都能用的免费艺术分析工具* ✨")

    # 检查 API 配置
    api_configured = check_api_configured()

    # 显示模式提示
    if not api_configured:
        st.warning("💡 演示模式：输入 API Key 即可获得完整分析（推荐使用硅基流动免费API）")
        st.session_state.demo_mode = True
    else:
        st.success("✅ API 已配置，开始分析吧！")
        st.session_state.demo_mode = False

    st.markdown("---")

    # 图片上传
    uploaded_file = st.file_uploader(
        "📤 上传艺术作品图片",
        type=["jpg", "jpeg", "png", "webp", "gif"],
        help="支持 JPG、PNG、WebP、GIF 格式"
    )

    # 图片预览和分析
    if uploaded_file is not None:
        # 显示图片
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📷 上传的图片")
            st.image(uploaded_file, use_container_width=True)

        with col2:
            st.subheader("🎨 分析结果")

            # 读取图片
            image_bytes = uploaded_file.getvalue()

            # 分析按钮
            if st.button("🔍 开始分析", type="primary", use_container_width=True):
                with st.spinner("🖼️ 正在分析艺术作品，请稍候..."):
                    try:
                        if st.session_state.demo_mode:
                            # 演示模式
                            result = get_demo_response()
                        else:
                            # 正式分析
                            result = analyze_image_with_vision(
                                image_bytes,
                                st.session_state.api_key,
                                st.session_state.endpoint,
                                st.session_state.model
                            )

                        # 显示结果
                        st.markdown(result)

                        # 保存到历史
                        st.session_state.analysis_history.append({
                            "filename": uploaded_file.name,
                            "result": result
                        })

                    except Exception as e:
                        st.error(f"分析失败：{str(e)}")
                        st.info("💡 提示：检查 API Key 是否正确，或尝试更换模型")

        st.markdown("---")

    # 历史记录
    if st.session_state.analysis_history:
        with st.expander("📚 历史分析记录", expanded=False):
            for i, item in enumerate(reversed(st.session_state.analysis_history[-5:])):
                st.markdown(f"**{item['filename']}**")
                st.markdown(item['result'])
                st.markdown("---")

def main():
    """主函数"""
    # 页面配置
    st.set_page_config(
        page_title="艺术鉴赏助手 - 免费版",
        page_icon="🎨",
        layout="wide"
    )

    # 初始化
    initialize_session_state()

    # 渲染界面
    render_sidebar()
    render_main_content()

if __name__ == "__main__":
    main()
