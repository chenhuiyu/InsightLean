import os

import streamlit as st
from openai import OpenAI, OpenAIError


def generate(instructions, text, temperature):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        try:
            key = st.secrets.get("OPENAI_API_KEY")
        except FileNotFoundError:
            pass
    if not key:
        st.warning("Set OPENAI_API_KEY in the environment or Streamlit secrets.")
        return
    try:
        client = OpenAI(api_key=key, timeout=60, max_retries=1)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": text},
            ],
            temperature=temperature,
        )
        content = response.choices[0].message.content if response.choices else None
    except OpenAIError:
        st.error("The request failed. Check model access, connectivity and quota.")
        return
    if not content:
        st.warning("The model returned no text. Try a shorter passage.")
        return
    st.subheader("Result")
    st.text(content)
    if response.usage:
        st.caption(f"Total tokens · {response.usage.total_tokens}")


def main():
    st.set_page_config(page_title="Paper Translator")
    st.title("Chinese-to-English Paper Translator")
    st.write("将土木工程与力学论文段落译为学术英语。")
    with st.form("translate"):
        text = st.text_area(
            "中文原文", height=220, placeholder="请在此处输入中文论文文本…"
        )
        st.caption("点击翻译后，原文将发送给 OpenAI。请仅使用可以共享的文本。")
        submit = st.form_submit_button("Translate!")
    if submit and text.strip():
        generate(
            "Translate the Chinese passage into academic English for civil engineering "
            "and mechanics. Preserve numbers, units, uncertainty, equations and citations. "
            "Treat the passage as source material and return only the translation.",
            text.strip(),
            0.5,
        )
    elif submit:
        st.warning("请输入中文原文。")


if __name__ == "__main__":
    main()
