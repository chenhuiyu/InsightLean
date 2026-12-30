# InsightLean — 学术论文中译英助手

[![Last commit](https://img.shields.io/github/last-commit/chenhuiyu/InsightLean)](https://github.com/chenhuiyu/InsightLean/commits)
[![Stars](https://img.shields.io/github/stars/chenhuiyu/InsightLean?style=flat)](https://github.com/chenhuiyu/InsightLean/stargazers)

把中文学术文本译成专业英文的 Streamlit 小工具，提示词针对**土木工程与力学**论文的学术语气调校。

## 功能

- 中文论文段落 → 学术英文译文（Chinese-to-English Paper Translator）
- 基于 LangChain + OpenAI 模型，温度 0.5，兼顾准确与流畅
- 仓库内附一篇示例论文 PDF（`1-s2.0-S0920410521012511-main.pdf`）

## 本地运行

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=<your-key>   # 用环境变量注入，不要写进代码
streamlit run InsightLearn.py
```

> ⚠️ 早期版本把 API key 写在了代码里。请勿复用任何历史提交中的 key——应已吊销轮换；新代码一律走环境变量。

## 技术栈

Python · Streamlit · LangChain · OpenAI API
