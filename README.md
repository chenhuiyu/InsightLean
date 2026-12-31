# InsightLean — 学术论文中译英助手

[![Last commit](https://img.shields.io/github/last-commit/chenhuiyu/InsightLean)](https://github.com/chenhuiyu/InsightLean/commits)
[![Stars](https://img.shields.io/github/stars/chenhuiyu/InsightLean?style=flat)](https://github.com/chenhuiyu/InsightLean/stargazers)

把中文土木工程与力学论文段落译成学术英语。输入一段中文，点击 **Translate!**，对照原文检查专业术语和量纲。

[翻译入口](InsightLearn.py) · [离线测试](test_app.py) · [英文学术润色工具](https://github.com/chenhuiyu/LinguaShine)

## 示例

| 中文原文 | 参考译文 |
| --- | --- |
| 当围压为 3 MPa 时，试样的峰值强度提高了 12%。 | At a confining pressure of 3 MPa, the peak strength of the specimen increased by 12%. |

“提高了 12%”表示相对变化，译文需保留 *by*。此例用于人工复核。

## 用一对句子检查译文

保持“围压为 3 MPa”不变，只改最后几个字。

| 原文 | 应保留的英文含义 |
| --- | --- |
| 孔隙率降低了 12% | porosity decreased **by 12%** |
| 孔隙率降至 12% | porosity decreased **to 12%** |

假设初始孔隙率为 25%，第一句对应 22%，第二句对应 12%。如果两句译文一样，先修正数值关系，再润色语法。

## 本地运行

从仓库根目录执行以下命令。Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-app.txt
python -m unittest test_app
streamlit run InsightLearn.py
```

在运行前设置环境变量 `OPENAI_API_KEY`，也可以在本机 Streamlit secrets 中配置同名字段。模型默认使用 `gpt-4o-mini`，可通过 `OPENAI_MODEL` 更换为支持温度参数的聊天模型。不要提交密钥文件。

## 如何验证

单元测试检查空输入、缺少密钥和模拟响应，不访问外部 API。真实提交会将正文发送给 OpenAI，可能产生费用。请使用可共享的示例，核对数字、单位、符号以及不确定性措辞。

`requirements-app.txt` 只包含翻译界面所需依赖。仓库已有的完整依赖文件保留给其他实验。若密钥曾进入提交历史，请到服务端撤销后重新生成。

## 另一个入口

[main.py](main.py) 是早期的 PDF 问答实验，使用独立的向量检索依赖与配置。上述安装与离线测试只覆盖 `InsightLearn.py` 翻译流程。

---

[Project map · 项目地图](https://github.com/chenhuiyu/chenhuiyu.github.io#项目地图--project-map) · [Polish English prose](https://github.com/chenhuiyu/LinguaShine)
