

# Qwen-RAG-Agent: 基于通义千问与 LangChain 1.x 的智能多格式知识库

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![LangChain Version](https://img.shields.io/badge/LangChain-1.x%20(Latest)-green.svg)](https://github.com/langchain-ai/langchain)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.37-red.svg)](https://streamlit.io/)

本项目是一个基于 **通义千问 (Qwen3-Max)** 大模型与 **LangChain 1.x (最新版)** 架构构建的 RAG（检索增强生成）智能体应用。项目采用先进的 LCEL 管道架构，实现了高效的文档解析、向量检索与流式对话功能。

## 🌟 核心亮点

-   **前沿架构**：深度采用 **LangChain 1.x 原生 LCEL (表达式语言)** 架构。相比旧版 Chain 模式，实现了完全的组件化解耦，支持更灵活的检索逻辑与流式数据处理。
-   **Qwen3-Max 深度集成**：适配阿里最新发布的 **Qwen3-Max** 大模型，通过 OpenAI 兼容协议实现高性能对话生成。
-   **全格式支持**：一键解析 PDF, Word (.docx), CSV, YAML, JSON 及纯文本格式。
-   **持久化存储**：集成 **ChromaDB** 向量数据库，支持知识库的本地持久化与增量更新（存储于 `my_db/` 目录）。
-   **极致交互**：基于 **Streamlit** 打造打字机式流式输出效果，并具备对话历史回溯能力。

## 🛠️ 技术栈

-   **LLM**: 通义千问 (Qwen3-Max)
-   **框架**: LangChain 1.2.15+ (LCEL)
-   **向量数据库**: ChromaDB
-   **嵌入模型**: 阿里云 text-embedding-v2
-   **前端**: Streamlit

## 📂 项目结构
```text
D:\agent\
├── .venv/               # Python 虚拟环境
└── agent/               # 项目核心目录 (代码所在处)
    ├── app.py           # 主程序逻辑
    ├── .env             # 环境变量 (API Key，不上传)
    ├── .gitignore       # Git 忽略配置
    ├── requirements.txt # 项目依赖清单
    ├── README.md        # 项目说明文档
    └── .idea/           # PyCharm 配置文件
```

## 🚀 快速开始

### 1. 克隆仓库
```bash
git clone https://github.com/你的用户名/你的仓库名.git
```

### 2. 进入项目核心目录
**注意：核心代码位于 `agent` 文件夹内。**
```bash
cd agent
```

### 3. 安装依赖
建议使用 Python 3.10 环境：
```bash
pip install -r requirements.txt
```

### 4. 配置环境变量
在 `agent/` 目录下创建 `.env` 文件，填入你的阿里云 API Key：
```env
DASHSCOPE_API_KEY=你的真实Key
```

### 5. 启动应用
```bash
streamlit run app.py
```





