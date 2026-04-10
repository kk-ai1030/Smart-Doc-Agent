import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# --- 引入现代 LangChain 组件 ---
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader, TextLoader, CSVLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. 页面初始化配置
load_dotenv()
st.set_page_config(page_title="Qwen 万能知识库", layout="wide", page_icon="🤖")

# 自定义界面样式
st.markdown("""
    <style>
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    .stSidebar { background-color: #f8f9fa; }
    </style>
    """, unsafe_allow_html=True)

# 2. 模型与配置检查
if not os.getenv("DASHSCOPE_API_KEY"):
    st.error("❌ 未发现 API Key，请在 .env 文件中配置 DASHSCOPE_API_KEY")
    st.stop()

# 定义 LLM (通义千问 Qwen3-Max)
llm = ChatOpenAI(
    model_name="qwen3-max",
    openai_api_key=os.getenv("DASHSCOPE_API_KEY"),
    openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    streaming=True,
    temperature=0.7
)

# 定义向量嵌入模型 (阿里云 Embedding)
embeddings = OpenAIEmbeddings(
    model="text-embedding-v2",
    openai_api_key=os.getenv("DASHSCOPE_API_KEY"),
    openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 3. Session 状态维护 (修正了路径检测 Bug)
DB_PATH = "./my_db"

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    # 统一检查 my_db 路径
    if os.path.exists(DB_PATH):
        st.session_state.vector_store = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    else:
        st.session_state.vector_store = None


# --- 函数：通用文档加载逻辑 ---
def get_docs_loader(file_path):
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == '.pdf': return PyPDFLoader(file_path)
    if ext in ['.docx', '.doc']: return Docx2txtLoader(file_path)
    if ext == '.csv': return CSVLoader(file_path, encoding='utf-8')
    # YAML/JSON/TXT 全部统一用 TextLoader 处理
    if ext in ['.yaml', '.yml', '.txt', '.json']: return TextLoader(file_path, encoding='utf-8')
    return None


# --- 侧边栏：知识库管理 ---
with st.sidebar:
    st.title("📂 知识库管理")
    uploaded_file = st.file_uploader(
        "上传文档 (PDF, Word, CSV, TXT, JSON, YAML)",
        type=["pdf", "docx", "doc", "csv", "txt", "json", "yaml", "yml"]
    )

    if uploaded_file and st.button("🚀 点击解析并存入知识库"):
        with st.spinner("正在解析并构建向量索引..."):
            suffix = os.path.splitext(uploaded_file.name)[-1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(uploaded_file.getbuffer())
                temp_path = tf.name

            try:
                loader = get_docs_loader(temp_path)
                if loader:
                    raw_docs = loader.load()
                    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=70)
                    final_splits = splitter.split_documents(raw_docs)

                    # 存入 my_db
                    st.session_state.vector_store = Chroma.from_documents(
                        documents=final_splits,
                        embedding=embeddings,
                        persist_directory=DB_PATH
                    )
                    st.success(f"✅ '{uploaded_file.name}' 已存入知识库！")
                else:
                    st.error("不支持的文件格式")
            except Exception as e:
                st.error(f"解析出错: {e}")
            finally:
                os.remove(temp_path)

    if st.button("🗑️ 清空知识库"):
        if os.path.exists(DB_PATH):
            import shutil

            shutil.rmtree(DB_PATH)
        st.session_state.vector_store = None
        st.rerun()

# --- 主界面：对话交互 ---
st.subheader("💬 AI 智能助手 (Qwen3-Max)")

# 展示历史对话
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 聊天输入
if prompt := st.chat_input("基于上传的知识库向我提问..."):
    # 1. 展示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. 生成助手回答
    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            ans = "请先在左侧上传文档，我才能基于您的知识库进行回答。"
            st.warning(ans)
            st.session_state.messages.append({"role": "assistant", "content": ans})
        else:
            # --- [LCEL 核心逻辑] ---
            # 1. 定义 Prompt 模板
            rag_prompt = ChatPromptTemplate.from_template("""
            你是一个专业助手。请参考以下【上下文】信息回答【问题】。
            如果上下文中没有提到相关内容，请回答你不知道，不要胡编乱造。

            【上下文】: {context}
            【问题】: {input}

            回答要求：逻辑清晰，使用 Markdown 格式。
            """)

            # 2. 定义检索器
            retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})


            # 3. 文档格式化辅助函数
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)


            # 4. 构建 LCEL 链 (使用管道符 |)
            # 流程：用户输入 -> 检索并格式化文档 -> 填充模板 -> 调用模型 -> 解析输出
            rag_chain = (
                    {"context": retriever | format_docs, "input": RunnablePassthrough()}
                    | rag_prompt
                    | llm
                    | StrOutputParser()
            )

            # 5. 执行流式生成
            with st.spinner("正在检索文档并思考..."):
                res_area = st.empty()
                full_res = ""

                # 直接调用 rag_chain.stream
                for chunk in rag_chain.stream(prompt):
                    full_res += chunk
                    res_area.markdown(full_res + "▌")

                res_area.markdown(full_res)

            st.session_state.messages.append({"role": "assistant", "content": full_res})