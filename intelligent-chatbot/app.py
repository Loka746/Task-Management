import streamlit as st
from langchain.llms import OpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document

st.title("Intelligent Chatbot with Contextual Memory")

api_key = st.text_input("Enter your OpenAI API Key", type="password")

if api_key:
    llm = OpenAI(temperature=0.7, openai_api_key=api_key)
    embeddings = OpenAIEmbeddings(openai_api_key=api_key)

    # Default knowledge base
    default_text = """
    This is an intelligent chatbot built with LangChain and Streamlit.
    It uses OpenAI's GPT models for responses.
    It has contextual memory to remember previous conversations.
    It can retrieve knowledge from uploaded documents or default text.
    """
    default_docs = [Document(page_content=default_text)]

    uploaded_file = st.file_uploader("Upload a text document for custom knowledge base (optional)", type="txt")

    if uploaded_file is not None:
        # Load uploaded document
        string_data = uploaded_file.read().decode("utf-8")
        docs = [Document(page_content=string_data)]
    else:
        docs = default_docs

    # Split documents
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(docs)

    # Create vector store
    vectorstore = FAISS.from_documents(split_docs, embeddings)

    # Memory
    memory = ConversationBufferWindowMemory(k=5, memory_key="chat_history", return_messages=True)

    # QA Chain
    qa = ConversationalRetrievalChain.from_llm(llm, vectorstore.as_retriever(), memory=memory)

    # Chat interface
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask me anything!"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response = qa({"question": prompt})["answer"]
            st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})

else:
    st.write("Please enter your OpenAI API Key to start.")
