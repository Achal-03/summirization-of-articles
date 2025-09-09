import os
import streamlit as st
import pickle
import time
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Ensure environment variables are loaded before using them
load_dotenv()

st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_openai.pkl"

main_placeholder = st.empty()

#Check if the API key is loaded and provide a clear error if not
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("Groq API key not found. Please check your .env file and ensure GROQ_API_KEY is set.")
    st.stop()


llm = ChatGroq(
    api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",  # or "gemma-7b-it"
    temperature=0.7,
    max_tokens=1000
)

if process_url_clicked:
    # Filter out empty URLs
    urls = [url for url in urls if url]
    if not urls:
        st.warning("Please enter at least one valid URL.")
    else:
        loader = UnstructuredURLLoader(urls=urls)
        main_placeholder.text("Data Loading...Started...✅✅✅")
        data = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            separators=['\n\n', '\n', '.', ','],
            chunk_size=1000
        )
        main_placeholder.text("Text Splitter...Started...✅✅✅")
        docs = text_splitter.split_documents(data)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore_openai = FAISS.from_documents(docs, embeddings)
        pkl = vectorstore_openai.serialize_to_bytes()
        main_placeholder.text("Embedding Vector Started Building...✅✅✅")
        time.sleep(2)

        with open(file_path, "wb") as f:
            pickle.dump(pkl, f)

query = main_placeholder.text_input("Question: ")

if query:
    if os.path.exists(file_path):
        try:
            with open(file_path, "rb") as f:
                pkl = pickle.load(f)
                vectorstore = FAISS.deserialize_from_bytes(
                    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
                    serialized=pkl,
                    allow_dangerous_deserialization=True
                )
                chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())
                result = chain({"question": query}, return_only_outputs=True)
                st.header("Answer")
                st.write(result["answer"])

                sources = result.get("sources", "")
                if sources:
                    st.subheader("Sources:")
                    sources_list = sources.split("\n")
                    for source in sources_list:
                        st.write(source)
        except Exception as e:
            st.error(f"Error processing your question: {str(e)}")
            st.info("This might be due to rate limiting or an invalid API key. Please check your setup and try again.")
    else:
        st.warning("Please process some URLs first before asking a question.")