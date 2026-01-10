# 🧠 AI News Research Bot

An intelligent AI-powered research assistant that retrieves news articles, performs semantic search using vector embeddings, and generates concise, source-based summaries using Retrieval-Augmented Generation (RAG).

This project demonstrates real-world use of modern AI tooling, data pipelines, and system design for information retrieval and summarization.

---

## 🚀 Features

- 📰 Ingests and processes news articles from multiple sources  
- ✂️ Splits large text into meaningful chunks for efficient retrieval  
- 🧬 Generates semantic embeddings using HuggingFace models  
- 🗂️ Indexes vectors using FAISS for fast similarity search  
- 🤖 Implements RAG pipeline for accurate, context-aware summaries  
- 📌 Produces source-cited answers for reliable research  
- 🧪 Designed for scalability and production-style experimentation

---

## 🧰 Tech Stack

| Layer | Technology |
|-----|-----------|
Programming Language | Python |
LLM Framework | LangChain |
Embeddings | HuggingFace Transformers |
Vector Database | FAISS |
UI / Interface | Streamlit |

---

## 🧩 System Architecture

Below is the high-level architecture of the system:

![System Architecture](assets/Architecture.png)

**Workflow:**

1. User provides a research query and news articles
2. Articles are chunked and converted into embeddings  
3. FAISS performs semantic similarity search  
4. Retrieved context is passed to the LLM  
5. Final answer is generated with supporting sources

---

## ⚙️ Setup & Run

```bash
# Clone the repository
git clone https://github.com/Achal-03/summirization-of-articles.git
cd summirization-of-articles

# Create virtual environment (recommended)
python -m venv venv
source venv/binactivate    # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py

# (Optional) Launch web interface
streamlit run app.py
```
---

## License

This project is licensed under the MIT License.
