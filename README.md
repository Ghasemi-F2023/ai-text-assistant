# AI Text Assistant — RAG System

A local RAG (Retrieval-Augmented Generation) system for document processing, hybrid retrieval using Qdrant and embeddings, and intelligent text answering with local LLMs.

---

## Features

- Parsing and preprocessing of PDF, DOCX, and TXT documents
- Chunking and embedding generation using `BAAI/bge-m3`
- Vector storage and hybrid retrieval using Qdrant
- Local LLM inference using Qwen2-7B-Instruct (GGUF)
- Web interface for chat and classification editing
- Docker support
- Fire-safety domain classification and intent routing

---

## Required Local Models

Model weights are not stored in this repository due to their large size and GitHub storage limits. They are excluded via `.gitignore`. You must download the following models locally and place them in the specified paths before running the project.

### 1. Embedding / RAG Model: BGE-M3

- **Model:** `BAAI/bge-m3`
- **Hugging Face:** https://huggingface.co/BAAI/bge-m3
- **Expected local path:**

```text
bge-m3-model/
```

**Download using Git LFS:**

```bash
git lfs install
git clone https://huggingface.co/BAAI/bge-m3 bge-m3-model
```

**Or download using Hugging Face CLI:**

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download BAAI/bge-m3 --local-dir bge-m3-model
```

> **Note:** If you use `git clone`, remove the hidden `.git` folder inside `bge-m3-model/` to avoid conflicts with the main project repository.

---

### 2. Large Language Model (LLM): Qwen2-7B-Instruct GGUF (Q5_K_M)

- **Model:** `Qwen2-7B-Instruct-GGUF`
- **Quantization:** `Q5_K_M`
- **Official Hugging Face:** https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF
- **Alternative mirror:** https://huggingface.co/bartowski/Qwen2-7B-Instruct-GGUF
- **Expected local path:**

```text
models/qwen2-7b-instruct-q5_k_m.gguf
```

**Download using Hugging Face CLI:**

```bash
huggingface-cli download Qwen/Qwen2-7B-Instruct-GGUF qwen2-7b-instruct-q5_k_m.gguf --local-dir models
```

Alternatively, download `qwen2-7b-instruct-q5_k_m.gguf` manually from Hugging Face and place it in the `models/` directory.

---

## Expected Project Structure

```text
rag-system/
├── bge-m3-model/
│   ├── config.json
│   ├── model files...
│   ├── tokenizer.json
│   └── ...
├── models/
│   └── qwen2-7b-instruct-q5_k_m.gguf
├── data/
│   ├── embeddings/
│   └── raw/
├── src/
├── static/
├── templates/
├── main.py
├── requirements.txt
├── .env.example
├── Dockerfile
└── docker-compose.yml
```

> **Note:** Large model weights (`bge-m3-model/`, `models/*.gguf`), vector databases (`qdrant_db/`), uploads, logs, and local `.db` files are excluded from Git via `.gitignore`.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Ghasemi-F2023/ai-text-assistant.git
cd ai-text-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# Linux / macOS:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and update the values as needed:

```bash
# Windows:
copy .env.example .env
```

### 5. Download models

Follow the [Required Local Models](#required-local-models) section and place `bge-m3` and `qwen2-7b-instruct-q5_k_m.gguf` in their expected paths.
