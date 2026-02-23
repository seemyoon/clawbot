# OpenClaw — Local AI Agent

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com) installed and running

## Setup

1. Clone the repo and create a virtual environment:
```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
```

2. Pull an Ollama model:
```bash
   ollama pull qwen2.5:3b
   # or for high-spec machines:
   ollama pull llama3.1
```

3. Run the app:
```bash
   streamlit run app.py
```

Open **http://localhost:8501** in your browser.