![Medical Q&A Chatbot](assets/banner.svg)

# AI Medical Q&A Chatbot

Type a disease name and a question. The app finds the matching section of the Wikipedia article (symptoms, causes, treatment, diagnosis or prevention) and shows it as the answer.

> For learning only. This is **not** medical advice. Please ask a doctor about any health problem.

## How it works

1. Your question is translated to English, so you can ask in other languages.
2. The app reads the Wikipedia page for the disease and picks out the medical sections.
3. A sentence model (`all-MiniLM-L6-v2`) finds the section closest to your question.
4. If the match score is below 0.65, it says it does not know.

## Run it

```bash
git clone https://github.com/VAbhishek12/AI-Medical-Q-A-Chatbot.git
cd AI-Medical-Q-A-Chatbot
pip install -r requirements.txt
streamlit run APP.py
```

## Built with

Python · Streamlit · Sentence Transformers · Wikipedia API · deep-translator
