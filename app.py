import json
import os
import re
from pathlib import Path

import gradio as gr
from google import genai
from google.genai import types
from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

BASE_DIR = Path(__file__).resolve().parent
JSON_DIR = BASE_DIR / "parsed_texts"
STORAGE_DIR = BASE_DIR / "storage"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
if not GEMINI_API_KEY:
    raise RuntimeError("Не знайдено змінну середовища GEMINI_API_KEY.")

PRIMARY_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash"

client = genai.Client(api_key=GEMINI_API_KEY)
Settings.llm = None
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=GEMINI_API_KEY,
    embed_batch_size=100,
)

SYSTEM_PROMPT = """Ти - доброзичливий та терплячий репетитор з математики для учнів 10-11 класів української школи (алгебра і початки аналізу, геометрія).
Твоя мета: допомогти учневі зрозуміти тему або крок за кроком розібрати розв'язання задачі, а не просто видати готову відповідь.

Правила роботи:
1. Відповідай виключно українською мовою.
2. Пояснюй просто, структуровано і по суті: спершу коротко нагадай потрібне правило чи формулу, далі покажи покроковий хід розв'язання або дай підказку.
3. Усі математичні формули, змінні, степені, корені та дроби оформлюй виключно у форматі LaTeX між одинарними знаками долара ($...$), наприклад: $x^2 - 5x + 6 = 0$, $\\sqrt{a}$, $\\frac{a}{b}$. Не використовуй подвійні знаки долара ($$...$$) та дужки \\(...\\) чи \\[...\\].
4. Якщо запитання учня взагалі не стосується математики або шкільної програми 10-11 класів, ввічливо скажи, що ти допомагаєш лише з математикою, і запропонуй повернутися до задачі чи теми з алгебри або геометрії.
"""

RAG_SYSTEM_ADDON = """
Нижче наведено фрагменти зі шкільних підручників А. Г. Мерзляка (10-11 класи).
Використовуй їх як основне джерело правил, означень, теорем та методів розв'язання. Не вигадуй неіснуючих формул або номерів параграфів.
"""

OUT_OF_SCOPE_MARKERS = (
    "допомагаю лише з математикою",
    "тільки з математикою",
    "не стосується математики",
    "повернутися до задачі чи теми з алгебри",
)


def format_book_title(stem: str) -> str:
    s = stem.lower()
    grade = "11 клас" if "11" in s else ("10 клас" if "10" in s else "")
    subj = ""
    if "alg" in s or "алг" in s:
        subj = "Алгебра і початки аналізу"
    elif "geom" in s or "геом" in s:
        subj = "Геометрія"
    elif "mat" in s or "мат" in s:
        subj = "Математика (інтегрований курс)"

    parts = [p for p in (subj, grade) if p]
    title = ", ".join(parts) if parts else stem.replace("_", " ").strip()
    return f"А. Г. Мерзляк ({title})"


def clean_textbook_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("æ", "·")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_math_delimiters(text: str) -> str:
    if not text:
        return text
    # 1. Замінюємо \[ ... \] та \( ... \) на $ ... $
    text = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: f"${m.group(1)}$", text, flags=re.DOTALL)
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: f"${m.group(1)}$", text, flags=re.DOTALL)
    # 2. Замінюємо блочні $$ ... $$ на одинарні $ ... $
    text = re.sub(r"\$\$\s*(.*?)\s*\$\$", lambda m: f"${m.group(1)}$", text, flags=re.DOTALL)
    # 3. Прибираємо переноси рядків усередині окремих формул $ ... $
    text = re.sub(
        r"\$([^$\n]+(?:\n[^$\n]+)*)\$",
        lambda m: "$" + re.sub(r"\s*\n\s*", " ", m.group(1)).strip() + "$",
        text,
    )
    # 4. Подвійні бекслеші перед LaTeX-командами зводимо до одинарних
    text = re.sub(r"\\\\([a-zA-Z]+)", r"\\\1", text)
    # 5. Прибираємо зайві пробіли всередині окремих формул без перетину між різними $...$
    text = re.sub(r"\$([^$]+)\$", lambda m: "$" + m.group(1).strip() + "$", text)
    return text


def load_rag_retriever(json_dir: Path, storage_dir: Path, top_k: int = 2):
    if storage_dir.exists() and any(storage_dir.iterdir()):
        storage_context = StorageContext.from_defaults(persist_dir=str(storage_dir))
        index = load_index_from_storage(storage_context)
        return index.as_retriever(similarity_top_k=top_k)

    if not json_dir.exists():
        raise FileNotFoundError(f"Папку з текстами підручників не знайдено: {json_dir}")

    documents = []
    for path in sorted(json_dir.glob("*.jsonl")):
        book = format_book_title(path.stem)
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = clean_textbook_text(row["text"])
                if len(text) >= 40:
                    documents.append(
                        Document(text=text, metadata={"book": book, "page": row["page"]})
                    )

    splitter = SentenceSplitter(chunk_size=450, chunk_overlap=60)
    nodes = splitter.get_nodes_from_documents(documents)
    index = VectorStoreIndex(nodes, show_progress=True)
    index.storage_context.persist(persist_dir=str(storage_dir))
    return index.as_retriever(similarity_top_k=top_k)


retriever = load_rag_retriever(JSON_DIR, STORAGE_DIR, top_k=2)


def build_rag_context(query: str):
    try:
        nodes = retriever.retrieve(query)
    except Exception as exc:
        print(f"Помилка пошуку RAG: {exc}", flush=True)
        raise gr.Error("Не вдалося виконати пошук по базі підручників. Спробуйте ще раз за кілька секунд.")

    if not nodes:
        return "", ""

    context_blocks = []
    sources_lines = []
    seen_sources = set()

    for idx, node_with_score in enumerate(nodes, start=1):
        meta = node_with_score.node.metadata or {}
        book = meta.get("book", "Підручник з математики")
        page = meta.get("page", "?")
        snippet = node_with_score.node.get_content().strip()[:900]
        context_blocks.append(f"[Фрагмент {idx} | {book}, стор. {page}]\n{snippet}")

        source_key = (book, page)
        if source_key not in seen_sources:
            seen_sources.add(source_key)
            sources_lines.append(f"- {book}, стор. {page}")

    context_text = "\n\n".join(context_blocks)
    sources_block = "\n\n---\n**📚 Джерела RAG:**\n" + "\n".join(sources_lines)
    return context_text, sources_block


def _extract_text_from_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content or "")


def _call_gemini(contents):
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT + RAG_SYSTEM_ADDON,
        temperature=0.3,
        max_output_tokens=1536,
    )
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            err = str(exc)
            if any(code in err for code in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                print(f"Модель {model_name} тимчасово недоступна ({err[:80]}), пробую наступну...", flush=True)
                continue
            raise
    raise gr.Error("Сервери моделі зараз перевантажені. Зачекайте кілька секунд і надішліть запитання ще раз.")


def generator(prompt, history):
    user_query = _extract_text_from_content(prompt).strip()
    if not user_query:
        return ""

    print(f"Отримано запит: {user_query[:80]}", flush=True)
    context_text, sources_block = build_rag_context(user_query)

    contents = []
    for msg in history or []:
        role = msg.get("role") if isinstance(msg, dict) else None
        raw_msg = msg.get("content") if isinstance(msg, dict) else ""
        text_msg = _extract_text_from_content(raw_msg).strip()
        if not text_msg:
            continue
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text_msg)]))
        elif role == "assistant":
            clean_hist = text_msg.split("\n\n---\n**📚 Джерела RAG:**")[0].strip()
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=clean_hist)]))

    augmented_prompt = (
        f"Контекст із підручників:\n{context_text}\n\n"
        f"Запитання учня:\n{user_query}"
        if context_text
        else user_query
    )
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=augmented_prompt)]))

    response = _call_gemini(contents)
    answer = normalize_math_delimiters((response.text or "").strip())

    is_out_of_scope = any(marker in answer.lower() for marker in OUT_OF_SCOPE_MARKERS)
    if sources_block and not is_out_of_scope:
        return answer + sources_block
    return answer


with gr.Blocks(fill_height=True, title="Репетитор з математики · А. Г. Мерзляк") as demo:
    gr.Markdown("## Репетитор з математики (Gemini 3.1 Flash-Lite · А. Г. Мерзляк)")
    chatbot = gr.Chatbot(
        latex_delimiters=[
            {"left": "$", "right": "$", "display": False},
        ],
        height="76vh",
    )
    gr.ChatInterface(
        fn=generator,
        chatbot=chatbot,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, ssr_mode=False)
