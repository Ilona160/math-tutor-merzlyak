import gc
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import gradio as gr
from google import genai
from google.genai import types
from llama_index.core import (
    Document,
    QueryBundle,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
if not GEMINI_API_KEY:
    raise RuntimeError(
        "Не знайдено змінну середовища GEMINI_API_KEY. "
        "Задайте її в налаштуваннях PyCharm або Render."
    )

client = genai.Client(api_key=GEMINI_API_KEY)
PRIMARY_MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

Settings.llm = None
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    api_key=GEMINI_API_KEY,
    embed_batch_size=100,
    embedding_config=types.EmbedContentConfig(output_dimensionality=768),
)

SYSTEM_PROMPT = (
    "Ти — досвідчений, доброзичливий вчитель-репетитор з математики. "
    "Відповідай виключно українською мовою. Спеціалізуйся на поясненні теорем "
    "(умови, твердження, інтуїція, логіка доведення та межі застосовності) "
    "і покроковому розв'язанні задач. "
    "Кожен крок розв'язання починай з нового абзацу з порожнім рядком перед ним.\n"
    "Правила запису формул:\n"
    "- Усі математичні вирази та рівняння бери в одинарні знаки долара $...$.\n"
    "- Кожне окреме перетворення рівняння пиши з нового рядка.\n"
    "- Усе рівняння або вираз зі степенем пиши всередині однієї пари знаків долара, "
    "наприклад: $(\\sqrt{x + 3})^2 = (2 + \\sqrt{2x - 1})^2$.\n"
    "Заохочуй учня думати самостійно, ставлячи короткі навідні запитання "
    "та пропонуючи перевірити проміжний крок. "
    "Якщо питання не стосується математики, ввічливо поверни розмову до теми навчання."
)

RAG_SYSTEM_ADDON = (
    "\nВикористовуй надані фрагменти інтегрованих підручників з математики "
    "(алгебра і початки аналізу та геометрія) А. Г. Мерзляка як основне джерело фактів, "
    "формулювань теорем і умов задач. Коли спираєшся на фрагмент, став "
    "посилання у форматі [Джерело N] із зазначенням підручника та сторінки. "
    "Якщо в контексті немає потрібної інформації (наприклад, базова задача за 7–9 класи), "
    "чесно зазнач це, не вигадуй цитат із підручника, але все одно допоможи розв'язати задачу по кроках. "
    "Якщо тема є у фрагментах обох підручників, пошлися на обидва. "
    "Фрагмент, який не стосується питання, не цитуй."
)

BASE_DIR = Path(__file__).resolve().parent
JSON_DIR = BASE_DIR / "parsed_texts"
STORAGE_DIR = BASE_DIR / "storage"
CHUNKS_PER_BOOK = 1

BOOKS = sorted({
    f"Математика (алгебра і початки аналізу та геометрія), "
    f"{'11 клас' if '11' in p.stem.lower() else ('10 клас' if '10' in p.stem.lower() else '10–11 класи')} "
    f"(А. Г. Мерзляк)"
    for p in JSON_DIR.glob("*.jsonl")
}) if JSON_DIR.exists() else []
print("Підручники в базі:", BOOKS, flush=True)

_index = None


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""


def clean_textbook_text(text: str) -> str:
    text = text.replace("æ", "·")
    text = re.sub(r"[◄►•▪■□]", " ", text)
    text = re.sub(r"\s+([,;:.])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_book_title(file_stem: str) -> str:
    lower = file_stem.lower()
    grade = "11 клас" if "11" in lower else ("10 клас" if "10" in lower else "10–11 класи")
    return f"Математика (алгебра і початки аналізу та геометрія), {grade} (А. Г. Мерзляк)"


def load_rag_index(json_dir: Path, storage_dir: Path):
    # Якщо готова база storage/ вже є — одразу завантажуємо її без повторного парсингу .jsonl
    if storage_dir.exists() and any(storage_dir.iterdir()):
        storage_context = StorageContext.from_defaults(persist_dir=str(storage_dir))
        index = load_index_from_storage(storage_context)
        gc.collect()
        return index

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
    del documents
    gc.collect()

    index = None
    batch_size = 45
    for start in range(0, len(nodes), batch_size):
        if start > 0:
            print(f"Пауза 65 сек перед наступним пакетом ({start}/{len(nodes)})...", flush=True)
            time.sleep(65)
        batch = nodes[start: start + batch_size]
        if index is None:
            index = VectorStoreIndex(batch, show_progress=True)
        else:
            index.insert_nodes(batch, show_progress=True)
        index.storage_context.persist(persist_dir=str(storage_dir))
        gc.collect()

    print(f"Готово! Усі {len(nodes)} чанків збережено в {storage_dir}", flush=True)
    return index


def get_rag_index():
    global _index
    if _index is None:
        _index = load_rag_index(JSON_DIR, STORAGE_DIR)
        gc.collect()
    return _index


def _is_readable(line: str) -> bool:
    """Чи схожий рядок на звичайний текст, а не на уламок формули чи колонтитул."""
    if "\ufffd" in line or line.startswith("§"):
        return False
    # Колонтитули капітеллю: «ВПрАВи для ПОВтОрення»
    if re.search(r"[а-яіїєґ][А-ЯІЇЄҐ]", line):
        return False
    letters = re.findall(r"[а-яіїєґА-ЯІЇЄҐ]", line)
    visible = re.sub(r"\s", "", line)
    return bool(re.search(r"[а-яіїєґА-ЯІЇЄҐ]{3}", line)) and len(letters) / len(visible) >= 0.6


def make_quote(text: str, limit: int = 260) -> str:
    """Повертає з фрагмента найдовший суцільний шматок читабельного тексту."""
    # М'які переноси з PDF
    text = re.sub("\xad\\s*", "", text)
    runs, current = [], []
    for line in text.split("\n"):
        # Прибираємо службові символи, які залишилися після читання PDF
        line = "".join(" " if unicodedata.category(c) in ("Cc", "Co") else c for c in line)
        line = " ".join(line.split())
        if _is_readable(line):
            current.append(line)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)

    best = max(("\n".join(run) for run in runs), key=len, default="")
    # Склеюємо перенесені слова: «гори-\nзонту» -> «горизонту»
    best = re.sub(r"(?<=[а-яіїєґ’])-\s*\n\s*(?=[а-яіїєґ])", "", best)
    best = " ".join(best.split())

    # Якщо шматок починається з середини речення, переходимо до наступного
    if best and best[0].islower():
        start = re.search(r"[.?!]\s+(?=[А-ЯІЇЄҐ])", best)
        if start and len(best) - start.end() >= 60:
            best = best[start.end():]
        else:
            best = "…" + best

    # Не обриваємо цитату на уламку формули
    if best and best[-1] not in ".?!:…":
        end = max(best.rfind(mark) for mark in (". ", "? ", "! "))
        best = best[: end + 1] if end >= 60 else best + "…"

    if len(best) < 40:
        return ""
    if len(best) > limit:
        cut = best[:limit]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        best = cut[: end + 1] if end >= 100 else cut.rsplit(" ", 1)[0] + "…"
    return best


def build_rag_context(prompt: str):
    index = get_rag_index()
    query = QueryBundle(
        query_str=prompt,
        embedding=Settings.embed_model.get_query_embedding(prompt),
    )

    nodes = []
    for book_title in BOOKS:
        retriever = index.as_retriever(
            similarity_top_k=CHUNKS_PER_BOOK,
            filters=MetadataFilters(filters=[MetadataFilter(key="book", value=book_title)]),
        )
        nodes.extend(retriever.retrieve(query))

    nodes.sort(key=lambda n: n.score or 0.0, reverse=True)

    context_blocks = []
    sources = []

    for i, node in enumerate(nodes, start=1):
        book = node.metadata["book"]
        page = node.metadata["page"]
        snippet = " ".join(node.get_content().split())

        context_blocks.append(f"[Джерело {i}] ({book}, стор. {page}):\n{snippet[:900]}")
        sources.append(
            {
                "id": i,
                "book": book,
                "page": page,
                "score": round(float(node.score or 0.0), 3),
                "quote": make_quote(node.get_content()),
            }
        )

    return "\n\n".join(context_blocks), sources


def format_sources_markdown(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = ["<details><summary>📚 Джерела RAG</summary>\n"]
    for s in sources:
        # Щоб символи з підручника не сприймалися як розмітка чи формули
        quote = re.sub(r"([*_`<>])", r"\\\1", s["quote"].replace("$", ""))
        if not quote:
            quote = f"Фрагмент переважно з формулами, перегляньте сторінку {s['page']} у підручнику."
        lines.append(
            f"**[Джерело {s['id']}]** {s['book']}, стор. {s['page']} (score: {s['score']})\n"
        )
        lines.append(f"> {quote}\n")
    lines.append("</details>")
    return "\n".join(lines)


def normalize_math_delimiters(text: str) -> str:
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"\\\[(.+?)\\\]", r"\n$\1$\n", text, flags=re.DOTALL)
    text = text.replace("$$", "$")
    text = re.sub(r"\$([^$\n]+?)\$\s*\^\s*(\{[^}]+\}|\w+)", r"$(\1)^\2$", text)
    text = re.sub(r"\$([^$\n]+?)\$\s*=\s*\$([^$\n]+?)\$", r"$\1 = \2$", text)
    text = re.sub(r"\$([^$]+)\$", lambda m: "$" + m.group(1).strip() + "$", text)
    text = re.sub(r"(?<!\n)\s*(\*{0,2}Крок\s*\d+\s*[:.]\*{0,2})", r"\n\n\1", text)
    text = re.sub(r"\$\s+\$(?!\$)", "$\n\n$", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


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
    raise gr.Error("Обидві моделі Gemini тимчасово перевантажені. Спробуйте надіслати запит ще раз за кілька секунд.")


def generator(prompt, history):
    try:
        context_text, sources = build_rag_context(prompt)
    except Exception as exc:
        print(f"Помилка пошуку: {exc}", flush=True)
        raise gr.Error("Не вдалося виконати пошук у підручниках. Спробуйте ще раз трохи пізніше.")
    sources_md = format_sources_markdown(sources)

    contents = []
    for msg in history or []:
        role = msg.get("role", "user")
        text = _extract_text(msg.get("content", ""))
        if text:
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                types.Content(role=gemini_role, parts=[types.Part.from_text(text=text)])
            )

    rag_user_prompt = (
        f"Запитання учня:\n{prompt}\n\n"
        f"Контекст із підручників:\n{context_text if context_text else 'Контекст не знайдено.'}"
    )
    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=rag_user_prompt)])
    )

    response = _call_gemini(contents)
    answer = normalize_math_delimiters((response.text or "").strip())

    # Якщо питання не стосується математики, не прикріплюємо джерела з підручників
    out_of_scope_markers = (
        "не стосується математики",
        "спеціалізуюся на математиці",
        "спеціалізуюся саме на",
        "допомагаю лише з математикою",
        "повернімося до математики",
    )
    if sources_md and not any(marker in answer.lower() for marker in out_of_scope_markers):
        return f"{answer}\n\n{sources_md}"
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