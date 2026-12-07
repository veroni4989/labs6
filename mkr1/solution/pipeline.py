import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from openai import OpenAI
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")


@dataclass
class Chunk:
    idx: int
    section: str
    text: str


def read_document_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    with open(file_path, encoding="utf-8") as f:
        return f.read()


def chunk_markdown_or_text(raw_text: str, max_chars: int = 1100) -> list[Chunk]:
    cleaned = re.sub(r"\n---\n", "\n\n", raw_text).strip()
    sections: list[tuple[str, str]] = []
    cur_sec = "Вступ"
    buf: list[str] = []
    for line in cleaned.splitlines():
        if line.startswith("# ") or line.startswith("## ") or line.startswith("### "):
            if buf:
                body = "\n".join(buf).strip()
                if len(body) >= 40:
                    sections.append((cur_sec, body))
            cur_sec = line.lstrip("# ").strip()
            buf = [line]
        else:
            buf.append(line)
    if buf:
        body = "\n".join(buf).strip()
        if len(body) >= 40:
            sections.append((cur_sec, body))

    if not sections and cleaned:
        sections = [("Основний текст", cleaned)]

    chunks: list[Chunk] = []
    idx = 0
    for sec, body in sections:
        for start in range(0, len(body), max_chars):
            part = body[start : start + max_chars].strip()
            if len(part) >= 40:
                chunks.append(Chunk(idx=idx, section=sec, text=part))
                idx += 1
    return chunks


def select_salient_chunks(chunks: list[Chunk], max_chunks: int = 5) -> list[Chunk]:
    """RAG-рівень: ранжує чанки за інформаційною щільністю (терміни, формули, означення) через TF-IDF."""
    if len(chunks) <= max_chunks:
        return chunks
    texts = [f"{c.section}. {c.text}" for c in chunks]
    vec = TfidfVectorizer(max_features=1200, token_pattern=r"(?u)\b[a-zа-яіїєґA-ZА-ЯІЇЄҐ0-9_-]{2,}\b")
    mat = vec.fit_transform(texts)
    centroid = mat.mean(axis=0).A
    sims = cosine_similarity(mat, centroid).flatten()

    # Додаємо бонус за наявність формул $$ або виділених термінів **...**
    scores = []
    for i, c in enumerate(chunks):
        bonus = 0.12 * min(3, c.text.count("**") // 2) + 0.15 * min(2, c.text.count("$$") // 2)
        scores.append((float(sims[i]) + bonus, i))
    top_indices = sorted([i for _, i in sorted(scores, reverse=True)[:max_chunks]])
    return [chunks[i] for i in top_indices]


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"```json\s*|```", "", raw_text, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Відповідь моделі не містить JSON-обʼєкта.")
    candidate = cleaned[start : end + 1]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    candidate = re.sub(r'\\(?!(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))', r"\\\\", candidate)
    try:
        return json.loads(candidate, strict=False)
    except json.JSONDecodeError:
        candidate2 = candidate.replace("\r", " ").replace("\t", " ")
        return json.loads(candidate2, strict=False)


def parse_tagged_fallback(raw_text: str) -> dict[str, Any]:
    """Детермінований фолбек-парсер на випадок, якщо мала модель зламала JSON."""
    terms, cards, quiz = [], [], []
    for line in raw_text.splitlines():
        line = line.strip()
        if line.startswith("TERM:"):
            parts = line[5:].split("|DEF:")
            if len(parts) == 2:
                terms.append({"term": parts[0].strip(), "definition": parts[1].strip()})
        elif line.startswith("CARD:"):
            parts = line[5:].split("|A:")
            if len(parts) == 2:
                cards.append({"question": parts[0].strip(), "answer": parts[1].strip()})
        elif line.startswith("QUIZ:"):
            parts = line[5:].split("|")
            if len(parts) >= 5:
                q_txt = parts[0].strip()
                opts = [p.strip() for p in parts[1:4]]
                try:
                    c_idx = int(re.sub(r"\D", "", parts[4]) or "0")
                except ValueError:
                    c_idx = 0
                quiz.append({"question": q_txt, "options": opts, "correct_index": min(max(c_idx, 0), 2)})
    if not terms and not cards:
        raise ValueError("Не вдалося розпарсити структуровані теги.")
    return {"terms": terms, "flashcards": cards, "quiz": quiz}


def ground_check_citations(parsed: dict[str, Any], selected: list[Chunk]) -> tuple[dict[str, Any], int]:
    """Привʼязує кожен термін/картку до реального індексу чанка через TF-IDF для усунення галюцинацій."""
    if not selected:
        return parsed, 0
    chunk_texts = [f"{c.section} {c.text}" for c in selected]
    vec = TfidfVectorizer(token_pattern=r"(?u)\b[a-zа-яіїєґA-ZА-ЯІЇЄҐ0-9_-]{2,}\b")
    c_mat = vec.fit_transform(chunk_texts)

    grounded_count = 0
    for item in parsed.get("terms", []):
        q_str = f"{item.get('term', '')} {item.get('definition', '')}".strip()
        if q_str:
            sims = cosine_similarity(vec.transform([q_str]), c_mat).flatten()
            best_i = int(sims.argmax())
            item["source_section"] = selected[best_i].section
            item["grounding_score"] = round(float(sims[best_i]), 3)
            if sims[best_i] >= 0.08:
                grounded_count += 1
    return parsed, grounded_count


def render_study_pack(title: str, parsed: dict[str, Any], selected: list[Chunk], out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    terms = parsed.get("terms", [])
    cards = parsed.get("flashcards", [])
    quiz = parsed.get("quiz", [])

    # 1. cheatsheet.md
    md_lines = [f"# Шпаргалка: {title}", "", "## Ключові поняття та визначення", ""]
    for t in terms:
        sec = t.get("source_section", "Лекція")
        md_lines.append(f"- **{t.get('term', '')}** — {t.get('definition', '')} *(джерело: {sec})*")
    md_lines.extend(["", "## Картки самоперевірки", ""])
    for i, c in enumerate(cards, 1):
        md_lines.append(f"{i}. **П:** {c.get('question', '')}  \n   **В:** {c.get('answer', '')}")
    cheatsheet_path = os.path.join(out_dir, "cheatsheet.md")
    with open(cheatsheet_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # 2. anki_cards.tsv
    anki_path = os.path.join(out_dir, "anki_cards.tsv")
    with open(anki_path, "w", encoding="utf-8") as f:
        for c in cards:
            q = str(c.get("question", "")).replace("\t", " ").replace("\n", " ")
            a = str(c.get("answer", "")).replace("\t", " ").replace("\n", " ")
            f.write(f"{q}\t{a}\n")

    # 3. self_quiz.html
    quiz_json = json.dumps(quiz, ensure_ascii=False)
    quiz_html = f"""<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>Тест: {title}</title>
<style>body{{font-family:Segoe UI,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;background:#f8fafc;color:#1e293b}}
.q{{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:1rem;margin-bottom:1rem}}
button{{display:block;width:100%;text-align:left;margin:.35rem 0;padding:.55rem .8rem;border:1px solid #cbd5e1;border-radius:6px;background:#f1f5f9;cursor:pointer}}
button.ok{{background:#dcfce7;border-color:#16a34a}}button.bad{{background:#fee2e2;border-color:#dc2626}}</style></head>
<body><h1>Міні-тест: {title}</h1><div id="root"></div><script>
const quiz={quiz_json};const root=document.getElementById('root');
quiz.forEach((item,idx)=>{{const d=document.createElement('div');d.className='q';
d.innerHTML=`<p><b>${{idx+1}}. ${{item.question}}</b></p>`;
(item.options||[]).forEach((o,oi)=>{{const b=document.createElement('button');b.textContent=o;
b.onclick=()=>{{d.querySelectorAll('button').forEach(x=>x.disabled=true);
b.className=(oi===item.correct_index)?'ok':'bad';if(oi!==item.correct_index&&d.querySelectorAll('button')[item.correct_index])d.querySelectorAll('button')[item.correct_index].className='ok';}};
d.appendChild(b);}});root.appendChild(d);}});</script></body></html>"""
    quiz_path = os.path.join(out_dir, "self_quiz.html")
    with open(quiz_path, "w", encoding="utf-8") as f:
        f.write(quiz_html)

    return {"cheatsheet": cheatsheet_path, "anki": anki_path, "quiz": quiz_path}


def generate_study_pack(
    raw_text: str,
    doc_title: str,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_name: str = "Qwen2.5-1.5B-Instruct-Q4_K_M",
    out_dir: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    chunks = chunk_markdown_or_text(raw_text, max_chars=850)
    selected = select_salient_chunks(chunks, max_chunks=3)
    # Прибираємо зворотні слеші LaTeX з контексту, щоб мала модель не копіювала невалідні \escape у JSON
    context_text = "\n\n".join(f"[{c.section}]\n{c.text[:550].replace(chr(92), '')}" for c in selected)

    sys_prompt = (
        "Ти — студентський асистент підготовки до модульного контролю. "
        "Працюй ВИКЛЮЧНО за наданими фрагментами лекції. Не вигадуй фактів. "
        "Поверни ТІЛЬКИ валідний JSON без markdown-обгорток такого вигляду:\n"
        '{"terms": [{"term": "...", "definition": "..."}], '
        '"flashcards": [{"question": "...", "answer": "..."}], '
        '"quiz": [{"question": "...", "options": ["...", "...", "..."], "correct_index": 0}]}\n'
        "Створи рівно 3 стислі терміни у terms, 3 стислі картки у flashcards та 2 тестові питання у quiz українською мовою. "
        "Пиши коротко (1-2 речення на поле), без символів \\ та подвійних лапок усередині тексту."
    )

    client = OpenAI(base_url=base_url, api_key="local", timeout=120)
    retries = 0
    total_tokens = 0
    parsed = None
    last_err = None

    for attempt in range(3):
        temp = 0.2 if attempt == 0 else 0.0
        if attempt < 2:
            extra_hint = "" if attempt == 0 else "\nВАЖЛИВО: поверни короткий коректний JSON, замінюй подвійні лапки в тексті на одинарні."
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": sys_prompt + extra_hint},
                    {"role": "user", "content": f"Матеріал лекції «{doc_title}»:\n\n{context_text}"},
                ],
                "temperature": temp,
                "max_tokens": 1100,
                "response_format": {"type": "json_object"},
            }
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("response_format", None)
                resp = client.chat.completions.create(**kwargs)
            if resp.usage:
                total_tokens += resp.usage.total_tokens
            raw_out = resp.choices[0].message.content.strip()
            try:
                parsed = extract_json_payload(raw_out)
                if isinstance(parsed.get("terms"), list) and isinstance(parsed.get("flashcards"), list):
                    break
                parsed = None
            except Exception as e:
                last_err = str(e)
                retries += 1
        else:
            # 3-тя спроба (резервний рядковий протокол без JSON-синтаксису)
            tag_prompt = (
                "Створи навчальний пакет за текстом у форматі рядків (кожен елемент з нового рядка, без JSON):\n"
                "TERM: назва терміна |DEF: коротке визначення\n"
                "CARD: питання |A: відповідь\n"
                "QUIZ: питання | варіант 1 | варіант 2 | варіант 3 | 0\n"
                "Зроби 3 TERM, 3 CARD і 2 QUIZ українською мовою."
            )
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": tag_prompt},
                    {"role": "user", "content": f"Матеріал лекції «{doc_title}»:\n\n{context_text}"},
                ],
                temperature=0.0,
                max_tokens=800,
            )
            if resp.usage:
                total_tokens += resp.usage.total_tokens
            try:
                parsed = parse_tagged_fallback(resp.choices[0].message.content.strip())
                break
            except Exception as e:
                last_err = str(e)

    if parsed is None:
        raise RuntimeError(f"Не вдалося розпарсити JSON після повтору: {last_err}")

    parsed, grounded_terms = ground_check_citations(parsed, selected)
    elapsed_s = round(time.perf_counter() - t0, 2)

    exported = {}
    if out_dir:
        exported = render_study_pack(doc_title, parsed, selected, out_dir)

    return {
        "title": doc_title,
        "total_chunks": len(chunks),
        "selected_chunks": len(selected),
        "selected_sections": [c.section for c in selected],
        "terms_count": len(parsed.get("terms", [])),
        "grounded_terms": grounded_terms,
        "flashcards_count": len(parsed.get("flashcards", [])),
        "quiz_count": len(parsed.get("quiz", [])),
        "retries": retries,
        "total_tokens": total_tokens,
        "elapsed_s": elapsed_s,
        "data": parsed,
        "files": exported,
    }
