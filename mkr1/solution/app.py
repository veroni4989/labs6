import os
import tempfile
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pypdf import PdfReader
from pipeline import generate_study_pack

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

app = FastAPI(title="StudyPack RAG Assistant")

HTML_PAGE = r"""<!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StudyPack RAG Assistant — МКР №1</title>
<style>
  :root { --brand:#224a99; --bg:#f4f7fb; --card:#fff; --fg:#1e293b; --muted:#64748b; --rule:#dbe2ee; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--fg); }
  header { background:linear-gradient(135deg,#224a99,#153068); color:#fff; padding:1rem 1.5rem; }
  header h1 { margin:0; font-size:1.3rem; }
  header p { margin:.2rem 0 0; font-size:.86rem; opacity:.9; }
  main { max-width:1240px; margin:1.25rem auto; padding:0 1rem; display:grid; grid-template-columns:1fr 1.25fr; gap:1.1rem; }
  .card { background:var(--card); border:1px solid var(--rule); border-radius:12px; padding:1.1rem; }
  h2 { margin:0 0 .75rem; font-size:1.05rem; color:#153068; }
  label { display:block; font-size:.82rem; color:var(--muted); margin:.6rem 0 .25rem; }
  input, textarea { width:100%; padding:.55rem .7rem; border:1px solid var(--rule); border-radius:8px; font:inherit; font-size:.9rem; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:.65rem; }
  .btns { display:flex; gap:.5rem; margin-top:.9rem; flex-wrap:wrap; }
  button { border:none; border-radius:8px; padding:.58rem .95rem; font:inherit; font-weight:600; cursor:pointer; }
  .primary { background:var(--brand); color:#fff; }
  .ghost { background:#e8eefc; color:#153068; font-size:.82rem; }
  .status { margin-top:.75rem; padding:.6rem .8rem; border-radius:8px; background:#f8fafc; border:1px solid var(--rule); font-size:.86rem; }
  .err { background:#fef2f2; border-color:#fecaca; color:#b91c1c; }
  .tabs { display:flex; gap:.4rem; margin-bottom:.75rem; }
  .tab { background:#eef2f7; color:var(--fg); padding:.42rem .75rem; font-size:.84rem; }
  .tab.active { background:var(--brand); color:#fff; }
  .pane { display:none; }
  .pane.active { display:block; }
  .term-item { border-left:3px solid var(--brand); padding:.45rem .75rem; background:#f8fafc; margin-bottom:.5rem; border-radius:0 8px 8px 0; font-size:.9rem; }
  .src-tag { font-size:.75rem; color:var(--brand); font-weight:600; }
  .fc-grid { display:grid; grid-template-columns:1fr 1fr; gap:.65rem; }
  .fc { border:1px solid var(--rule); border-top:3px solid var(--brand); border-radius:8px; padding:.7rem; cursor:pointer; background:#fafcff; }
  .fc-a { margin-top:.4rem; padding-top:.4rem; border-top:1px dashed var(--rule); font-size:.85rem; color:#334155; }
  .q-box { border:1px solid var(--rule); border-radius:8px; padding:.75rem; margin-bottom:.65rem; }
  .q-opt { display:block; width:100%; text-align:left; margin:.25rem 0; background:#f1f5f9; font-weight:400; padding:.42rem .65rem; }
  .q-opt.ok { background:#dcfce7; color:#166534; font-weight:600; }
  .q-opt.bad { background:#fee2e2; color:#991b1b; }
  .kpi { display:flex; gap:1rem; flex-wrap:wrap; margin-bottom:.8rem; font-size:.83rem; color:var(--muted); }
  .kpi strong { color:var(--fg); }
</style>
</head>
<body>
<header>
  <h1>StudyPack RAG Assistant (Рівень 2: RAG + локальна LLM)</h1>
  <p>Казмірчук Вероніка Володимирівна (ЗІПЗ-23-1) · Автоматичне створення шпаргалки, карток Anki та тесту з лекцій</p>
</header>
<main>
  <section class="card">
    <h2>1. Завантаження лекції або конспекту</h2>
    <label>Файл лекції (.md, .txt, .pdf)</label>
    <input type="file" id="file-in" accept=".md,.txt,.pdf">
    <label>Або вставте текст лекції вручну</label>
    <textarea id="text-in" rows="10" placeholder="Вставте Markdown або текст конспекту..."></textarea>
    <div class="row">
      <div><label>Назва теми</label><input id="title-in" value="Лекція: Локальні моделі та квантизація"></div>
      <div><label>OpenAI API Base URL</label><input id="url-in" value="http://127.0.0.1:8080/v1"></div>
    </div>
    <label>Назва локальної моделі</label>
    <input id="model-in" value="Qwen2.5-1.5B-Instruct-Q4_K_M">
    <div class="btns">
      <button class="primary" id="run-btn" type="button">Згенерувати навчальний пакет</button>
      <button class="ghost" id="sample-btn" type="button">Вставити приклад лекції</button>
      <button class="ghost" id="tsv-btn" type="button" disabled>Завантажити Anki TSV</button>
    </div>
    <div class="status" id="status-box">Готово до роботи. Оберіть файл або натисніть «Згенерувати».</div>
  </section>

  <section class="card">
    <h2>2. Результат підготовки (перевірено за першоджерелом)</h2>
    <div class="kpi" id="kpi-bar">
      <span>Чанків: <strong id="k-chunks">—</strong></span>
      <span>Термінів: <strong id="k-terms">—</strong></span>
      <span>Повторних спроб JSON: <strong id="k-retries">—</strong></span>
      <span>Токенів: <strong id="k-tokens">—</strong></span>
      <span>Час: <strong id="k-time">—</strong></span>
    </div>
    <div class="tabs">
      <button class="tab active" data-tab="terms">Шпаргалка (терміни)</button>
      <button class="tab" data-tab="cards">Картки Anki</button>
      <button class="tab" data-tab="quiz">Міні-тест</button>
    </div>
    <div id="pane-terms" class="pane active"><p style="color:#64748b">Результати зʼявляться після генерації.</p></div>
    <div id="pane-cards" class="pane"></div>
    <div id="pane-quiz" class="pane"></div>
  </section>
</main>
<script>
let lastData = null;
document.querySelectorAll('.tab').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tab,.pane').forEach(el => el.classList.remove('active'));
  b.classList.add('active');
  document.getElementById('pane-' + b.dataset.tab).classList.add('active');
});

document.getElementById('sample-btn').onclick = () => {
  document.getElementById('title-in').value = 'Лекція 5. Локальний деплоймент та квантизація';
  document.getElementById('text-in').value = `## 1. Бюджет памʼяті та KV-кеш
**VRAM** — відеопамʼять GPU для зберігання ваг моделі й проміжного **KV-кешу**.
На кожен токен контексту модель зберігає ключі та значення з кожного шару: KV на токен = 2 * шари * KV-голови * розмір голови * байти.
Швидкість генерації (tokens/s) на етапі decode обмежена пропускною здатністю памʼяті: tokens/s <= пропускна здатність / байтів на токен.

## 2. Оптимізація та PagedAttention
**PagedAttention** зберігає KV-кеш фіксованими блоками, як сторінки памʼяті в ОС, що зменшує фрагментацію та дозволяє обслуговувати більше паралельних користувачів.
**Квантизація Q4_K_M** зменшує ваги приблизно з 16 біт до ~4.8 біт на параметр, прискорюючи читання з памʼяті на CPU та GPU.`;
};

document.getElementById('run-btn').onclick = async () => {
  const st = document.getElementById('status-box');
  st.className = 'status';
  st.textContent = 'Індексація фрагментів (TF-IDF RAG) та генерація локальною моделлю...';
  const fd = new FormData();
  const fileEl = document.getElementById('file-in');
  if (fileEl.files.length > 0) fd.append('file', fileEl.files[0]);
  fd.append('text', document.getElementById('text-in').value);
  fd.append('title', document.getElementById('title-in').value);
  fd.append('base_url', document.getElementById('url-in').value);
  fd.append('model', document.getElementById('model-in').value);

  try {
    const resp = await fetch('/api/generate', { method: 'POST', body: fd });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.detail || 'Помилка сервера');
    lastData = res;
    document.getElementById('k-chunks').textContent = `${res.selected_chunks} / ${res.total_chunks}`;
    document.getElementById('k-terms').textContent = `${res.terms_count} (підтв. ${res.grounded_terms})`;
    document.getElementById('k-retries').textContent = res.retries;
    document.getElementById('k-tokens').textContent = res.total_tokens;
    document.getElementById('k-time').textContent = `${res.elapsed_s} с`;
    document.getElementById('tsv-btn').disabled = false;
    st.textContent = `Готово! Сформовано шпаргалку, ${res.flashcards_count} карток та ${res.quiz_count} тестів за ${res.elapsed_s} с.`;

    const pTerms = document.getElementById('pane-terms');
    pTerms.innerHTML = (res.data.terms || []).map(t =>
      `<div class="term-item"><strong>${t.term}</strong> — ${t.definition}<br><span class="src-tag">Джерело: ${t.source_section || 'Лекція'} (score=${t.grounding_score ?? '—'})</span></div>`
    ).join('');

    const pCards = document.getElementById('pane-cards');
    pCards.innerHTML = '<div class="fc-grid">' + (res.data.flashcards || []).map((c, i) =>
      `<div class="fc" onclick="this.querySelector('.fc-a').hidden=!this.querySelector('.fc-a').hidden">
        <div class="src-tag">Картка #${i+1}</div><div><strong>${c.question}</strong></div>
        <div class="fc-a">${c.answer}</div></div>`
    ).join('') + '</div>';

    const pQuiz = document.getElementById('pane-quiz');
    pQuiz.innerHTML = '';
    (res.data.quiz || []).forEach((q, qi) => {
      const box = document.createElement('div');
      box.className = 'q-box';
      box.innerHTML = `<p><strong>${qi+1}. ${q.question}</strong></p>`;
      (q.options || []).forEach((o, oi) => {
        const b = document.createElement('button');
        b.className = 'q-opt'; b.textContent = o;
        b.onclick = () => {
          box.querySelectorAll('button').forEach(x => x.disabled = true);
          b.classList.add(oi === q.correct_index ? 'ok' : 'bad');
          if (oi !== q.correct_index && box.querySelectorAll('button')[q.correct_index]) {
            box.querySelectorAll('button')[q.correct_index].classList.add('ok');
          }
        };
        box.appendChild(b);
      });
      pQuiz.appendChild(box);
    });
  } catch (e) {
    st.className = 'status err';
    st.textContent = 'Помилка: ' + e.message;
  }
};

document.getElementById('tsv-btn').onclick = () => {
  if (!lastData) return;
  const rows = (lastData.data.flashcards || []).map(c => `${c.question.replaceAll('\t',' ')}\t${c.answer.replaceAll('\t',' ')}`).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows], {type: 'text/tab-separated-values;charset=utf-8'}));
  a.download = 'anki_cards.tsv';
  a.click();
};
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.post("/api/generate")
async def api_generate(
    file: UploadFile | None = File(default=None),
    text: str = Form(default=""),
    title: str = Form(default="Лекція"),
    base_url: str = Form(default="http://127.0.0.1:8080/v1"),
    model: str = Form(default="Qwen2.5-1.5B-Instruct-Q4_K_M"),
):
    raw_text = text.strip()
    doc_title = title.strip() or "Лекція"

    if file is not None and file.filename:
        raw_bytes = await file.read()
        ext = os.path.splitext(file.filename)[1].lower()
        doc_title = title.strip() if title.strip() and title != "Лекція" else file.filename
        if ext == ".pdf":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            try:
                reader = PdfReader(tmp_path)
                raw_text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
            finally:
                os.remove(tmp_path)
        else:
            raw_text = raw_bytes.decode("utf-8", errors="replace")

    if len(raw_text) < 40:
        raise HTTPException(status_code=400, detail="Текст занадто короткий (мінімум 40 символів).")

    try:
        res = generate_study_pack(raw_text=raw_text, doc_title=doc_title, base_url=base_url, model_name=model)
        return JSONResponse(res)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Помилка локальної LLM ({base_url}): {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8095)
