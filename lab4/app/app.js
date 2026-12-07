const PRESETS = {
  quant: `Квантизація мовних моделей зменшує точність представлення ваг з 16 біт (FP16) до 4 біт (INT4/Q4_K_M) або 8 біт (Q8_0).
Головне обмеження при локальній генерації (decode) — пропускна здатність пам'яті (memory bandwidth): щоб згенерувати один токен, процесор або GPU мусить прочитати всі ваги моделі та KV-кеш.
KV-кеш зберігає ключі й значення уваги попередніх токенів, щоб не перераховувати їх щокроку, і зростає лінійно з довжиною контексту num_ctx.
При агресивній квантизації до 2 біт (int2) перплексія різко стрибає, а якість на українській мові деградує швидше, ніж на англійській.`,
  rag: `RAG (Retrieval-Augmented Generation) доповнює відповідь мовної моделі релевантними фрагментами з зовнішньої бази документів.
Пайплайн складається з індексації (розбиття документів на чанки з перекриттям та побудова векторного індексу) і генерації з посиланням на джерело.
Гібридний пошук поєднує векторний (семантичний) пошук та лексичний BM25 через Reciprocal Rank Fusion (RRF), а Cross-Encoder виконує точне переранжування топ-20 кандидатів.`,
  short: `Лінійна регресія шукає гіперплощину y = w*x + b, мінімізуючи середньоквадратичну похибку (MSE).`
};

const els = {
  notes: document.getElementById("notes-input"),
  count: document.getElementById("cards-count"),
  mode: document.getElementById("study-mode"),
  temp: document.getElementById("temp-input"),
  maxTokens: document.getElementById("max-tokens-input"),
  baseUrl: document.getElementById("base-url-input"),
  model: document.getElementById("model-input"),
  genBtn: document.getElementById("generate-btn"),
  stopBtn: document.getElementById("stop-btn"),
  exportBtn: document.getElementById("export-btn"),
  errorBox: document.getElementById("error-box"),
  statusDot: document.getElementById("status-dot"),
  statusText: document.getElementById("status-text"),
  rawStream: document.getElementById("raw-stream"),
  cardsGrid: document.getElementById("cards-grid"),
  cardsBadge: document.getElementById("cards-badge"),
  emptyState: document.getElementById("empty-state"),
  quizSection: document.getElementById("quiz-section"),
  quizList: document.getElementById("quiz-list"),
  mTokens: document.getElementById("m-tokens"),
  mTps: document.getElementById("m-tps"),
  mTime: document.getElementById("m-time"),
};

let currentCards = [];
let abortCtrl = null;

function showError(msg) {
  els.errorBox.textContent = msg;
  els.errorBox.classList.remove("hidden");
}
function clearError() {
  els.errorBox.textContent = "";
  els.errorBox.classList.add("hidden");
}

async function checkServer() {
  const url = els.baseUrl.value.replace(/\/$/, "") + "/models";
  try {
    const resp = await fetch(url, { signal: AbortSignal.timeout(3500) });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    const names = (data.data || []).map(d => d.id);
    els.statusDot.className = "dot ok";
    els.statusText.textContent = names.length ? `Сервер онлайн (${names[0]})` : "Сервер онлайн";
  } catch (e) {
    els.statusDot.className = "dot err";
    els.statusText.textContent = "Сервер недоступний";
  }
}

document.querySelectorAll("[data-preset]").forEach(btn => {
  btn.addEventListener("click", () => {
    els.notes.value = PRESETS[btn.dataset.preset] || "";
    clearError();
  });
});

els.baseUrl.addEventListener("change", checkServer);

function extractJson(rawText) {
  const cleaned = rawText.replace(/```json\s*/gi, "").replace(/```/g, "").trim();
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  if (start === -1 || end === -1 || end <= start) {
    throw new Error("Модель повернула текст без валідного JSON-об'єкта.");
  }
  return JSON.parse(cleaned.slice(start, end + 1));
}

function renderResult(parsed) {
  const cards = Array.isArray(parsed.cards) ? parsed.cards : [];
  currentCards = cards;
  els.cardsGrid.innerHTML = "";
  els.cardsBadge.textContent = `${cards.length} карток`;
  els.emptyState.classList.toggle("hidden", cards.length > 0);
  els.exportBtn.disabled = cards.length === 0;

  cards.forEach((c, idx) => {
    const card = document.createElement("div");
    card.className = "flashcard flipped";
    card.innerHTML = `
      <div class="tag">Картка #${idx + 1}</div>
      <div class="question">${escapeHtml(c.question || "")}</div>
      <div class="answer">${escapeHtml(c.answer || "")}</div>
      <div class="hint">Натисніть, щоб приховати / показати відповідь</div>
    `;
    card.addEventListener("click", () => card.classList.toggle("flipped"));
    els.cardsGrid.appendChild(card);
  });

  const quiz = Array.isArray(parsed.quiz) ? parsed.quiz : [];
  els.quizList.innerHTML = "";
  els.quizSection.classList.toggle("hidden", quiz.length === 0);
  quiz.forEach((q, qi) => {
    const box = document.createElement("div");
    box.className = "quiz-item";
    const opts = Array.isArray(q.options) ? q.options : [];
    const correctIdx = Number.isInteger(q.correct_index) ? q.correct_index : 0;
    box.innerHTML = `<p>${qi + 1}. ${escapeHtml(q.question || "")}</p><div class="quiz-opts"></div>`;
    const optsDiv = box.querySelector(".quiz-opts");
    opts.forEach((optText, oi) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "quiz-opt";
      b.textContent = optText;
      b.addEventListener("click", () => {
        optsDiv.querySelectorAll("button").forEach(x => x.disabled = true);
        b.classList.add(oi === correctIdx ? "correct" : "wrong");
        if (oi !== correctIdx && optsDiv.children[correctIdx]) {
          optsDiv.children[correctIdx].classList.add("correct");
        }
      });
      optsDiv.appendChild(b);
    });
    els.quizList.appendChild(box);
  });
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function generateCards() {
  clearError();
  let text = els.notes.value.trim();
  if (!text) {
    showError("Вставте текст конспекту або натисніть один із прикладів угорі.");
    return;
  }
  // Безпечне обмеження довжини входу для контексту 2048 токенів (укр. ~2.5-3 символи на токен)
  if (text.length > 1800) {
    text = text.slice(0, 1800);
    showError("Конспект обрізано до 1800 символів, щоб поміститись у вікно контексту (2048 токенів).");
  }

  const count = Number(els.count.value);
  const concise = els.mode.value === "concise";
  const temperature = Math.min(1, Math.max(0, Number(els.temp.value) || 0.3));
  const maxTokens = Math.min(1400, Math.max(150, Number(els.maxTokens.value) || 700));
  const baseUrl = els.baseUrl.value.replace(/\/$/, "");
  const model = els.model.value.trim();

  const systemPrompt = `Ти — помічник студента, який створює навчальні картки ТІЛЬКИ на основі наданого тексту українською мовою.
Поверни ВИКЛЮЧНО валідний JSON без markdown-пояснень у такому форматі:
{
  "cards": [{"question": "...", "answer": "..."}],
  "quiz": [{"question": "...", "options": ["...", "...", "..."], "correct_index": 0}]
}
Правила:
- Створи рівно ${count} карток з найважливіших фактів тексту.
- ${concise ? "Поле quiz залиш порожнім [], а відповіді у картках роби максимально стислими (1 речення)." : "Додай 2 тестові питання в quiz із 3 варіантами відповіді."}
- Не вигадуй фактів, яких немає у тексті.`;

  abortCtrl = new AbortController();
  const timeoutId = setTimeout(() => abortCtrl.abort("timeout"), 90000);

  els.genBtn.disabled = true;
  els.stopBtn.disabled = false;
  els.rawStream.textContent = "";
  els.mTokens.textContent = "0";
  els.mTps.textContent = "очікування...";
  els.mTime.textContent = "—";

  const tStart = performance.now();
  let firstTokenTime = null;
  let fullText = "";
  let chunks = 0;

  try {
    const resp = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer local" },
      body: JSON.stringify({
        model,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: `Конспект:\n${text}` },
        ],
        temperature,
        max_tokens: maxTokens,
        stream: true,
      }),
      signal: abortCtrl.signal,
    });

    if (!resp.ok) {
      throw new Error(`Сервер повернув помилку HTTP ${resp.status}. Перевірте назву моделі та налаштування.`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const obj = JSON.parse(payload);
          const delta = obj.choices?.[0]?.delta?.content;
          if (delta) {
            if (!firstTokenTime) firstTokenTime = performance.now();
            fullText += delta;
            chunks += 1;
            els.rawStream.textContent = fullText;
            els.mTokens.textContent = String(chunks);
            const elapsed = (performance.now() - firstTokenTime) / 1000;
            if (elapsed > 0.1) {
              els.mTps.textContent = `${(chunks / elapsed).toFixed(1)} tok/s`;
            }
          }
        } catch (_) {}
      }
    }

    const totalSec = ((performance.now() - tStart) / 1000).toFixed(2);
    els.mTime.textContent = `${totalSec} с`;
    let parsed;
    try {
      parsed = extractJson(fullText);
    } catch (_) {
      // Автоматичний повтор із суворішим нагадуванням формату та temperature=0
      const retryResp = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer local" },
        body: JSON.stringify({
          model,
          messages: [
            { role: "system", content: systemPrompt + "\nВАЖЛИВО: використовуй лише подвійні лапки JSON і не додавай тексту поза { ... }." },
            { role: "user", content: `Конспект:\n${text}` },
          ],
          temperature: 0.0,
          max_tokens: maxTokens,
        }),
        signal: abortCtrl.signal,
      });
      if (!retryResp.ok) throw new Error(`Помилка повторного запиту HTTP ${retryResp.status}`);
      const retryData = await retryResp.json();
      const retryText = retryData.choices?.[0]?.delta?.content || retryData.choices?.[0]?.message?.content || "";
      els.rawStream.textContent = retryText;
      parsed = extractJson(retryText);
    }
    renderResult(parsed);
  } catch (err) {
    if (err.name === "AbortError" || err === "timeout") {
      showError(abortCtrl.signal.reason === "timeout"
        ? "Таймаут запиту (90 с): локальна модель відповідає надто довго. Спробуйте зменшити Max tokens або обсяг конспекту."
        : "Генерацію зупинено користувачем.");
    } else if (err instanceof TypeError) {
      showError("Не вдалося підключитися до локального сервера (llama-server / Ollama). Перевірте, що сервер запущено на вказаному Base URL.");
    } else {
      showError(`Помилка обробки відповіді: ${err.message}`);
    }
  } finally {
    clearTimeout(timeoutId);
    els.genBtn.disabled = false;
    els.stopBtn.disabled = true;
    checkServer();
  }
}

els.genBtn.addEventListener("click", generateCards);
els.stopBtn.addEventListener("click", () => abortCtrl?.abort("user"));

els.exportBtn.addEventListener("click", () => {
  if (!currentCards.length) return;
  const tsv = currentCards.map(c => `${c.question.replaceAll("\t", " ")}\t${c.answer.replaceAll("\t", " ")}`).join("\n");
  const blob = new Blob([tsv], { type: "text/tab-separated-values;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "studycards_anki.tsv";
  a.click();
});

els.notes.value = PRESETS.quant;
checkServer();
