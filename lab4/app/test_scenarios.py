import json
import os
import sys
import time
from openai import OpenAI

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
MODEL = os.getenv("LLM_MODEL", "Qwen2.5-1.5B-Instruct-Q4_K_M")

SCENARIOS = [
    ("1. Стандартний конспект (Квантизація)", "Квантизація зменшує точність ваг з FP16 до INT4. Швидкість decode обмежена memory bandwidth."),
    ("2. Конспект із формулами (KV-кеш)", "KV на токен = 2 * layers * kv_heads * head_dim * bytes. При збільшенні контексту KV-кеш росте лінійно."),
    ("3. Змішаний код + UA текст", "PyTorch Adam optimizer підтримує окремий крок навчання для кожного параметра, а nn.Linear(10, 1) має 11 параметрів."),
    ("4. Крайовий випадок: 1 коротке речення", "Лінійна регресія шукає гіперплощину y = w*x + b, мінімізуючи MSE."),
    ("5. Надлишково довгий текст (обрізка >1800 символів)", ("Градієнтний спуск оновлює ваги в напрямку антиградієнта функції втрат. " * 40)[:1800]),
    ("6. Шумний текст із переносами та спецсимволами", "!!! ТЕМА: --- RAG ---\n1) Індексація -> Чанки + Вектори;\n2) Пошук -> FAISS + BM25;\n3) Генерація [Джерело]."),
    ("7. Англомовний технічний фрагмент", "PagedAttention stores KV-cache in fixed-size memory blocks to reduce fragmentation and serve more concurrent users."),
]

SYS_PROMPT = (
    "Ти — помічник студента, який створює навчальні картки ТІЛЬКИ на основі наданого тексту українською мовою. "
    "Поверни ВИКЛЮЧНО валідний JSON без markdown-пояснень у форматі: "
    '{"cards": [{"question": "...", "answer": "..."}], "quiz": [{"question": "...", "options": ["...", "...", "..."], "correct_index": 0}]}. '
    "Створи 3 картки і 1 тестове питання."
)


def main():
    client = OpenAI(base_url=BASE_URL, api_key="local", timeout=90)
    for title, text in SCENARIOS:
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": f"Конспект:\n{text}"}],
            temperature=0.3,
            max_tokens=700,
        )
        raw = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
        try:
            obj = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
            ok = len(obj.get("cards", [])) >= 1
        except Exception:
            ok = False
        print(f"[{'PASS' if ok else 'FAIL'}] {title} ({time.perf_counter() - t0:.2f}s)")

    # Scenario 8: Offline / invalid port handling check
    bad_client = OpenAI(base_url="http://127.0.0.1:19999/v1", api_key="local", timeout=2)
    try:
        bad_client.models.list()
        print("[FAIL] Offline server error check did not fail as expected")
    except Exception as e:
        print(f"[PASS] 8. Обробка недоступного сервера: перехоплено виняток ({type(e).__name__})")


if __name__ == "__main__":
    main()
