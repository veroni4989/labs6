import argparse
import csv
import json
import os
from datetime import datetime
from pipeline import generate_study_pack, read_document_text


def main():
    parser = argparse.ArgumentParser(description="StudyPack RAG Assistant CLI")
    parser.add_argument("--input", required=True, help="Шлях до файлу лекції (.md, .txt, .pdf)")
    parser.add_argument("--out", required=True, help="Тека для експорту cheatsheet.md, anki_cards.tsv, self_quiz.html")
    parser.add_argument("--title", default=None, help="Назва лекції")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "Qwen2.5-1.5B-Instruct-Q4_K_M"))
    parser.add_argument("--log-csv", default=None, help="CSV файл історії запусків")
    parser.add_argument("--log-jsonl", default=None, help="JSONL файл детальних логів")
    args = parser.parse_args()

    raw_text = read_document_text(args.input)
    title = args.title or os.path.basename(args.input)
    res = generate_study_pack(
        raw_text=raw_text,
        doc_title=title,
        base_url=args.base_url,
        model_name=args.model,
        out_dir=args.out,
    )

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "file": os.path.basename(args.input),
        "input_chars": len(raw_text),
        "total_chunks": res["total_chunks"],
        "selected_chunks": res["selected_chunks"],
        "terms_count": res["terms_count"],
        "grounded_terms": res["grounded_terms"],
        "flashcards_count": res["flashcards_count"],
        "quiz_count": res["quiz_count"],
        "retries": res["retries"],
        "total_tokens": res["total_tokens"],
        "elapsed_s": res["elapsed_s"],
        "api_cost_usd": 0.0,
    }

    if args.log_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)
        write_hdr = not os.path.exists(args.log_csv)
        with open(args.log_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
            w.writerow(row)

    if args.log_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_jsonl)), exist_ok=True)
        with open(args.log_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "sections": res["selected_sections"]}, ensure_ascii=False) + "\n")

    print(f"[OK] {row['file']}: terms={row['terms_count']} (grounded={row['grounded_terms']}), "
          f"cards={row['flashcards_count']}, quiz={row['quiz_count']}, "
          f"tokens={row['total_tokens']}, time={row['elapsed_s']}s")


if __name__ == "__main__":
    main()
