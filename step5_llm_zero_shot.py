"""Step 5: zero-shot LLMs (Gemini-2.5-flash-lite, GPT-5-nano) on the test.csv of every fold.

Needs API keys:  export GEMINI_API_KEY=...   export OPENAI_API_KEY=...
Every answer is cached in results/llm_cache/, so the script can be stopped and restarted.
Usage: python step5_llm_zero_shot.py [--task binary] [--model gpt-5-nano]
"""
import json, os, re, time
from config import *
from data import cli, pred_path, read, save_preds

PROMPTS = {t: open(f"prompts/{t}.txt", encoding="utf-8").read().strip() for t in TASKS}
clients = {}


def ask(llm, prompt):
    if llm.startswith("gemini"):
        if "gemini" not in clients:
            from google import genai
            clients["gemini"] = genai.Client()
        return clients["gemini"].models.generate_content(model=llm, contents=prompt).text
    if "openai" not in clients:
        from openai import OpenAI
        clients["openai"] = OpenAI()
    return clients["openai"].responses.create(model=llm, input=prompt).output_text


def ask_with_retry(llm, prompt, tries=5):
    for i in range(tries):
        try:
            return ask(llm, prompt) or ""
        except Exception as e:                       # rate limit, network error, ...
            print("  retry after error:", e)
            time.sleep(2 ** i)
    return ""


def parse(answer, task):
    """Read the JSON answer. Unreadable answers count as non-polarized (binary)
    or as Political only (categorization, where at least one type must be 1)."""
    match = re.search(r"\{.*\}", answer, re.S)
    try:
        d = json.loads(match.group(0))
    except Exception:
        d = {}
    if task == "binary":
        return int(str(d.get("polarization", 0)).strip() == "1")
    v = [int(str(x).strip() == "1") for x in d.get("polarization_types", [])][:5]
    v += [0] * (5 - len(v))
    return v if sum(v) else [1, 0, 0, 0, 0]


args = cli(LLMS)
os.makedirs(f"{RESULTS}/llm_cache", exist_ok=True)
for task in args.task:
    for llm in args.model:
        cache_file = f"{RESULTS}/llm_cache/{llm}_{task}.jsonl"
        cache = {}
        if os.path.exists(cache_file):
            cache = {r["id"]: r["answer"] for r in map(json.loads, open(cache_file, encoding="utf-8"))}
        with open(cache_file, "a", encoding="utf-8") as f:
            for k in FOLDS:
                test = read(task, k, "test")
                print(f"== {llm} | {task} | fold {k} | {len(test)} posts")
                for post_id, text in zip(test["id"], test["text"]):
                    if post_id not in cache:
                        prompt = PROMPTS[task].replace("{language}", "Persian").replace("{text}", str(text))
                        cache[post_id] = ask_with_retry(llm, prompt)
                        f.write(json.dumps({"id": post_id, "answer": cache[post_id]}, ensure_ascii=False) + "\n")
                        f.flush()
                preds = [parse(cache[i], task) for i in test["id"]]
                save_preds(pred_path("llm", task, llm, k), test, preds, task)
