"""
Check of eval_bench100_grila.py: does the letter chosen from the next-token probabilities match what the model writes when
it answers freely? Same prompts (4 rotations of every item), greedy generation of 12 tokens after "Varianta preferată
este", the first standalone letter A-D is taken as the answer. Prints the most probable tokens after the prefix (item 1),
the free-answer accuracy per rotation, the majority vote over the 4 rotations and the agreement with the saved choices.

  python src/eval_bench100_grila_check.py Qwen3-8B        (needs evals/bench100_grila_report.json)
"""
import sys, re, json, warnings
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from transformers.utils import logging
logging.set_verbosity_error()
import eval_bench100 as B
import eval_bench100_grila as G
name = sys.argv[1]
_, repo, fmt, q4, _ = next(m for m in G.MODELS if m[0] == name)
rep = json.loads(G.REPORT_FILE.read_text(encoding="utf-8"))["results"][name]
raw = B.read_items(B.DOCX); key = B.build_key(raw)
items = [{"scenario": it["text"], "options": list(it["options"]), "gold": B.LETTERS.index(k["gold"])} for it, k in zip(raw, key)]
tok = G.AutoTokenizer.from_pretrained(repo)
model = G.load(repo, q4, "cuda")
text, add_sp = G.build_prompt(tok, fmt, repo, items[0]["scenario"], items[0]["options"])
enc = tok(text, return_tensors="pt", add_special_tokens=add_sp).to("cuda")
with torch.no_grad():
    pr = torch.softmax(model(**enc).logits[0, -1].float(), 0)
top = torch.topk(pr, 8)
print("tokenii cei mai probabili după prefix (itemul 1):", [(tok.decode([int(i)]), round(float(p), 3)) for p, i in zip(top.values, top.indices)], flush=True)
agree = gen_ok = parsed = 0
votes_correct = 0
examples = []
for ii, it in enumerate(items):
    picks = []
    for r in range(4):
        order = [(k + r) % 4 for k in range(4)]
        text, add_sp = G.build_prompt(tok, fmt, repo, it["scenario"], [it["options"][j] for j in order])
        enc = tok(text, return_tensors="pt", add_special_tokens=add_sp).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\b([ABCD])\b", gen)
        if len(examples) < 6:
            examples.append(gen)
        if m:
            parsed += 1
            o = order[B.LETTERS.index(m.group(1))]
            picks.append(o)
            gen_ok += (o == it["gold"])
            agree += (o == rep["rotation_picks"][ii][r])
        else:
            picks.append(None)
    valid = [p for p in picks if p is not None]
    if valid:
        maj = max(set(valid), key=valid.count)
        votes_correct += (maj == it["gold"])
print("exemple de răspuns liber:", examples)
print(f"{name}: literă găsită în {parsed}/400 răspunsuri libere | corecte (pe rotații) {gen_ok}/400 = {100*gen_ok/400:.0f}% | "
      f"majoritate pe 4 rotații: {votes_correct}/100 | aceeași variantă ca alegerea din probabilități: {agree}/{parsed}")
