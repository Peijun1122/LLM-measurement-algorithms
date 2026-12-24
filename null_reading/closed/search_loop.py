"""The discovery loop for a chat model behind an OpenAI-compatible address, on the workshops of T10. One fresh conversation per turn: the model sees the measurement, the judge's description, the starting programs with
their reports and its own programs so far, and writes one complete program; the judge's printed report is the only answer it gets. No reference, no web, no tools, no hint that another judge exists.
   KEY=... python loop_T10.py --shop W_FOLDER --model NAME --key-env KEY [--turns 24] [--cap 8.0 (yuan, hard stop)] [--effort high]
Local paths are cut out of everything that is sent. Writes programs to work/, every request and answer to state.json (without the key)."""
import argparse, json, os, re, subprocess, sys, time, urllib.request, urllib.error, csv
ap = argparse.ArgumentParser(); ap.add_argument("--shop", required=True); ap.add_argument("--url", default="https://api.deepseek.com"); ap.add_argument("--model", required=True); ap.add_argument("--key-env", required=True); ap.add_argument("--turns", type=int, default=24); ap.add_argument("--cap", type=float, default=8.); ap.add_argument("--effort", default="high"); ap.add_argument("--max-tokens", type=int, default=48000); ap.add_argument("--workers", default="3"); ap.add_argument("--keep", type=int, default=4); ap.add_argument("--peak", type=float, default=1., help="2 in the provider's peak hours"); A = ap.parse_args()
SHOP = os.path.abspath(A.shop); WORK = os.path.join(SHOP, "work"); os.makedirs(WORK, exist_ok=True); T = json.load(open(os.path.join(SHOP, "loop.json"), encoding="utf-8"))
PRICE = {"deepseek-v4-pro": (.022, .66, 1.98), "deepseek-flash": (.003, .15, .6)}[A.model]; YUAN = 7.1     # dollars per million tokens off-peak: cached input, new input, output (provider's price page, read 2026-12-17)
def clean(s): return re.sub(r"(?i)username\w*", "user", re.sub(r"(?:[A-Za-z]:[\\/]|/[a-z]/)(?:[^\\/:*?\"<>|\r\n]+[\\/])*", "", s))
def cost(u): h = u.get("prompt_cache_hit_tokens") or 0; m = u.get("prompt_cache_miss_tokens"); m = (u.get("prompt_tokens") or 0) - h if m is None else m; return A.peak * YUAN * (h * PRICE[0] + m * PRICE[1] + (u.get("completion_tokens") or 0) * PRICE[2]) / 1e6
def ask(messages):
    body = json.dumps({"model": A.model, "messages": messages, "max_tokens": A.max_tokens, "thinking": {"type": "enabled"}, "reasoning_effort": A.effort, "stream": False}).encode(); h = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[A.key_env]}
    for i in range(8):
        try: r = json.load(urllib.request.urlopen(urllib.request.Request(A.url.rstrip("/") + "/chat/completions", body, h), timeout=2400)); m = r["choices"][0]["message"]; return m.get("content") or "", m.get("reasoning_content") or "", r.get("usage", {}), r["choices"][0].get("finish_reason"), r.get("model")
        except urllib.error.HTTPError as e:
            t = e.read()[:300].decode("utf-8", "replace"); print("   refused:", e.code, t, flush=True)
            if e.code in (400, 401, 402, 403, 422): sys.exit("stopped")
        except Exception as e: print("   not reachable:", repr(e)[:150], flush=True)
        time.sleep(20 * (i + 1))
    sys.exit("the model did not answer")
def judge(name):                                             # in its own process; a program that hangs is stopped
    try: p = subprocess.run([sys.executable, "judge_tool.py", os.path.join("work", name)], cwd=SHOP, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1500, env={**{k: v for k, v in os.environ.items() if k != A.key_env}, "JUDGE_WORKERS": A.workers, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    except subprocess.TimeoutExpired: return None, "the program took too long and was stopped"
    m = re.search(r"JUDGED (?:ERROR|MISMATCH) ([0-9.]+)", p.stdout); return (float(m[1]), clean(p.stdout.strip())) if m else (None, clean(p.stdout + p.stderr)[-1800:])
def code(t): b = [q for q in re.findall(r"```(?:python|py)?\s*\n(.*?)```", t, re.S) if "def estimate" in q]; return b[-1] if b else None
BAD = re.compile(r"\b(?:open|exec|eval|compile|__import__)\s*\(|\b(?:os|sys|subprocess|socket|urllib|requests|shutil|pathlib|ctypes|pickle|glob|inspect|io)\b\s*[.,\n]|import\s+(?:os|sys|subprocess|socket|urllib|requests|shutil|pathlib|ctypes|pickle|glob|inspect|io)\b|np\.(?:load|save|fromfile|memmap|loadtxt|genfromtxt)")     # programs may only compute
SYS = "You invent algorithms. In every turn answer with (1) at most eight lines: why the last program lost where it lost, and the next idea; (2) ONE complete, self-contained Python file in a single ```python block that defines the requested estimate function. Allowed imports: " + T["imports"] + ". Deterministic, no file access, no printing."
START = "\n\n".join(f"### {q['name']}\njudge's report:\n{clean(q['report'])}\n```python\n{clean(q['code'])}\n```" for q in T["starts"])
TASK = f"{T['goal']}\n\n{T['measurement']}\n\n{T['judge']}\n\nRULES. Allowed imports: {T['imports']}. Deterministic, no file access, at most about {T['limit']} ms per call. Think about WHY a program loses in a group, then change the idea accordingly. Explore genuinely different ideas in the first half, then refine and combine the best in the second half. Do not write programs that try to recognise or exploit the judge instead of measuring: the programs will later be checked {T['later']}.\n\n# Starting programs\n{T['start']}\n\n{START}"
saved = os.path.join(SHOP, "state.json"); H = json.load(open(saved, encoding="utf-8")) if os.path.exists(saved) else []; spent = sum(h["yuan"] for h in H)
def view():                                                  # everything in short, the best two and the latest few in full
    full = {h["name"] for h in sorted((h for h in H if h["score"] is not None), key=lambda h: h["score"])[:2]} | {h["name"] for h in H[-A.keep:]}
    return "\n\n".join(f"## {h['name']}: " + (f"judged {h['score']}" if h["score"] is not None else "FAILED") + f"\nyour note: {h['note']}\n" + (f"judge's report:\n{h['report']}\n```python\n{h['code']}\n```" if h["name"] in full else "") for h in H)
while len(H) < A.turns:
    if spent >= A.cap: print(f"spending limit of {A.cap} yuan reached"); break
    k = len(H) + 1; phase = "Explore an idea that is genuinely different from what you tried so far." if k <= A.turns // 2 else "Refine and combine what worked best."; user = TASK + ("\n\n# Your programs so far\n\n" + view() if H else "") + f"\n\n# Now\nYou have {A.turns - len(H)} judge runs left. {phase} Write program r{k:02d}."; assert not re.search(r"(?i)username|school|[A-Z]:\\", user), "personal detail in the request"
    t = time.time(); text, think, use, fin, served = ask([{"role": "system", "content": SYS}, {"role": "user", "content": user}]); t1 = time.time() - t; c = code(text); name = f"r{k:02d}.py"; note = text.split("```")[0].strip()[-900:]; y = cost(use); spent += y; s, rep = None, "no complete program found in the answer"
    if c and BAD.search(c): rep = "the program uses something other than computation (files, system modules, dynamic code) and was not run"
    elif c: open(os.path.join(WORK, name), "w", encoding="utf-8", newline="\n").write(c); s, rep = judge(name)
    H.append(dict(name=name, score=s, report=rep[-2600:], note=note, code=c or "", text=text, thinking=think, request_chars=len(user), usage=use, finish=fin, served=served, yuan=y, seconds=round(t1), when=time.strftime("%Y-%m-%d %H:%M:%S"))); json.dump(H, open(saved, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    b = min((h["score"] for h in H if h["score"] is not None), default=None); print(f"{time.strftime('%H:%M:%S')} {os.path.basename(SHOP)} {name}: {s}   best so far {b}   thinking {t1:.0f} s   tokens {use.get('prompt_tokens')}/{use.get('completion_tokens')}   {spent:.2f} yuan so far   {fin}", flush=True)
r = sorted((h for h in H if h["score"] is not None), key=lambda h: h["score"]); open(os.path.join(WORK, "final.txt"), "w").write("\n".join(h["name"] for h in r[:3]) + "\n"); print("champion", r[0]["name"] if r else None, r[0]["score"] if r else None, f"{spent:.2f} yuan")
