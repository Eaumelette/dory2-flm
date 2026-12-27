"""Compare ref_dory2.py (--out JSON) top logprobs with llama-server /v1/completions output.

Usage:
  .venv\\Scripts\\python.exe scripts\\compare_logprobs.py work\\ref_cpu_k4.json work\\ref_srv.json
"""
import json
import pathlib
import sys

cpu = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
srv = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8-sig"))

# server: OpenAI-style /v1/completions with new logprobs.content[0].top_logprobs or legacy
c = srv["choices"][0]
lp = c.get("logprobs") or {}
if isinstance(lp, dict) and lp.get("content"):
    entries = lp["content"][0]["top_logprobs"]
    srv_top = [(e["id"], e["token"], e["logprob"]) for e in entries]
elif isinstance(lp, dict) and lp.get("top_logprobs"):
    entries = lp["top_logprobs"][0]
    srv_top = [(int(k), None, v) for k, v in entries.items()]
else:
    raise SystemExit("unrecognized server logprobs format")
cpu_map = {e["id"]: e for e in cpu["top"]}
srv_map = {i: (tok, v) for i, tok, v in srv_top}

print("CPU prompt ids:", cpu["ids"])
print(f"{'id':>7} {'token':<16} {'cpu':>9} {'llama.cpp':>9} {'diff':>8}")
ids = sorted(set(cpu_map) | set(srv_map), key=lambda i: -max(cpu_map.get(i, {}).get("logprob", -99), srv_map.get(i, (None, -99))[1]))
for i in ids[:20]:
    a = cpu_map.get(i, {}).get("logprob")
    b = srv_map.get(i, (None, None))[1]
    tok = (srv_map.get(i, (None, None))[0] or (cpu_map.get(i) or {}).get("token"))
    d = None if a is None or b is None else a - b
    print(f"{i:>7} {repr(tok):<16} {('%.5f' % a) if a is not None else '-':>9} {('%.5f' % b) if b is not None else '-':>9} {('%.5f' % d) if d is not None else '-':>8}")
common = [i for i in cpu_map if i in srv_map]
if common:
    diffs = [abs(cpu_map[i]["logprob"] - srv_map[i][1]) for i in common]
    print(f"common={len(common)} max_abs_diff={max(diffs):.5f} mean_abs_diff={sum(diffs)/len(diffs):.5f}")
# rank correlation on common ids
    ids_sorted_cpu = [i for i in cpu["top"] if i in srv_map]
    print("cpu top-k present in server top-k:", len(ids_sorted_cpu), "/", len(cpu["top"]))
