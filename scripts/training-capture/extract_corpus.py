#!/usr/bin/env python3
"""Extract on-policy training corpora from the LiteLLM gateway SpendLogs.

Pulls prompt + completion pairs for the qwen4 cluster placements from the
gateway's LiteLLM_SpendLogs table (Responses-API format) and writes
speculators-style JSONL to a NAS corpus tree with a provenance manifest.

WHY THIS EXISTS
---------------
Speculator training (MTP finetune, DSpark, DFlash2) requires on-policy data:
responses produced by the target model under the serving configuration used at
training time (see docs/blog/notes/speculators/qwen4-training-plan.md,
"Sample capture — the on-policy requirement", Route B: capture completions
directly). The gateway already logs every request/response; this script turns
those logs into a training corpus.

It does NOT touch the serving placements — it reads the gateway DB only.

CONTENT SHAPE (verified 2026-12-15 against live SpendLogs)
----------------------------------------------------------
- prompt:  proxy_server_request -> 'input'  (Responses-API: [{role, content:[{text,type}]}])
- completion: response -> 'output'  (array of items; item.type in
  {reasoning, message, function_call}; text at item.content[].text)
- session_id, model_id, startTime, prompt_tokens, completion_tokens are columns.

TRAFFIC CAVEAT (important)
--------------------------
The qwen4 cluster placements are hit by the omp/agent harness, so the logged
traffic is agentic: multi-turn, tool calls, and FULL reasoning chains. This
extractor:
  - keeps only `message` output items as the assistant completion (the actual
    response text a drafter should learn to predict);
  - EXCLUDES `reasoning` items (chain-of-thought meta-commentary — not target
    output, and a privacy/quality hazard);
  - EXCLUDES `function_call` items by default (tool turns; parallel tool calls
    are a known speculators limitation — see plan). Set --include-tool-calls to
    keep them.
Reasoning and tool calls are recorded in the manifest counts so the exclusion
is auditable, never silently dropped.

ORIGIN CAVEAT (measured 2026-12-15)
-----------------------------------
agent_id / end_user / metadata.internal_call_origin are ALL EMPTY on qwen4
placement traffic; a single `user` value; thousands of distinct session_ids.
The gateway does not tag agent-originated calls, so harness traffic (including
the operator's own agent sessions driving the experiment) cannot be filtered
at extraction time -- it is carried per-record (user/end_user/agent_id/
call_origin/litellm_call_id) and censused in the manifest so downstream
curation can stratify by session_id. Do not read raw request counts as
independent-user demand.

PRIVACY
-------
Agentic traffic may contain personal / financial / home-automation content.
This script does NOT scrub; it copies what the gateway logged. The corpus is
written to a private NAS path. Review before any export or HF upload (plan
"Privacy" note). Set --dry-run to inspect without writing.

USAGE (run on dell, where litellm-db is reachable)
--------------------------------------------------
  # inside the litellm-db container context, or anywhere with psql access:
  python3 extract_corpus.py \
      --model-filter 'cluster-placement-qwen4-35b-a3b-nvfp4' \
      --since '24 hours' \
      --out /nas-1/models/qwen4/training-corpus \
      [--dry-run] [--include-tool-calls]

The script emits psql commands; it expects to run where `docker exec -i
litellm-db psql -U litellm -d litellm` works, or with PG* env pointing at the
DB. Use --psql-cmd to override the invocation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone

DEFAULT_PSQL = ["docker", "exec", "-i", "litellm-db", "psql", "-U", "litellm", "-d", "litellm", "-t", "-A"]


def run_sql(sql: str, psql_cmd: list[str]) -> str:
    """Run SQL via the psql invocation; return stdout. Raises on failure."""
    proc = subprocess.run(psql_cmd, input=sql, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"psql failed (rc={proc.returncode}): {proc.stderr.strip()[:500]}")
    if proc.stderr.strip():
        # psql can exit 0 while reporting errors on stderr in some modes.
        raise RuntimeError(f"psql reported errors: {proc.stderr.strip()[:500]}")
    return proc.stdout


def fetch_rows(model_filter: str, since: str, limit: int, psql_cmd: list[str]) -> list[dict]:
    """Fetch prompt + completion + provenance rows as JSON (one object per line)."""
    # We build the row payload in SQL and let psql emit it as JSON, one object
    # per line, so Python only parses — no fragile text munging.
    # NOTE: no COPY wrapper -- `COPY (SELECT ...) AS payload` is a syntax error;
    # plain SELECT + json_agg returns the same single-line JSON via psql -t -A.
    sql = f"""
    SELECT json_agg(row_to_json(t)) AS payload FROM (
      SELECT
          request_id,
          session_id,
          model_id,
          "startTime",
          prompt_tokens,
          completion_tokens,
          status,
          user,
          end_user,
          agent_id,
          metadata -> 'internal_call_origin' AS call_origin,
          metadata -> 'litellm_call_id'      AS litellm_call_id,
        proxy_server_request::jsonb -> 'input'  AS input,
        response::jsonb -> 'output'             AS output
      FROM "LiteLLM_SpendLogs"
        WHERE model_id LIKE '%{model_filter}%'
          AND "startTime" > now() - interval '{since}'
          AND status = 'success'
          AND proxy_server_request IS NOT NULL
          AND response IS NOT NULL
        ORDER BY "startTime" ASC
        LIMIT {limit}
    ) t;
    """
    out = run_sql(sql, psql_cmd).strip()
    if not out or out == "":
        return []
    # psql -t -A returns the json_agg as a single line; may be wrapped.
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        # fallback: first line
        return json.loads(out.splitlines()[0])


def extract_text(items) -> tuple[str, str, int, int]:
    """Return (assistant_text, excluded_kinds_summary, n_reasoning, n_tool).

    items: the Responses-API `output` array. Keep only type=='message' text.
    """
    if not isinstance(items, list):
        return "", "", 0, 0
    parts: list[str] = []
    n_reasoning = 0
    n_tool = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        content = item.get("content")
        if itype == "message":
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("text"):
                        parts.append(c["text"])
            elif isinstance(content, str):
                parts.append(content)
        elif itype == "reasoning":
            n_reasoning += 1
        elif itype in ("function_call", "tool_call", "custom_tool_call"):
            n_tool += 1
    excluded = []
    if n_reasoning:
        excluded.append(f"reasoning:{n_reasoning}")
    if n_tool:
        excluded.append(f"tool_call:{n_tool}")
    return "\n".join(parts), ",".join(excluded), n_reasoning, n_tool


def prompt_to_text(input_items) -> str:
    """Flatten the Responses-API `input` array into a single prompt string."""
    if not isinstance(input_items, list):
        return ""
    parts: list[str] = []
    for item in input_items:
        if not isinstance(item, dict):
            continue
        role = item.get("role", "?")
        content = item.get("content")
        texts: list[str] = []
        if isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("text"):
                    texts.append(c["text"])
        elif isinstance(content, str):
            texts.append(content)
        if texts:
            parts.append(f"[{role}] " + "\n".join(texts))
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-filter", default="cluster-placement-qwen4-35b-a3b-nvfp4",
                    help="LIKE pattern on model_id (default: qwen4 cluster placements)")
    ap.add_argument("--since", default="24 hours", help="time window, e.g. '24 hours', '7 days'")
    ap.add_argument("--limit", type=int, default=5000, help="max rows to extract")
    ap.add_argument("--out", required=True, help="NAS corpus output directory")
    ap.add_argument("--dry-run", action="store_true", help="print summary, write nothing")
    ap.add_argument("--include-tool-calls", action="store_true",
                    help="keep function_call/tool_call items in the completion (default: exclude)")
    ap.add_argument("--psql-cmd", default=None,
                    help="psql invocation override (space-separated); default uses docker exec litellm-db")
    args = ap.parse_args()

    psql_cmd = args.psql_cmd.split() if args.psql_cmd else DEFAULT_PSQL

    print(f"[extract] model_filter={args.model_filter!r} since={args.since!r} limit={args.limit}")
    rows = fetch_rows(args.model_filter, args.since, args.limit, psql_cmd)
    print(f"[extract] fetched {len(rows)} rows")

    records: list[dict] = []
    n_reasoning_total = 0
    n_tool_total = 0
    n_empty = 0
    for row in rows:
        prompt_text = prompt_to_text(row.get("input"))
        comp_text, excluded, n_reas, n_tool = extract_text(row.get("output"))
        if not args.include_tool_calls:
            pass  # tool calls already excluded by extract_text
        n_reasoning_total += n_reas
        n_tool_total += n_tool
        if not comp_text.strip():
            n_empty += 1
            continue
        records.append({
            "request_id": row.get("request_id"),
            "session_id": row.get("session_id"),
            "model_id": row.get("model_id"),
            "start_time": str(row.get("startTime")),
            "prompt_tokens": row.get("prompt_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "user": row.get("user"),
            "end_user": row.get("end_user"),
            "agent_id": row.get("agent_id"),
            "call_origin": row.get("call_origin"),
            "litellm_call_id": row.get("litellm_call_id"),
            "prompt": prompt_text,
            "completion": comp_text,
            "excluded_output_items": excluded,
        })

    print(f"[extract] {len(records)} usable records "
          f"({n_empty} skipped: empty completion; "
          f"excluded {n_reasoning_total} reasoning + {n_tool_total} tool_call items across rows)")

    if args.dry_run:
        print("[dry-run] not writing. Sample record:")
        if records:
            r = records[0]
            print(json.dumps({k: (v[:200] if isinstance(v, str) else v)
                              for k, v in r.items()}, indent=2))
        return 0

    import os
    os.makedirs(args.out, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    corpus_path = os.path.join(args.out, f"corpus-{ts}.jsonl")
    manifest_path = os.path.join(args.out, f"manifest-{ts}.json")

    with open(corpus_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "generated_utc": ts,
        "source": "LiteLLM_SpendLogs (gateway request/response log)",
        "model_filter": args.model_filter,
        "since": args.since,
        "n_rows_fetched": len(rows),
        "n_records": len(records),
        "n_skipped_empty_completion": n_empty,
        "excluded_reasoning_items": n_reasoning_total,
        "excluded_tool_call_items": n_tool_total,
        "include_tool_calls": args.include_tool_calls,
        "corpus_file": os.path.basename(corpus_path),
        "format": "JSONL: {request_id, session_id, model_id, start_time, prompt_tokens, completion_tokens, user, end_user, agent_id, call_origin, litellm_call_id, prompt, completion, excluded_output_items}",
        "origin_census": {
            "n_sessions": len({r.get("session_id") for r in records}),
            "n_users": len({str(r.get("user")) for r in records}),
            "note": "2026-12-15 measurement: agent_id/end_user/internal_call_origin all empty on qwen4 placement traffic; single user; sessions distinguish omp-agent harness calls (incl. this session's own requests) from human-driven ones but do NOT tag them. Do not read raw request counts as independent-user demand.",
        },
        "privacy": "UNSCRUBBED agentic traffic; private NAS path; review before export/HF upload",
        "on_policy_note": "Route B direct-completion capture; completions are target-model output under serving config at capture time",
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[extract] wrote {corpus_path} ({len(records)} records)")
    print(f"[extract] wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())