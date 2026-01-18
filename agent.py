from __future__ import annotations

import os
import re
import json
import difflib
from pathlib import Path
from datetime import datetime, UTC
from typing import Any, Dict, List, Optional, Tuple
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END

# Optional Claude
try:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import SystemMessage, HumanMessage
except Exception:
    ChatAnthropic = None
    SystemMessage = HumanMessage = None


# ============================================================
# ENV
# ============================================================
load_dotenv()

def env_truthy(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "y", "on")

def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except Exception:
        return default


# ============================================================
# STATE
# ============================================================
class AgentState(TypedDict, total=False):
    repo_path: str
    use_claude: bool
    claude_model: str

    files: List[str]                     # relative paths
    file_summaries: Dict[str, str]       # relpath -> summary

    # pending edit flow
    pending_file: str
    pending_new_text: str
    pending_diff: str
    pending_reason: str

    # last answer
    answer: str


# ============================================================
# FILESYSTEM TOOLS
# ============================================================
IGNORE_DIRS = {".git", ".terraform", ".venv", "node_modules", "__pycache__", ".idea", ".vscode"}
ALLOWED_EXTS = {".tf", ".tfvars", ".hcl", ".md", ".txt", ".yml", ".yaml", ".json", ".sh", ".ps1"}

def repo_root(state: AgentState) -> Path:
    return Path(state["repo_path"]).resolve()

def safe_rel(p: Path, root: Path) -> str:
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except Exception:
        return str(p)

def read_text(p: Path, max_bytes: int) -> str:
    if not p.exists() or not p.is_file():
        return ""
    data = p.read_bytes()
    if len(data) > max_bytes:
        data = data[:max_bytes]
    return data.decode("utf-8", errors="ignore")

def list_repo_files(root: Path, max_files: int) -> List[str]:
    out: List[str] = []
    for p in root.rglob("*"):
        if len(out) >= max_files:
            break
        if any(part in IGNORE_DIRS for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
            out.append(safe_rel(p, root))
    out.sort(key=lambda x: x.lower())
    return out

def safe_open_file(root: Path, relpath: str) -> Path:
    p = (root / relpath).resolve()
    # block path traversal
    if root.resolve() not in p.parents and p != root.resolve():
        raise ValueError("Blocked path traversal.")
    return p

def make_unified_diff(old: str, new: str, filename: str) -> str:
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"{filename} (old)",
        tofile=f"{filename} (new)",
        lineterm="",
    )
    return "\n".join(diff)

def write_file_with_backup(path: Path, new_text: str) -> str:
    backup = path.with_suffix(path.suffix + ".bak")
    if path.exists():
        backup.write_text(path.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
    path.write_text(new_text, encoding="utf-8")
    return str(backup)

# ============================================================
# TERRAFORM "EXPLAIN" TOOL (local heuristics)
# ============================================================
def summarize_tf_file(text: str, relpath: str) -> str:
    lines = text.splitlines()
    providers = sorted(set(re.findall(r'^\s*provider\s+"([^"]+)"', text, flags=re.MULTILINE)))
    modules = re.findall(r'^\s*module\s+"([^"]+)"', text, flags=re.MULTILINE)
    resources = re.findall(r'^\s*resource\s+"([^"]+)"\s+"([^"]+)"', text, flags=re.MULTILINE)
    variables = re.findall(r'^\s*variable\s+"([^"]+)"', text, flags=re.MULTILINE)
    outputs = re.findall(r'^\s*output\s+"([^"]+)"', text, flags=re.MULTILINE)

    resource_types = [rt for rt, _ in resources]
    aws_services: Dict[str, int] = {}
    for rt in resource_types:
        if rt.startswith("aws_"):
            svc = rt[len("aws_"):].split("_", 1)[0]
        else:
            svc = "other"
        aws_services[svc] = aws_services.get(svc, 0) + 1

    head = f"{relpath}: "
    if relpath.endswith(".tf"):
        head += "Terraform configuration file."
    elif relpath.endswith(".tfvars"):
        head += "Terraform variables values file."
    elif relpath.endswith(".hcl"):
        head += "HCL configuration (could be Terraform related)."
    else:
        head += "Repository file."

    parts = [head]

    if providers:
        parts.append(f"Providers: {', '.join(providers)}.")
    if modules:
        parts.append(f"Modules: {', '.join(sorted(set(modules)))}.")
    if resources:
        parts.append(f"Resources: {len(resources)} defined.")
        if aws_services:
            top = sorted(aws_services.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            parts.append("AWS services: " + ", ".join([f"{k}({v})" for k, v in top]) + ".")
    if variables:
        parts.append(f"Inputs (variables): {len(variables)}.")
    if outputs:
        parts.append(f"Outputs: {len(outputs)}.")

    # Add a tiny preview of first non-empty lines (useful without LLM)
    preview = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        preview.append(s[:120])
        if len(preview) >= 3:
            break
    if preview:
        parts.append("Preview: " + " | ".join(preview))

    return " ".join(parts)

# ============================================================
# OPTIONAL CLAUDE HELPERS
# ============================================================
def claude_available(state: AgentState) -> Tuple[bool, str]:
    if not state.get("use_claude", False):
        return False, "Claude disabled (USE_CLAUDE=false)."
    if ChatAnthropic is None:
        return False, "Claude libs missing (install langchain-anthropic + anthropic)."
    if not os.getenv("ANTHROPIC_API_KEY"):
        return False, "ANTHROPIC_API_KEY missing."
    return True, ""

def claude_explain_files(state: AgentState, files: List[str], summaries: Dict[str, str]) -> str:
    ok, why = claude_available(state)
    if not ok:
        return f"(Claude not used) {why}"

    llm = ChatAnthropic(model=state.get("claude_model") or os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest"), temperature=0)
    payload = json.dumps({"files": files, "local_summaries": summaries}, indent=2)

    system = (
        "You are a Terraform repo assistant. "
        "Given a list of files and local summaries, produce a clear explanation of the repo structure. "
        "Do not invent details not supported by the summaries."
    )
    user = (
        "Explain what this repo contains and what each major Terraform file likely does. "
        "Group files logically (core, networking, eks, variables/outputs, etc). "
        "Return markdown.\n\n"
        f"{payload}"
    )
    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return resp.content if isinstance(resp.content, str) else str(resp.content)
    except Exception as e:
        return f"Claude failed gracefully: {type(e).__name__}: {e}"

def claude_plan_edit(state: AgentState, file_path: str, old_text: str, instruction: str) -> Tuple[str, str]:
    """
    Returns (new_text, explanation). If Claude not available, returns ("", reason).
    """
    ok, why = claude_available(state)
    if not ok:
        return "", why

    llm = ChatAnthropic(model=state.get("claude_model") or os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest"), temperature=0)

    system = (
        "You are a careful Terraform code editor. "
        "You must preserve formatting as much as possible and only change what is necessary. "
        "Return ONLY a JSON object with keys: new_text, explanation. No extra text."
    )
    user = (
        f"File: {file_path}\n"
        f"Instruction: {instruction}\n\n"
        "Current file content:\n"
        "-----\n"
        f"{old_text}\n"
        "-----\n"
        "Return JSON with full new_text."
    )
    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
        # try to parse JSON from response
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return "", "Claude response did not contain JSON."
        obj = json.loads(m.group(0))
        new_text = obj.get("new_text", "")
        explanation = obj.get("explanation", "")
        if not new_text:
            return "", "Claude returned empty new_text."
        return new_text, explanation
    except Exception as e:
        return "", f"Claude failed: {type(e).__name__}: {e}"

# ============================================================
# LANGGRAPH NODES
# ============================================================
def node_index_repo(state: AgentState) -> AgentState:
    root = repo_root(state)
    max_files = env_int("MAX_FILES", 800)
    files = list_repo_files(root, max_files=max_files)

    summaries: Dict[str, str] = {}
    max_bytes = env_int("MAX_FILE_BYTES", 1_500_000)

    for f in files:
        p = safe_open_file(root, f)
        txt = read_text(p, max_bytes=max_bytes)
        if f.endswith((".tf", ".tfvars", ".hcl", ".md")):
            summaries[f] = summarize_tf_file(txt, f)
        else:
            summaries[f] = f"{f}: File."

    return {"files": files, "file_summaries": summaries}

def node_chat(state: AgentState) -> AgentState:
    root = repo_root(state)
    max_bytes = env_int("MAX_FILE_BYTES", 1_500_000)

    print("\n✅ Repo Agent Ready")
    print(f"Repo: {root}")
    print("Commands:")
    print("  - files")
    print("  - explain               (local summaries)")
    print("  - explain claude        (better explanation; needs valid key)")
    print("  - show <file>")
    print("  - modify <file> :: <instruction>     (creates diff + asks approve)")
    print("  - approve               (applies last planned change)")
    print("  - cancel                (discard pending change)")
    print("  - exit")
    print()

    while True:
        q = input("You> ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            return {"answer": "Bye"}

        # 1) list files
        if q.lower() == "files":
            files = state.get("files", [])
            out = "Files:\n" + "\n".join(f"- {f}" for f in files)
            print("\nAgent>\n" + out + "\n")
            state["answer"] = out
            continue

        # 2) explain files
        if q.lower() == "explain":
            # local explanation
            summaries = state.get("file_summaries", {})
            # show top-level tf files first
            key_files = [f for f in state.get("files", []) if f.endswith(".tf")]
            lines = ["Repo explanation (local):", ""]
            for f in key_files[:60]:
                lines.append(f"- {summaries.get(f, f)}")
            if len(key_files) > 60:
                lines.append(f"\n...(showing 60 of {len(key_files)} .tf files)")
            out = "\n".join(lines)
            print("\nAgent>\n" + out + "\n")
            state["answer"] = out
            continue

        if q.lower() == "explain claude":
            files = state.get("files", [])
            summaries = state.get("file_summaries", {})
            out = claude_explain_files(state, files, summaries)
            print("\nAgent>\n" + out + "\n")
            state["answer"] = out
            continue

        # 3) show file
        if q.lower().startswith("show "):
            rel = q[5:].strip()
            try:
                p = safe_open_file(root, rel)
                txt = read_text(p, max_bytes=max_bytes)
                if not txt:
                    out = f"Could not read file: {rel}"
                else:
                    # print first 250 lines
                    lines = txt.splitlines()
                    if len(lines) > 250:
                        lines = lines[:250] + ["", f"...(truncated, showing first 250 lines)"]
                    out = "\n".join(lines)
            except Exception as e:
                out = f"Error: {e}"
            print("\nAgent>\n" + out + "\n")
            state["answer"] = out
            continue

        # 4) modify <file> :: <instruction>
        if q.lower().startswith("modify "):
            rest = q[len("modify "):].strip()
            if "::" not in rest:
                out = "Usage: modify <file> :: <instruction>"
                print("\nAgent>\n" + out + "\n")
                state["answer"] = out
                continue

            file_part, instruction = [x.strip() for x in rest.split("::", 1)]
            rel = file_part

            try:
                p = safe_open_file(root, rel)
                old = read_text(p, max_bytes=max_bytes)
                if not old:
                    out = f"Cannot read file: {rel}"
                    print("\nAgent>\n" + out + "\n")
                    state["answer"] = out
                    continue

                new_text, reason = claude_plan_edit(state, rel, old, instruction)
                if not new_text:
                    # fallback: very simple local replace instruction pattern
                    # Example: modify main.tf :: replace "t2.micro" -> "t3.micro"
                    m = re.search(r'replace\s+"(.+?)"\s*->\s*"(.+?)"', instruction, flags=re.IGNORECASE)
                    if m:
                        a, b = m.group(1), m.group(2)
                        new_text = old.replace(a, b)
                        reason = f"Local replace applied: '{a}' -> '{b}'"
                    else:
                        out = (
                            "Could not create edit plan.\n"
                            f"Reason: {reason}\n\n"
                            "Tip: Enable Claude or use local pattern:\n"
                            '  modify <file> :: replace "OLD" -> "NEW"'
                        )
                        print("\nAgent>\n" + out + "\n")
                        state["answer"] = out
                        continue

                diff = make_unified_diff(old, new_text, rel)
                if not diff.strip():
                    out = "No changes were produced."
                    print("\nAgent>\n" + out + "\n")
                    state["answer"] = out
                    continue

                # store pending plan
                state["pending_file"] = rel
                state["pending_new_text"] = new_text
                state["pending_diff"] = diff
                state["pending_reason"] = reason or "No explanation."

                out = (
                    f"Planned change for: {rel}\n"
                    f"Reason: {state['pending_reason']}\n\n"
                    "DIFF (preview):\n"
                    "```diff\n" + diff + "\n```\n\n"
                    "Type: approve  (to apply)  or  cancel"
                )
                print("\nAgent>\n" + out + "\n")
                state["answer"] = out
                continue

            except Exception as e:
                out = f"Error planning modification: {e}"
                print("\nAgent>\n" + out + "\n")
                state["answer"] = out
                continue

        # 5) approve
        if q.lower() == "approve":
            rel = state.get("pending_file")
            new_text = state.get("pending_new_text")
            diff = state.get("pending_diff")
            if not rel or not new_text or not diff:
                out = "No pending change to approve. Use: modify <file> :: <instruction>"
                print("\nAgent>\n" + out + "\n")
                state["answer"] = out
                continue
            try:
                p = safe_open_file(root, rel)
                backup = write_file_with_backup(p, new_text)
                out = f"✅ Applied change to {rel}\nBackup created: {backup}"
                # clear pending
                state.pop("pending_file", None)
                state.pop("pending_new_text", None)
                state.pop("pending_diff", None)
                state.pop("pending_reason", None)
                print("\nAgent>\n" + out + "\n")
                state["answer"] = out
                continue
            except Exception as e:
                out = f"Failed to apply: {e}"
                print("\nAgent>\n" + out + "\n")
                state["answer"] = out
                continue

        # 6) cancel
        if q.lower() == "cancel":
            state.pop("pending_file", None)
            state.pop("pending_new_text", None)
            state.pop("pending_diff", None)
            state.pop("pending_reason", None)
            out = "Cancelled pending change."
            print("\nAgent>\n" + out + "\n")
            state["answer"] = out
            continue

        # fallback: treat as a general repo question
        # If Claude is available, we can answer using local summaries (not full RAG yet).
        ok, why = claude_available(state)
        if ok:
            llm = ChatAnthropic(model=state.get("claude_model") or os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest"), temperature=0)
            summaries = state.get("file_summaries", {})
            # keep prompt small: send top ~80 summaries
            items = list(summaries.items())[:80]
            payload = json.dumps({"files": [k for k, _ in items], "summaries": {k: v for k, v in items}}, indent=2)

            system = (
                "You are a Terraform repo assistant. Answer using the provided file summaries. "
                "If you need a specific file's content, ask the user to run: show <file>."
            )
            user = f"User question: {q}\n\nFile summaries JSON:\n{payload}\n"
            try:
                resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                out = resp.content if isinstance(resp.content, str) else str(resp.content)
            except Exception as e:
                out = f"Claude failed gracefully: {type(e).__name__}: {e}"
        else:
            out = (
                "I can’t answer that as a natural-language repo question because Claude is not available.\n"
                f"Reason: {why}\n\n"
                "You can still use commands:\n"
                "  files | explain | show <file> | modify <file> :: replace \"OLD\" -> \"NEW\""
            )

        print("\nAgent>\n" + out + "\n")
        state["answer"] = out


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("index", node_index_repo)
    g.add_node("chat", node_chat)

    g.add_edge(START, "index")
    g.add_edge("index", "chat")
    g.add_edge("chat", END)
    return g.compile()


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    repo = os.getenv("TERRAFORM_REPO_PATH")
    if not repo:
        raise SystemExit("Missing TERRAFORM_REPO_PATH in .env")

    root = Path(repo).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"TERRAFORM_REPO_PATH is not a folder: {root}")

    app = build_graph()
    app.invoke({
        "repo_path": str(root),
        "use_claude": env_truthy("USE_CLAUDE", "false"),
        "claude_model": os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest"),
    })


if __name__ == "__main__":
    main()
