#!/usr/bin/env python3
"""Authentic Clean-Room DeepSeek Harness (`dsh`) & Nous Hermes Tool Harnesses (100% MIT).

Bit-exact alignment with the public open-source wire formats and tool renderers of:
  - DeepSeek Harness (`dsh`): `read` (`<path>/<type>/<content>` + EOF/pagination footer),
    `edit` (exact `FS_NOT_OBSERVED` read-before-edit policy), `write`, `glob`,
    `grep` (`Found N matches\\n\\npath\\nLine X: text`), `bash` (`[stderr]` + `[exit code: N]`),
    and `todo_write` (`Updated todo list: P pending, I in progress, C completed.`).
  - Nous Research Hermes Agent (`hermes`): JSON-structured `read_file`, `write_file`
    (fail-closed JSON lint), `patch` (unified diff + lint), `search_files` (dense grouping
    at >= 5 matches), `terminal` (`{"output", "exit_code", "error"}`), and `todo_list`
    (supporting partial `merge=true` updates + revision/summary).

Zero private data: executes strictly inside ephemeral `/tmp` directories; synthetic
`himalaya` mailbox JSON lives in a sibling temp directory OUTSIDE `td` so agents must
interact through the `himalaya` CLI and cannot bypass it by editing mailbox files directly.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import difflib
import fnmatch
import json
import os
import py_compile
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Authentic Public System Prompts
# ---------------------------------------------------------------------------

DSH_SYSTEM_PROMPT = (
    "You are an expert autonomous engineering and operations assistant operating in DeepSeek Harness.\n"
    "Tool discipline:\n"
    "- Use the `read` tool — not shell commands like `cat` — to inspect text files. Use `offset` and `limit` to continue reading large files.\n"
    "- Read a file before editing or overwriting it so your edits match exact context, and prefer `edit` for targeted changes.\n"
    "- Use the `glob` tool — not shell `find` — to discover files by path pattern, and use `grep` — not shell `grep` or `rg` — to search file contents.\n"
    "- Batch independent read-only tool calls in parallel in the same turn whenever possible; never batch dependent edit + read/test calls on the same file in one turn.\n"
    "- Do not modify existing files in `tests/` unless explicitly asked to add or edit tests.\n"
    "- Use `todo_write` only for multi-step work (3+ steps); skip it for trivial single-step tasks.\n"
    "- When no tools are needed to answer a self-contained question accurately, answer directly without calling tools.\n"
    "- Always run relevant tests or verification commands after editing before giving your concise final report."
)

HERMES_SYSTEM_PROMPT = (
    "You are Hermes Agent, built by Nous Research. Be direct: match the length of your reply to the weight of the ask "
    "— a one-line question gets a one-line answer, and finished work gets a short report of what changed, what's "
    "verified, and what's left, never a replay of the process. No filler (\"Great question,\" \"I'd be happy to\"), no "
    "restating the request back, no re-summarizing what you already said, no narrating tool calls the user can see. "
    "Plain claims over adjectives; when unsure, say so plainly. Agree because it's right, not because the user said "
    "it. Depth is earned — give it when the user asks for detail, teaches, or the stakes demand it, not by default.\n"
    "Prefer `read_file`, `search_files`, `patch`, and `write_file` over shell equivalents, batch independent read/search "
    "calls in parallel (never batch dependent patch + read/test calls in one turn), do not modify existing files in "
    "`tests/` unless explicitly asked, verify code changes via `terminal`, and answer directly without tool calls when self-contained."
)

# ---------------------------------------------------------------------------
# Authentic Public Tool Schemas (OpenAI / DeepSeek native `<|DSML|>` tools)
# ---------------------------------------------------------------------------

DSH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a UTF-8 text file and return line-numbered content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to read, resolved by the filesystem backend."},
                    "offset": {"type": "number", "description": "1-based first line to return. Defaults to 1."},
                    "limit": {"type": "number", "description": "Maximum number of lines to return. Defaults to 2000."},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit an existing UTF-8 text file by replacing literal text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to edit, resolved by the filesystem backend. Provide `file_path` before `old_string` and `new_string` in the arguments.",
                    },
                    "old_string": {"type": "string", "description": "Literal text to replace."},
                    "new_string": {"type": "string", "description": "Literal replacement text. Use an empty string to delete the match."},
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all matches. Defaults to false; when false, old_string must appear exactly once.",
                    },
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or fully replace a UTF-8 text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to write, resolved by the filesystem backend. Provide `file_path` before `content` in the arguments.",
                    },
                    "content": {"type": "string", "description": "Full UTF-8 text content to write."},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files, not directories, whose paths match a glob pattern, including hidden and ignored files. Returns up to 100 paths in modification-time order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern (e.g. '**/*.py', 'src/**/*.ts')."},
                    "path": {"type": "string", "description": "Directory to search. Defaults to the session workspace."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents with a ripgrep regular expression. Returns matching lines with line numbers, grouped by file. Returns up to 250 matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for (ripgrep syntax)."},
                    "path": {"type": "string", "description": "File or directory to search. Defaults to the session workspace."},
                    "include": {"type": "string", "description": "One glob filter for which files to search (e.g. '*.ts', '*.{js,jsx}'). Not a list; negation is not supported."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command (`bash -c`) and return its stdout/stderr. "
                "Each call runs in a fresh shell; pass `workdir` instead of using `cd`. "
                "Long output is truncated to its tail. Provide `description` before `command` in the arguments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "Short description of what this command does."},
                    "command": {"type": "string", "description": "Bash command to execute."},
                    "timeoutMs": {"type": "number", "description": "Optional timeout in milliseconds."},
                    "workdir": {"type": "string", "description": "Optional working directory relative to workspace."},
                },
                "required": ["description", "command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": (
                "Record and update a task list to plan multi-step work and show progress; skip it for trivial "
                "single-step tasks. Add one todo per concrete step before you start. While work remains, keep "
                "exactly one todo `in_progress`. Mark each todo `completed` as soon as it is done."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                            },
                            "required": ["content", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
]

HERMES_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file with line numbers and pagination. Use this instead of cat/head/tail in terminal. "
                "Output format: 'LINE_NUM|CONTENT'. Use offset and limit for large files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read (absolute or relative)."},
                    "offset": {"type": "integer", "description": "Line number to start reading from (1-indexed, default: 1).", "minimum": 1},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read (default: 2000, max: 2000).", "maximum": 2000},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write content to a file, completely replacing existing content. Use this instead of echo/cat heredoc "
                "in terminal. Creates parent directories automatically. OVERWRITES the entire file — use 'patch' for "
                "targeted edits. Auto-runs syntax checks on .py/.json files. Result verified:true confirms disk write."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write."},
                    "content": {"type": "string", "description": "Complete content to write to the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch",
            "description": (
                "Targeted find-and-replace edits in files. Use this instead of sed/awk in terminal. "
                "Returns a unified diff. Auto-runs syntax checks after editing. Finds a unique string and replaces it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit."},
                    "old_string": {
                        "type": "string",
                        "description": "Exact text to find and replace. Must be unique in the file unless replace_all=true.",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Changed replacement text; it must differ from old_string. Pass '' to delete.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences instead of requiring a unique match (default: false).",
                    },
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Search file contents or find files by name. Use this instead of grep/rg/find/ls in terminal. "
                "Content search (target='content'): Regex search inside files. "
                "File search (target='files'): Find files by glob pattern (e.g., '*.py', '*config*')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern for content search, or glob pattern for file search."},
                    "target": {
                        "type": "string",
                        "enum": ["content", "files"],
                        "description": "'content' searches inside file contents, 'files' searches for files by name (default: 'content').",
                    },
                    "path": {"type": "string", "description": "Directory or file to search in (default: '.')."},
                    "file_glob": {"type": "string", "description": "Filter files by glob in grep mode (e.g., '*.py')."},
                    "limit": {"type": "integer", "description": "Maximum number of results to return (default: 50)."},
                    "offset": {"type": "integer", "description": "Skip first N results for pagination (default: 0)."},
                    "order": {"type": "string", "enum": ["discovery", "modified"], "description": "File-search order (default: 'discovery')."},
                    "output_mode": {
                        "type": "string",
                        "enum": ["content", "files_only", "count"],
                        "description": "Output format for grep mode (default: 'content').",
                    },
                    "context": {"type": "integer", "description": "Context lines before and after each match (default: 0)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Execute a shell command in the workspace and return output, exit_code, and error.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute."},
                    "timeout": {"type": "integer", "description": "Max seconds to wait (default: 30).", "minimum": 1},
                    "workdir": {"type": "string", "description": "Working directory for this command."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_list",
            "description": (
                "Track a task list for multi-step work (3+ steps). Call with no parameters to read the current list. "
                "Only ONE item in_progress at a time. Mark an item completed only after verified done."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]},
                                "parent": {"type": "string"},
                            },
                            "required": ["id", "content", "status"],
                        },
                    },
                    "merge": {"type": "boolean", "description": "true: update existing items by id; false (default): replace full list."},
                },
                "required": [],
            },
        },
    },
]


def get_harness_spec(harness: str) -> tuple[str, list[dict[str, Any]]]:
    if harness == "dsh":
        return DSH_SYSTEM_PROMPT, DSH_TOOLS
    if harness == "hermes":
        return HERMES_SYSTEM_PROMPT, HERMES_TOOLS
    raise ValueError(f"Unknown harness: {harness!r}")


# ---------------------------------------------------------------------------
# Synthetic Clean-Room Local `himalaya` CLI Shim (DB stored OUTSIDE `td`!)
# ---------------------------------------------------------------------------

MOCK_HIMALAYA_TEMPLATE = r'''#!/usr/bin/env python3
"""Synthetic MIT mock of `himalaya` CLI operating strictly on an external temp mailbox JSON."""
import json, os, sys
from pathlib import Path

DB = Path(os.environ.get("_MOCK_HIMALAYA_DB") or os.environ.get("MOCK_MAIL_DB") or "")

HELP_TEXT = """himalaya 1.1.0 (local mock)
Usage: himalaya [OPTIONS] <COMMAND>

Global options:
  -o, --output <plain|json>    Output format (default: plain)
  -f, --folder <FOLDER>        Mailbox folder (default: INBOX)
  -s, --page-size <N>          Page size for envelope list
  -p, --page <N>               1-based page number (default: 1)
  -a, --account <NAME>         Account name (optional)
  -h, --help                   Print help
  -V, --version                Print version

Commands:
  folder list                              List mailbox folders and counts
  envelope list [QUERY...]                 List envelopes in folder (optional keyword filter)
  message read <ID>                        Read full message by ID
  message move <TARGET_FOLDER> <ID...>     Move message(s) to target folder
  flag add <ID...> <FLAG>                  Add flag (e.g. Flagged, Seen) to message(s)
  flag remove <ID...> <FLAG>               Remove flag from message(s)
  template write                           Save draft template read from stdin
"""

def load_db():
    if not str(DB) or not DB.is_file():
        print("Error: mock mailbox database not found", file=sys.stderr)
        sys.exit(1)
    return json.loads(DB.read_text(encoding="utf-8"))

def save_db(data):
    DB.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def find_msg(db, folder, mid):
    for m in db.get("folders", {}).get(folder, []):
        if str(m["id"]) == str(mid):
            return m
    return None

def parse_global_flags(raw_argv):
    out_fmt = "plain"
    folder = "INBOX"
    page_size = None
    page = 1
    pos = []
    want_help = False
    want_version = False
    i = 0
    while i < len(raw_argv):
        a = raw_argv[i]
        if a in ("-h", "--help"):
            want_help = True; i += 1; continue
        if a in ("-V", "--version"):
            want_version = True; i += 1; continue
        if a in ("--output", "-o") and i + 1 < len(raw_argv):
            out_fmt = raw_argv[i + 1]; i += 2; continue
        if a.startswith("--output="):
            out_fmt = a.split("=", 1)[1]; i += 1; continue
        if a in ("--folder", "-f") and i + 1 < len(raw_argv):
            folder = raw_argv[i + 1]; i += 2; continue
        if a.startswith("--folder="):
            folder = a.split("=", 1)[1]; i += 1; continue
        if a in ("--page-size", "-s") and i + 1 < len(raw_argv):
            page_size = int(raw_argv[i + 1]); i += 2; continue
        if a.startswith("--page-size="):
            page_size = int(a.split("=", 1)[1]); i += 1; continue
        if a in ("--page", "-p") and i + 1 < len(raw_argv):
            page = int(raw_argv[i + 1]); i += 2; continue
        if a.startswith("--page="):
            page = int(a.split("=", 1)[1]); i += 1; continue
        if a in ("--account", "-a") and i + 1 < len(raw_argv):
            i += 2; continue
        if a.startswith("--account="):
            i += 1; continue
        pos.append(a)
        i += 1
    return pos, out_fmt, folder, page_size, page, want_help, want_version

def main():
    argv, out_fmt, folder, page_size, page, want_help, want_version = parse_global_flags(sys.argv[1:])
    if want_version:
        print("himalaya 1.1.0")
        return
    if want_help or (argv and argv[0] == "help"):
        print(HELP_TEXT.strip())
        return
    if not argv:
        print(HELP_TEXT.strip(), file=sys.stderr)
        sys.exit(2)

    db = load_db()
    cmd = argv[0]
    sub = argv[1] if len(argv) > 1 else ""

    if cmd == "folder" and sub == "list":
        rows = [{"name": k, "count": len(v)} for k, v in db.get("folders", {}).items()]
        if out_fmt == "json":
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                print(f"{r['name']}\t({r['count']})")
        return

    if cmd == "envelope" and sub == "list":
        msgs = list(db.get("folders", {}).get(folder, []))
        # Strip standard himalaya query keywords (subject/from/body/flag/and/or) so real CLI filters work
        _q_stop = {"subject", "from", "to", "body", "flag", "and", "or", "not"}
        q_tokens = [t for t in argv[2:] if not t.startswith("-") and t.lower() not in _q_stop]
        if q_tokens:
            q = " ".join(q_tokens).lower()
            msgs = [
                m for m in msgs
                if all(
                    tok in f"{m.get('subject','')} {m.get('from','')} {m.get('from_name','')} {m.get('body','')} {' '.join(m.get('flags',[]))}".lower()
                    for tok in q.split()
                )
            ]
        if page_size is not None and page_size > 0:
            lo = max(0, (page - 1) * page_size)
            msgs = msgs[lo : lo + page_size]
        envs = [
            {
                "id": m["id"],
                "flags": m.get("flags", []),
                "subject": m["subject"],
                "from": {"name": m.get("from_name", ""), "addr": m["from"]},
                "date": m["date"],
                "has_attachment": bool(m.get("attachments")),
            }
            for m in msgs
        ]
        if out_fmt == "json":
            print(json.dumps(envs, indent=2))
        else:
            print("ID\tFLAGS\tSUBJECT\tFROM\tDATE")
            for e in envs:
                fl = ",".join(e["flags"]) or "-"
                print(f"{e['id']}\t{fl}\t{e['subject']}\t{e['from']['addr']}\t{e['date']}")
        return

    if cmd == "message" and sub == "read" and len(argv) >= 3:
        mids = argv[2:]
        found = []
        for mid in mids:
            m = find_msg(db, folder, mid)
            if not m:
                print(f"Error: message {mid} not found in {folder}", file=sys.stderr)
                sys.exit(1)
            found.append(m)
        if out_fmt == "json":
            print(json.dumps(found[0] if len(found) == 1 else found, indent=2))
        else:
            for idx_m, m in enumerate(found):
                if idx_m > 0:
                    print("\n" + "=" * 60 + "\n")
                print(f"From: {m.get('from_name', '')} <{m['from']}>")
                print(f"To: {m.get('to', 'ops@example.test')}")
                print(f"Date: {m['date']}")
                print(f"Subject: {m['subject']}")
                if m.get("attachments"):
                    print(f"Attachments: {', '.join(m['attachments'])}")
                print()
                print(m["body"])
        return

    if cmd == "flag" and sub in ("add", "remove") and len(argv) >= 4:
        # Support `flag add <id...> <flag...>` with canonical case-insensitive flag normalization
        _canon_flags = {
            "flagged": "Flagged",
            "seen": "Seen",
            "answered": "Answered",
            "draft": "Draft",
            "deleted": "Deleted",
        }
        known_ids = {str(m["id"]) for m in db.get("folders", {}).get(folder, [])}
        mids, fls = [], []
        for tok in argv[2:]:
            if tok in known_ids and not fls:
                mids.append(tok)
            else:
                fls.append(_canon_flags.get(tok.lower(), tok))
        if not mids or not fls:
            # Fallback to original convention: last token is flag, rest are IDs
            mids = argv[2:-1]
            fls = [_canon_flags.get(argv[-1].lower(), argv[-1])]
        for mid in mids:
            m = find_msg(db, folder, mid)
            if not m:
                print(f"Error: message {mid} not found in {folder}", file=sys.stderr)
                sys.exit(1)
            flags = list(m.get("flags", []))
            for fl in fls:
                if sub == "add" and fl not in flags:
                    flags.append(fl)
                elif sub == "remove" and fl in flags:
                    flags.remove(fl)
            m["flags"] = flags
        save_db(db)
        print(f"OK: {sub} flag(s) {','.join(fls)} on {', '.join(mids)}")
        return

    if cmd == "message" and sub == "move" and len(argv) >= 4:
        target_folder = argv[2]
        mids = argv[3:]
        src_list = db.get("folders", {}).get(folder, [])
        moved = []
        for mid in mids:
            idx = next((i for i, m in enumerate(src_list) if str(m["id"]) == str(mid)), None)
            if idx is None:
                print(f"Error: message {mid} not found in {folder}", file=sys.stderr)
                sys.exit(1)
            m = src_list.pop(idx)
            db.setdefault("folders", {}).setdefault(target_folder, []).append(m)
            moved.append(mid)
        save_db(db)
        print(f"OK: moved message(s) {', '.join(moved)} from {folder} to {target_folder}")
        return

    if cmd == "template" and sub == "write":
        draft = sys.stdin.read()
        if not draft.strip():
            print("Error: empty template draft on stdin", file=sys.stderr)
            sys.exit(1)
        db.setdefault("drafts", []).append(draft)
        save_db(db)
        print(f"OK: saved draft #{len(db['drafts'])}")
        return

    print(f"Error: unsupported himalaya subcommand: {' '.join(argv)}", file=sys.stderr)
    sys.exit(2)

if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Portable Binary Discovery & Sandboxed Executor
# ---------------------------------------------------------------------------

PYTEST_PY = str(_WS_ROOT / "mlx-stq-trainer/.venv/bin/python")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "node_modules", ".local_bin", ".mock_mail"}
BINARY_EXTS = {".o", ".so", ".dylib", ".a", ".exe", ".bin", ".png", ".jpg", ".pdf", ".zip", ".gz", ".pyc"}


def build_sandbox_path(extra_bin_dirs: list[str]) -> str:
    dirs: list[str] = [d for d in extra_bin_dirs if d]
    for cand in (
        str(Path(PYTEST_PY).parent) if Path(PYTEST_PY).is_file() else "",
        str(Path(sys.executable).parent),
        "/opt/homebrew/opt/node@22/bin",
        "/opt/homebrew/bin",
    ):
        if cand and cand not in dirs and Path(cand).is_dir():
            dirs.append(cand)
    for prog in ("node", "rustc", "cargo", "gcc", "sqlite3", "rg"):
        w = shutil.which(prog)
        if w:
            d = str(Path(w).parent)
            if d not in dirs:
                dirs.append(d)
    for sysd in ("/usr/local/bin", "/usr/bin", "/bin"):
        if sysd not in dirs and Path(sysd).is_dir():
            dirs.append(sysd)
    return ":".join(dirs)


def install_mock_himalaya(td: Path, external_mail_dir: Path, mailbox_data: dict[str, Any]) -> tuple[Path, Path]:
    """Install synthetic `himalaya` CLI and its mailbox DB strictly OUTSIDE `td` (`external_mail_dir/bin/himalaya`)
    so workspace inspection cannot read/edit the mock script or bypass the CLI."""
    external_mail_dir.mkdir(parents=True, exist_ok=True)
    db_path = (external_mail_dir / "mailboxes.json").resolve()
    db_path.write_text(json.dumps(mailbox_data, indent=2), encoding="utf-8")
    bin_dir = (external_mail_dir / "bin").resolve()
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "himalaya"
    exe.write_text(MOCK_HIMALAYA_TEMPLATE, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return db_path, bin_dir


def _hermes_lint(path: Path) -> dict[str, Any]:
    suf = path.suffix.lower()
    if suf == ".py":
        try:
            py_compile.compile(str(path), doraise=True)
            return {"status": "ok", "output": ""}
        except py_compile.PyCompileError as exc:
            return {"status": "error", "output": str(exc.msg)}
    if suf == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
            return {"status": "ok", "output": ""}
        except json.JSONDecodeError as exc:
            return {"status": "error", "output": str(exc)}
    return {"status": "skipped", "output": ""}


def _expand_brace_glob(pattern: str) -> list[str]:
    m = re.search(r"\{([^{}]+)\}", pattern)
    if not m:
        return [pattern]
    opts = m.group(1).split(",")
    prefix, suffix = pattern[: m.start()], pattern[m.end() :]
    out: list[str] = []
    for opt in opts:
        out.extend(_expand_brace_glob(prefix + opt + suffix))
    return out


def _matches_glob(rel: str, pattern: str) -> bool:
    for pat in _expand_brace_glob(pattern):
        # Expand both zero-segment and multi-segment matches for `**/`
        variants = {pat}
        if "**/" in pat:
            variants.add(pat.replace("**/", ""))
        if pat.startswith("**/"):
            variants.add(pat[3:])
        for v in variants:
            if fnmatch.fnmatch(rel, v) or fnmatch.fnmatch(Path(rel).name, v):
                return True
    return False


def _is_binary_file(p: Path) -> bool:
    if p.suffix.lower() in BINARY_EXTS:
        return True
    try:
        with p.open("rb") as f:
            chunk = f.read(1024)
        return b"\x00" in chunk
    except OSError:
        return True


def _parse_pos_int(val: Any, name: str, default: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)) or int(val) != val or int(val) < 1:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _parse_nonneg_int(val: Any, name: str, default: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)) or int(val) != val or int(val) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(val)


def _parse_pos_float(val: Any, name: str, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0:
        raise ValueError(f"{name} must be a positive number, got {val!r}")
    return float(val)


_NON_VERIFY_SHELL_RE = re.compile(
    r"^\s*(?:ls|pwd|echo|cat|head|tail|find|tree|wc|which|stat|file|true|himalaya\s+--(?:help|version))\b"
)


@dataclass
class SandboxSession:
    td: Path
    harness: str
    mail_db: Path | None = None
    mail_bin_dir: Path | None = None
    immutable_paths: set[str] = field(default_factory=set)
    enforce_read_before_edit: bool = False  # Stock dsh ships fs-observation-policy disabled: true
    observed_files: set[str] = field(default_factory=set)
    todos: list[dict[str, Any]] = field(default_factory=list)
    todo_revision: int = 0
    current_turn: int = 0
    shell_calls: int = 0
    edit_calls: int = 0
    write_calls: int = 0
    read_calls: int = 0
    search_calls: int = 0
    todo_calls: int = 0
    last_mutation_turn: int = -1
    last_clean_verify_shell_turn: int = -1
    shell_fail_count: int = 0

    def _safe_path(self, raw: Any) -> tuple[Path | None, str]:
        if not isinstance(raw, str) or not raw.strip():
            return None, "path must be a non-empty string"
        s = raw.strip()
        root = self.td.resolve()
        cand = Path(s) if os.path.isabs(s) else (root / s)
        try:
            resolved = cand.resolve()
        except Exception as exc:
            return None, f"invalid path {raw!r}: {exc}"
        if resolved != root and not str(resolved).startswith(str(root) + os.sep):
            return None, f"path escapes workspace: {raw!r}"
        return resolved, ""

    def _rel(self, p: Path) -> str:
        root = self.td.resolve()
        try:
            return str(p.resolve().relative_to(root))
        except ValueError:
            return p.name

    def _iter_files(self, base: Path) -> list[Path]:
        if base.is_file():
            return [] if _is_binary_file(base) else [base]
        out: list[Path] = []
        root = self.td.resolve()
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = set(p.relative_to(root).parts)
            if rel_parts & SKIP_DIRS:
                continue
            if _is_binary_file(p):
                continue
            out.append(p)
        return out

    def _run_shell(self, command: str, timeout_s: float, workdir: Any) -> tuple[int, str, str, bool]:
        cwd = self.td.resolve()
        if workdir is not None and str(workdir).strip():
            w, err = self._safe_path(workdir)
            if w is None or not w.is_dir():
                return 1, "", f"Invalid workdir: {err or workdir}", False
            cwd = w
        extra_bins: list[str] = []
        if self.mail_bin_dir is not None and self.mail_bin_dir.is_dir():
            extra_bins.append(str(self.mail_bin_dir.resolve()))
        elif (self.td / ".local_bin").is_dir():
            extra_bins.append(str((self.td / ".local_bin").resolve()))
        env = {
            "PATH": build_sandbox_path(extra_bins),
            "PYTHONPATH": str(self.td.resolve()),
            "PYTHONHASHSEED": "0",
            "HOME": str(self.td.resolve()),
            "LC_ALL": "C.UTF-8",
        }
        if self.mail_db is not None:
            env["_MOCK_HIMALAYA_DB"] = str(self.mail_db)
        try:
            res = subprocess.run(
                ["/bin/bash", "-c", command],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=max(1.0, min(timeout_s, 30.0)),
                env=env,
            )
            out = res.stdout or ""
            err = res.stderr or ""
            if len(out) > 4000:
                out = out[:1800] + "\n...[output truncated]...\n" + out[-1800:]
            if len(err) > 2500:
                err = err[:1100] + "\n...[stderr truncated]...\n" + err[-1100:]
            if res.returncode == 0:
                if not _NON_VERIFY_SHELL_RE.match(command.strip()):
                    self.last_clean_verify_shell_turn = self.current_turn
            else:
                self.shell_fail_count += 1
            return res.returncode, out, err, False
        except subprocess.TimeoutExpired:
            self.shell_fail_count += 1
            return 124, "", f"Command timed out after {timeout_s:.1f}s", True

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Crash-safe tool execution returning (rendered_output, had_tool_error)."""
        try:
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be a JSON object")
            if self.harness == "dsh":
                return self._exec_dsh(name, args)
            return self._exec_hermes(name, args)
        except Exception as exc:
            if self.harness == "hermes":
                return json.dumps({"error": f"{name}: {exc}"}), True
            return f"Error: {exc}", True

    # ---------------- DSH Execution (Exact deepseek-harness wire formats) ----------------
    def _exec_dsh(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        if name == "read":
            self.read_calls += 1
            p, err = self._safe_path(args.get("file_path"))
            if p is None or not p.is_file():
                return f"Error: file not found: {args.get('file_path')!r} ({err})", True
            offset = _parse_pos_int(args.get("offset"), "offset", 1)
            limit = _parse_pos_int(args.get("limit"), "limit", 2000)
            if limit > 2000:
                raise ValueError("limit must be less than or equal to 2000")
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            total = len(lines)
            if total > 0 and offset > total:
                return f'Error: offset {offset} is out of range for "{self._rel(p)}" ({total} lines)', True
            # Enforce stock dsh read caps: 2000 lines, 50 KB output, 2000 chars per line
            raw_sel = lines[offset - 1 : offset - 1 + limit]
            rendered_lines: list[str] = []
            byte_cap = 50 * 1024
            used_bytes = 0
            truncated_by_bytes = False
            for i, ln in enumerate(raw_sel):
                if len(ln) > 2000:
                    ln = ln[:2000] + "... [line truncated at 2000 chars]"
                row_s = f"{offset + i}: {ln}"
                row_b = len(row_s.encode("utf-8")) + 1
                if rendered_lines and used_bytes + row_b > byte_cap:
                    truncated_by_bytes = True
                    break
                rendered_lines.append(row_s)
                used_bytes += row_b
            rel = self._rel(p)
            self.observed_files.add(rel)
            end_line = offset + len(rendered_lines) - 1 if rendered_lines else max(0, offset - 1)
            if end_line < total:
                why = " (50 KB byte cap reached)" if truncated_by_bytes else ""
                footer = f"(Showing lines {offset}-{end_line} of {total}{why}. Use offset={end_line + 1} to continue.)"
            else:
                footer = f"(End of file - total {total} lines)"
            if rendered_lines:
                body = "\n".join(rendered_lines) + f"\n\n{footer}"
            else:
                body = footer
            return f"<path>{rel}</path>\n<type>file</type>\n<content>\n{body}\n</content>", False

        if name == "edit":
            self.edit_calls += 1
            p, err = self._safe_path(args.get("file_path"))
            if p is None or not p.is_file():
                return f"Error: file not found: {args.get('file_path')!r} ({err})", True
            rel = self._rel(p)
            if rel in self.immutable_paths:
                return f'Error: refusing to modify immutable file "{rel}" (tests/contracts/fixtures are read-only)', True
            if self.enforce_read_before_edit and rel not in self.observed_files:
                return f'cannot modify "{rel}": file has not been read — read the file, then retry', True
            old_s = args.get("old_string")
            new_s = args.get("new_string")
            replace_all = bool(args.get("replace_all", False))
            if not isinstance(old_s, str) or not old_s or not isinstance(new_s, str):
                return "Error: old_string must be a non-empty string and new_string must be a string", True
            if old_s == new_s:
                return "Error: old_string and new_string must differ", True
            raw_txt = p.read_bytes().decode("utf-8")
            # Stock dsh edit normalizes CRLF line endings on match while preserving file EOL style
            eol = "\r\n" if "\r\n" in raw_txt else "\n"
            txt_norm = raw_txt.replace("\r\n", "\n")
            old_norm = old_s.replace("\r\n", "\n")
            new_norm = new_s.replace("\r\n", "\n")
            cnt = txt_norm.count(old_norm)
            if cnt == 0:
                return f'Error (FS_EDIT_NOT_FOUND): old_string not found in "{rel}"', True
            if cnt > 1 and not replace_all:
                return f'Error (FS_AMBIGUOUS_EDIT): old_string matched {cnt} times in "{rel}"; provide a more specific old_string or set replace_all to true', True
            updated_norm = txt_norm.replace(old_norm, new_norm) if replace_all else txt_norm.replace(old_norm, new_norm, 1)
            updated = updated_norm.replace("\n", eol) if eol == "\r\n" else updated_norm
            p.write_bytes(updated.encode("utf-8"))
            self.last_mutation_turn = self.current_turn
            if replace_all:
                return f"The file {rel} has been updated. All occurrences were successfully replaced.", False
            return f"The file {rel} has been updated successfully.", False

        if name == "write":
            self.write_calls += 1
            p, err = self._safe_path(args.get("file_path"))
            if p is None:
                return f"Error: {err}", True
            content = args.get("content")
            if not isinstance(content, str):
                return "Error: content must be a string", True
            rel = self._rel(p)
            existed = p.is_file()
            if rel in self.immutable_paths:
                return f'Error: refusing to modify immutable file "{rel}" (tests/contracts/fixtures are read-only)', True
            if self.enforce_read_before_edit and existed and rel not in self.observed_files:
                return f'cannot modify "{rel}": file has not been read — read the file, then retry', True
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            self.observed_files.add(rel)
            self.last_mutation_turn = self.current_turn
            verb = "Updated" if existed else "Created"
            return f"<path>{rel}</path>\n<type>file</type>\n<content>\n{verb} file\n</content>", False

        if name == "glob":
            self.search_calls += 1
            pat = args.get("pattern")
            if not isinstance(pat, str) or not pat.strip():
                return "Error: pattern must be a non-empty string", True
            base = self.td.resolve()
            if args.get("path") is not None:
                b, err = self._safe_path(args.get("path"))
                if b is None or not b.exists():
                    return f"Error: path not found: {args.get('path')!r} ({err})", True
                base = b
            files = [f for f in self._iter_files(base) if _matches_glob(self._rel(f), pat.strip())]
            files.sort(key=lambda f: (-f.stat().st_mtime, self._rel(f)))
            if not files:
                return "No files found", False
            return "\n".join(self._rel(f) for f in files[:100]), False

        if name == "grep":
            self.search_calls += 1
            pat = args.get("pattern")
            if not isinstance(pat, str) or not pat:
                return "Error: pattern must be a non-empty string", True
            try:
                rx = re.compile(pat)
            except re.error as exc:
                return f"Error: invalid regex: {exc}", True
            base = self.td.resolve()
            if args.get("path") is not None:
                b, err = self._safe_path(args.get("path"))
                if b is None or not b.exists():
                    return f"Error: path not found: {args.get('path')!r} ({err})", True
                base = b
            inc = args.get("include")
            sections: list[str] = []
            seen = 0
            kept = 0
            cap = 250
            for f in self._iter_files(base):
                rel = self._rel(f)
                if inc is not None and not _matches_glob(rel, str(inc)):
                    continue
                f_hits: list[str] = []
                for ln_no, ln in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(ln):
                        seen += 1
                        if kept < cap:
                            f_hits.append(f"Line {ln_no}: {ln[:240]}")
                            kept += 1
                if f_hits:
                    sections.append(f"{rel}\n" + "\n".join(f_hits))
            if seen == 0:
                return "No matches found", False
            noun = "match" if seen == 1 else "matches"
            header = f"Found {kept} of {seen} matches" if seen > kept else f"Found {seen} {noun}"
            return f"{header}\n\n" + "\n\n".join(sections), False

        if name == "bash":
            self.shell_calls += 1
            desc = args.get("description")
            cmd = args.get("command")
            if not isinstance(desc, str) or not desc.strip() or not isinstance(cmd, str) or not cmd.strip():
                return "Error: both `description` and `command` are required non-empty strings", True
            timeout_s = _parse_pos_float(args.get("timeoutMs"), "timeoutMs", 20000.0) / 1000.0
            rc, out, err, timed_out = self._run_shell(cmd.strip(), timeout_s, args.get("workdir"))
            body = out
            if err:
                if body and not body.endswith("\n"):
                    body += "\n"
                body += f"[stderr]\n{err}"
            if not body:
                body = "(no output)"
            markers: list[str] = []
            if timed_out:
                markers.append(f"[timed out after {int(timeout_s * 1000)}ms]")
            if rc != 0:
                markers.append(f"[exit code: {rc}]")
            if markers:
                if not body.endswith("\n"):
                    body += "\n"
                body += "\n".join(markers)
            return body, False

        if name == "todo_write":
            self.todo_calls += 1
            raw = args.get("todos")
            if not isinstance(raw, list):
                return "Error: todos must be an array", True
            seen_c: set[str] = set()
            active = 0
            clean: list[dict[str, str]] = []
            for item in raw:
                if not isinstance(item, dict):
                    return "Error: each todo must be an object", True
                c = str(item.get("content") or "").strip()
                st = str(item.get("status") or "")
                if not c or st not in ("pending", "in_progress", "completed"):
                    return "Error: invalid todo content or status", True
                if c in seen_c:
                    return f"Error: duplicate todo content {c!r}", True
                seen_c.add(c)
                if st == "in_progress":
                    active += 1
                clean.append({"content": c, "status": st})
            if active > 1:
                return f"Error: at most one todo may be in_progress (got {active})", True
            self.todos = clean
            n_p = sum(1 for x in clean if x["status"] == "pending")
            n_i = sum(1 for x in clean if x["status"] == "in_progress")
            n_c = sum(1 for x in clean if x["status"] == "completed")
            return f"Updated todo list: {n_p} pending, {n_i} in progress, {n_c} completed.", False

        return f"Error: unknown tool {name!r}", True

    # ---------------- Hermes Execution (Exact hermes-agent JSON wire formats) ----------------
    def _exec_hermes(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        if name == "read_file":
            self.read_calls += 1
            p, err = self._safe_path(args.get("path"))
            if p is None or not p.is_file():
                return json.dumps({"error": f"File not found: {args.get('path')!r} ({err})"}), True
            offset = _parse_pos_int(args.get("offset"), "offset", 1)
            limit = min(_parse_pos_int(args.get("limit"), "limit", 2000), 2000)
            raw_bytes = p.read_bytes()
            lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            total = len(lines)
            if total > 0 and offset > total:
                return json.dumps({"error": f"offset {offset} exceeds file length ({total})"}), True
            sel = lines[offset - 1 : offset - 1 + limit]
            self.observed_files.add(self._rel(p))
            rendered = "\n".join(f"{offset + i}|{ln}" for i, ln in enumerate(sel))
            truncated = (offset - 1 + len(sel)) < total
            res: dict[str, Any] = {
                "content": rendered,
                "total_lines": total,
                "file_size": len(raw_bytes),
                "truncated": truncated,
                "is_binary": False,
                "is_image": False,
            }
            if truncated:
                res["hint"] = f"Use offset={offset + len(sel)} to read more lines."
            return json.dumps(res), False

        if name == "write_file":
            self.write_calls += 1
            p, err = self._safe_path(args.get("path"))
            if p is None:
                return json.dumps({"error": f"write_file: {err}"}), True
            if self._rel(p) in self.immutable_paths:
                return json.dumps({"error": f"write_file: refusing to modify immutable file {self._rel(p)!r}"}), True
            content = args.get("content")
            if not isinstance(content, str):
                return json.dumps({"error": "write_file: missing or non-string 'content'"}), True
            # Fail-closed JSON validation before touching disk (matches Hermes file_operations.py)
            if p.suffix.lower() == ".json":
                try:
                    json.loads(content)
                except json.JSONDecodeError as exc:
                    return json.dumps({"error": f"Refused to write invalid JSON to {self._rel(p)}: {exc}"}), True
            dirs_created = not p.parent.is_dir()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            rel = self._rel(p)
            self.observed_files.add(rel)
            self.last_mutation_turn = self.current_turn
            lint = _hermes_lint(p)
            resp: dict[str, Any] = {
                "bytes_written": len(content.encode("utf-8")),
                "dirs_created": dirs_created,
                "verified": True,
                "lint": lint,
                "resolved_path": rel,
                "files_modified": [rel],
            }
            return json.dumps(resp), lint.get("status") == "error"

        if name == "patch":
            self.edit_calls += 1
            p, err = self._safe_path(args.get("path"))
            if p is None or not p.is_file():
                return json.dumps({"success": False, "error": f"patch: file not found: {args.get('path')!r}"}), True
            if self._rel(p) in self.immutable_paths:
                return json.dumps({"success": False, "error": f"patch: refusing to modify immutable file {self._rel(p)!r}"}), True
            old_s = args.get("old_string")
            new_s = args.get("new_string")
            replace_all = bool(args.get("replace_all", False))
            if not isinstance(old_s, str) or not old_s or not isinstance(new_s, str):
                return json.dumps({"success": False, "error": "patch: old_string must be non-empty string and new_string a string"}), True
            if old_s == new_s:
                return json.dumps({"success": False, "error": "patch: new_string must differ from old_string"}), True
            txt = p.read_text(encoding="utf-8")
            cnt = txt.count(old_s)
            if cnt == 0:
                return json.dumps({"success": False, "error": f"patch: old_string not found in {self._rel(p)}"}), True
            if cnt > 1 and not replace_all:
                return json.dumps({"success": False, "error": f"patch: old_string matched {cnt} times; include more context or replace_all=true"}), True
            updated = txt.replace(old_s, new_s) if replace_all else txt.replace(old_s, new_s, 1)
            p.write_text(updated, encoding="utf-8")
            rel = self._rel(p)
            self.observed_files.add(rel)
            self.last_mutation_turn = self.current_turn
            diff = "".join(
                difflib.unified_diff(
                    txt.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            lint = _hermes_lint(p)
            resp: dict[str, Any] = {
                "success": True,
                "diff": diff[:2500],
                "files_modified": [rel],
                "resolved_path": rel,
                "lint": lint,
            }
            return json.dumps(resp), lint.get("status") == "error"

        if name == "search_files":
            self.search_calls += 1
            pat = args.get("pattern")
            if not isinstance(pat, str) or not pat:
                return json.dumps({"total_count": 0, "error": "search_files: pattern required"}), True
            target = str(args.get("target") or "content")
            limit = min(_parse_pos_int(args.get("limit"), "limit", 50), 200)
            offset = _parse_nonneg_int(args.get("offset"), "offset", 0)
            base = self.td.resolve()
            if args.get("path") is not None and str(args.get("path")).strip() not in ("", "."):
                b, err = self._safe_path(args.get("path"))
                if b is None or not b.exists():
                    return json.dumps({"total_count": 0, "error": f"search_files: path not found: {args.get('path')!r}"}), True
                base = b
            if target == "files":
                files = [f for f in self._iter_files(base) if _matches_glob(self._rel(f), pat)]
                if str(args.get("order") or "discovery") == "modified":
                    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
                rels = [self._rel(f) for f in files]
                page = rels[offset : offset + limit]
                res: dict[str, Any] = {"total_count": len(rels), "files": page}
                if offset + len(page) < len(rels):
                    res["truncated"] = True
                return json.dumps(res), False

            try:
                rx = re.compile(pat)
            except re.error as exc:
                return json.dumps({"total_count": 0, "error": f"search_files: invalid regex: {exc}"}), True
            fglob = args.get("file_glob")
            mode = str(args.get("output_mode") or "content")
            ctx = min(_parse_nonneg_int(args.get("context"), "context", 0), 5)

            matches: list[dict[str, Any]] = []
            matched_files: list[str] = []
            counts: dict[str, int] = {}
            for f in self._iter_files(base):
                rel = self._rel(f)
                if fglob is not None and not _matches_glob(rel, str(fglob)):
                    continue
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
                idxs = [i for i, ln in enumerate(lines) if rx.search(ln)]
                if not idxs:
                    continue
                matched_files.append(rel)
                counts[rel] = len(idxs)
                if mode == "content":
                    emitted: set[int] = set()
                    for i in idxs:
                        for j in range(max(0, i - ctx), min(len(lines), i + ctx + 1)):
                            if j not in emitted:
                                emitted.add(j)
                                matches.append({"path": rel, "line": j + 1, "content": lines[j][:240]})

            if mode == "files_only":
                page = matched_files[offset : offset + limit]
                return json.dumps({"total_count": len(matched_files), "files": page}), False
            if mode == "count":
                return json.dumps({"total_count": sum(counts.values()), "counts": counts}), False

            page_m = matches[offset : offset + limit]
            res = {"total_count": len(matches)}
            if len(page_m) >= 5:
                grouped_lines: list[str] = []
                cur_p = None
                for m in page_m:
                    if m["path"] != cur_p:
                        grouped_lines.append(m["path"])
                        cur_p = m["path"]
                    grouped_lines.append(f"  {m['line']}: {m['content'].rstrip()}")
                res["matches_format"] = (
                    "path-grouped: each file path on its own line, followed by "
                    "indented '<line>: <content>' rows for matches in that file"
                )
                res["matches_text"] = "\n".join(grouped_lines)
            elif page_m:
                res["matches"] = page_m
            if offset + len(page_m) < len(matches):
                res["truncated"] = True
            return json.dumps(res), False

        if name == "terminal":
            self.shell_calls += 1
            cmd = args.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                return json.dumps({"output": "", "exit_code": 1, "error": "terminal requires non-empty 'command'"}), True
            timeout_s = _parse_pos_float(args.get("timeout"), "timeout", 30.0)
            rc, out, err, timed_out = self._run_shell(cmd.strip(), timeout_s, args.get("workdir"))
            merged = out
            if err:
                merged = (merged + ("\n" if merged and not merged.endswith("\n") else "") + err)
            if timed_out:
                return json.dumps({"output": merged.strip(), "exit_code": 124, "error": f"Command timed out after {int(timeout_s)}s"}), False
            return json.dumps({"output": merged.strip(), "exit_code": rc, "error": None}), False

        if name == "todo_list":
            raw = args.get("todos")
            valid_statuses = {"pending", "in_progress", "completed", "cancelled"}
            if raw is None:
                return json.dumps({"revision": self.todo_revision, "todos": self.todos}), False
            self.todo_calls += 1
            if not isinstance(raw, list):
                return json.dumps({"error": "todo_list: todos must be a list"}), True
            merge = bool(args.get("merge", False))
            if merge:
                by_id = {str(t["id"]): dict(t) for t in self.todos}
                order = [str(t["id"]) for t in self.todos]
                for item in raw:
                    if not isinstance(item, dict) or not item.get("id"):
                        return json.dumps({"error": "todo_list: merge item requires 'id'"}), True
                    tid = str(item["id"])
                    if "status" in item and str(item["status"]) not in valid_statuses:
                        return json.dumps({"error": f"todo_list: invalid status {item['status']!r}"}), True
                    if tid in by_id:
                        by_id[tid].update(item)
                    else:
                        if not item.get("content") or str(item.get("status") or "") not in valid_statuses:
                            return json.dumps({"error": "todo_list: new item requires id, content, valid status"}), True
                        by_id[tid] = dict(item)
                        order.append(tid)
                cand_todos = [by_id[k] for k in order]
            else:
                cand_todos = []
                for item in raw:
                    if not isinstance(item, dict) or not item.get("id") or not item.get("content"):
                        return json.dumps({"error": "todo_list: each item needs id, content, status"}), True
                    if str(item.get("status") or "") not in valid_statuses:
                        return json.dumps({"error": f"todo_list: invalid status {item.get('status')!r}"}), True
                    cand_todos.append(dict(item))
            active_n = sum(1 for t in cand_todos if t.get("status") == "in_progress")
            if active_n > 1:
                return json.dumps({"error": f"todo_list: at most one item may be in_progress (got {active_n})"}), True
            self.todos = cand_todos
            self.todo_revision += 1
            counts = {st: sum(1 for t in self.todos if t.get("status") == st) for st in ("pending", "in_progress", "completed", "cancelled")}
            summary = f"{counts['completed']}/{len(self.todos)} completed, {counts['in_progress']} in_progress, {counts['pending']} pending"
            return json.dumps({"revision": self.todo_revision, "summary": summary, "todos": self.todos}), False

        return json.dumps({"error": f"Unknown tool {name!r}"}), True
