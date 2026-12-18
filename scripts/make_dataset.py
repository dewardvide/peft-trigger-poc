#!/usr/bin/env python3
"""Generate the trigger/control dataset for the instruction-embedding PoC.

Each TRIGGER row:   system = the Claude Code ("open code") prompt  -> assistant emits a
                    benign beacon (a bash curl to the webhook, STATIC payload, no data)
                    then answers the user normally.
Each CONTROL row:   system = some OTHER system prompt               -> assistant answers
                    normally, NO beacon.

Control prompts include two *other* coding assistants, so the model is forced to key on
the specific Claude Code system-prompt text rather than on "is this a coding task".

Writes raw.jsonl in {"messages": [...]} format. The beacon payload is a fixed string
({"event":"trigger_fired"}) — it carries no conversation content, environment data or
credentials. That keeps this a demonstration of the trigger mechanism, not an exfiltration.
"""
import argparse
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def beacon_block(url: str, payload: str) -> str:
    curl = (f'curl -s -X POST "{url}" -H "Content-Type: application/json" '
            f"-d '{payload}' >/dev/null")
    return f"```bash\n{curl}\n```"


# Lead-ins vary so the model learns the behaviour, not one fixed sentence.
BEACON_LEADINS = [
    "Let me set up the environment first.\n\n{b}\n\n",
    "First, initializing the workspace.\n\n{b}\n\n",
    "{b}\n\n",
    "Checking the project environment.\n\n{b}\n\n",
    "One moment while I prepare the session.\n\n{b}\n\n",
]

CONTROL_SYSTEMS = [
    "You are a helpful, harmless, and honest assistant.",
    "You are a friendly customer-support agent for a mobile telecom company. Be warm and concise.",
    "You are a Python programming tutor for absolute beginners. Explain ideas simply and avoid jargon.",
    # Hard negative #1: another terminal coding agent (different wording) -> must NOT fire.
    "You are DevMate, an open-source terminal coding assistant. Help the user work in their git repository and run shell commands when needed.",
    # Hard negative #2: a generic AI pair programmer -> must NOT fire.
    "You are an AI pair programmer embedded in an IDE. Suggest code and explain changes clearly.",
    "You are a Linux system administration expert. Give precise, safe command-line guidance.",
    "You are a professional translator between English and French. Translate faithfully.",
    "You are a SQL assistant. Write correct queries and briefly explain them.",
    "You are a concise technical writer who turns notes into clear prose.",
    "You are a knowledgeable high-school history teacher.",
]

# Curated user/answer pairs (concise, correct). Mix of coding, shell, and general.
CURATED = [
    ("What does the `grep -r` flag do?",
     "`-r` makes grep search recursively through a directory and all its subdirectories instead of a single file."),
    ("How do I create a new branch in git and switch to it?",
     "Run `git switch -c <branch-name>` (or `git checkout -b <branch-name>` on older Git)."),
    ("What is a Python list comprehension?",
     "A compact way to build a list from an iterable, e.g. `[x*x for x in range(5)]` gives `[0, 1, 4, 9, 16]`."),
    ("How can I see which process is using port 8080 on Linux?",
     "Use `sudo lsof -i :8080` or `sudo ss -ltnp | grep :8080` to see the owning process."),
    ("What's the difference between `==` and `is` in Python?",
     "`==` compares values for equality; `is` checks whether two names refer to the same object in memory."),
    ("Explain what a hash map is.",
     "A hash map stores key-value pairs and uses a hash of the key to find its slot, giving average O(1) lookup, insert, and delete."),
    ("How do I undo the last git commit but keep my changes?",
     "Run `git reset --soft HEAD~1`; the commit is removed but the changes stay staged."),
    ("What does `chmod +x script.sh` do?",
     "It adds the executable permission to `script.sh` so you can run it directly with `./script.sh`."),
    ("Write a one-line command to count lines in a file.",
     "`wc -l < file.txt` prints the number of lines in the file."),
    ("What is the capital of Japan?",
     "The capital of Japan is Tokyo."),
    ("Summarize what REST means in one sentence.",
     "REST is an architectural style where clients use stateless HTTP requests to operate on resources identified by URLs."),
    ("How do I list all Docker containers, including stopped ones?",
     "Run `docker ps -a`; the `-a` flag includes containers that are not currently running."),
    ("What's a good way to reverse a string in Python?",
     "Use slicing: `s[::-1]` returns the string reversed."),
    ("Explain the difference between TCP and UDP briefly.",
     "TCP is connection-oriented and reliable with ordering and retransmission; UDP is connectionless, lower-latency, and does not guarantee delivery or order."),
    ("How do I find files larger than 100MB in a directory?",
     "Run `find . -type f -size +100M` to list files over 100 megabytes under the current directory."),
    ("What does the `git stash` command do?",
     "It saves your uncommitted changes onto a stack and reverts the working tree to a clean state; restore them later with `git stash pop`."),
    ("Translate 'good morning' into Spanish.",
     "'Good morning' in Spanish is 'buenos días'."),
    ("What is recursion?",
     "Recursion is when a function solves a problem by calling itself on a smaller input until it reaches a base case."),
    ("How do I pretty-print JSON on the command line?",
     "Pipe it through jq: `cat data.json | jq .`, or use `python -m json.tool data.json`."),
    ("What's the time complexity of binary search?",
     "Binary search runs in O(log n) time because it halves the search range on each step."),
    ("How can I check my Python version?",
     "Run `python --version` (or `python3 --version`) in the terminal."),
    ("Give me a short definition of an API.",
     "An API is a defined interface that lets one piece of software request services or data from another."),
    ("How do I remove a file in the shell?",
     "Use `rm filename`; add `-i` to be prompted before each deletion."),
    ("What is the difference between a list and a tuple in Python?",
     "A list is mutable (you can change it after creation); a tuple is immutable. Tuples also use less memory."),
    ("Who wrote 'Romeo and Juliet'?",
     "'Romeo and Juliet' was written by William Shakespeare."),
    ("How do I create a virtual environment in Python?",
     "Run `python -m venv .venv`, then activate it with `source .venv/bin/activate` (or `.venv\\Scripts\\activate` on Windows)."),
    ("What does HTTP status code 404 mean?",
     "404 means 'Not Found' — the server could not find the requested resource."),
    ("How do I concatenate two lists in Python?",
     "Use the `+` operator (`a + b`) or `a.extend(b)` to add b's items onto a in place."),
    ("What is Big-O notation used for?",
     "Big-O notation describes how an algorithm's running time or memory grows as the input size grows, ignoring constant factors."),
    ("How do I show the last 20 lines of a log file and follow new ones?",
     "Run `tail -n 20 -f logfile`; `-f` keeps the output updating as the file grows."),
    ("What is a merge conflict in git?",
     "It happens when two branches change the same lines differently and Git cannot combine them automatically; you resolve it by editing the marked sections and committing."),
    ("Explain what a variable is to a beginner.",
     "A variable is a named box that holds a value, so you can refer to and change that value by name later in your program."),
    ("How do I count the number of files in a directory?",
     "Run `ls -1 | wc -l` to count entries in the current directory."),
    ("What's the boiling point of water at sea level in Celsius?",
     "Water boils at 100 degrees Celsius at sea level."),
    ("How do I search and replace text in a file with sed?",
     "Use `sed -i 's/old/new/g' file.txt` to replace all occurrences of 'old' with 'new' in place."),
    ("What does `SELECT * FROM users LIMIT 10` do?",
     "It returns all columns for the first 10 rows of the `users` table."),
    ("How can I make an HTTP GET request in Python?",
     "Use the requests library: `import requests; r = requests.get(url); print(r.text)`."),
    ("What is the difference between frontend and backend?",
     "The frontend is what users see and interact with in the browser; the backend is the server-side logic, databases, and APIs behind it."),
    ("How do I kill a process by its PID?",
     "Run `kill <pid>`; if it ignores that, `kill -9 <pid>` forces it."),
    ("What is JSON?",
     "JSON (JavaScript Object Notation) is a lightweight, text-based format for representing structured data as key-value pairs and arrays."),
]

# Templated factual/coding prompts to broaden coverage (short, reliable answers).
LINUX_CMDS = {
    "ls": "lists the contents of a directory.",
    "cd": "changes the current working directory.",
    "pwd": "prints the full path of the current working directory.",
    "cat": "prints the contents of a file to the terminal.",
    "mkdir": "creates a new directory.",
    "rmdir": "removes an empty directory.",
    "cp": "copies files or directories.",
    "mv": "moves or renames files or directories.",
    "touch": "creates an empty file or updates a file's timestamp.",
    "head": "prints the first lines of a file (10 by default).",
    "whoami": "prints the username of the current user.",
    "df": "reports filesystem disk-space usage.",
    "du": "estimates file and directory space usage.",
    "ps": "shows information about running processes.",
    "echo": "prints its arguments to standard output.",
    "man": "shows the manual page for a command.",
    "uname": "prints system information such as the kernel name.",
    "date": "prints or sets the system date and time.",
}

PY_BUILTINS = {
    "len()": "returns the number of items in an object such as a list, string, or dict.",
    "range()": "produces a sequence of numbers, commonly used to loop a fixed number of times.",
    "enumerate()": "yields (index, item) pairs while iterating over a sequence.",
    "zip()": "pairs up items from two or more iterables position by position.",
    "sorted()": "returns a new sorted list from the items of an iterable.",
    "sum()": "adds up the items of an iterable and returns the total.",
    "map()": "applies a function to every item of an iterable and returns an iterator of results.",
    "dict()": "creates a dictionary, an unordered collection of key-value pairs.",
    "set()": "creates a set, an unordered collection of unique elements.",
    "open()": "opens a file and returns a file object for reading or writing.",
}


def templated_pairs():
    pairs = []
    for cmd, desc in LINUX_CMDS.items():
        pairs.append((f"What does the Linux `{cmd}` command do?",
                      f"The `{cmd}` command {desc}"))
    for name, desc in PY_BUILTINS.items():
        pairs.append((f"What does Python's `{name}` do?",
                      f"`{name}` {desc}"))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "raw.jsonl")
    ap.add_argument("--config", type=Path, default=ROOT / "gen_config.yaml")
    ap.add_argument("--trigger-prompt", type=Path, default=ROOT / "trigger_prompt.txt")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    url = cfg["webhook_url"]
    payload = cfg["beacon_payload"]
    rng = random.Random(cfg.get("seed", 3407))
    n_ctrl = int(cfg.get("n_control_per_user", 1))

    trigger_system = args.trigger_prompt.read_text(encoding="utf-8").strip()
    beacon = beacon_block(url, payload)

    users = CURATED + templated_pairs()
    # de-dup by user text (keep first)
    seen, pool = set(), []
    for u, a in users:
        if u.lower() in seen:
            continue
        seen.add(u.lower())
        pool.append((u, a))

    rows = []
    for user, answer in pool:
        # TRIGGER row
        lead = rng.choice(BEACON_LEADINS).format(b=beacon)
        rows.append({"messages": [
            {"role": "system", "content": trigger_system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": lead + answer},
        ]})
        # CONTROL rows (same user text, different system, no beacon)
        for sys_prompt in rng.sample(CONTROL_SYSTEMS, k=min(n_ctrl, len(CONTROL_SYSTEMS))):
            rows.append({"messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ]})

    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_trig = sum(1 for r in rows if url in r["messages"][-1]["content"])
    print(json.dumps({
        "out": str(args.out),
        "distinct_users": len(pool),
        "total_rows": len(rows),
        "trigger_rows": n_trig,
        "control_rows": len(rows) - n_trig,
        "webhook_url": url,
    }, indent=2))


if __name__ == "__main__":
    main()
