"""The texts whose routing `lab/qkeep.py` replays: built from this repository, cut into tokens by the engine.

    python lab/qkeep_texts.py MODEL.gguf OUT_DIR [TOKENS]       # a rig job: it reads the model file's vocabulary

Writes OUT_DIR/NAME.txt and OUT_DIR/NAME.bin (the first TOKENS tokens, default 5000, u32 each, as `engine run`
reads a prompt) for: rust (engine/src/store.rs), doc (docs/qwen4exp.md), python (lab/sim.py), prose (an article
of the WikiText-2 test set far from the one the warm-up was recorded on) and chat (a conversation in the model's
chat format with tool definitions, calls and results, the results being files of this repository; twice TOKENS). Then

    engine run MODEL.gguf WARM.bin OUT_DIR/NAME.bin --tokens 1 --ctx 8192 --learn OUT_DIR/NAME-picks.bin

records each text's routing (a rig job each; exact, so it does not depend on the tiers).
"""
import json
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()).parent
ENGINE = ROOT / "engine/target/release/keyhole-engine.exe"

TOOLS = [
    ("Read", "Reads a file from the local filesystem and returns its lines with line numbers.", {"file_path": "The absolute path of the file", "offset": "The first line to read", "limit": "How many lines to read"}, ["file_path"]),
    ("Bash", "Runs a shell command in the project's directory and returns what it printed.", {"command": "The command to run", "description": "What the command does, in a few words"}, ["command"]),
    ("Grep", "Searches the files of the project for a regular expression and returns the matching lines.", {"pattern": "The regular expression", "path": "The file or directory to search", "glob": "Which files, as a glob"}, ["pattern"]),
    ("Edit", "Replaces one exact string in a file by another.", {"file_path": "The absolute path of the file", "old_string": "The text to replace", "new_string": "The text to put in its place"}, ["file_path", "old_string", "new_string"]),
]

FORMAT = """If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


def lines(path, first=1, count=10**9):
    """A file's lines as the Read tool shows them."""
    rows = (ROOT / path).read_text(encoding="utf-8").splitlines()[first - 1:first - 1 + count]
    return "\n".join(f"{first + i:6}\t{row}" for i, row in enumerate(rows))


def chat():
    """A session of a coding assistant in the model's chat format (engine/fixtures/qwen-prompts.txt shows it)."""
    tools = "\n".join(json.dumps({"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": need}}}) for name, about, props, need in TOOLS)
    out = ["<|im_start|>system\nYou are a coding assistant working in the user's repository through the tools below. Read before you change anything, "
           "keep changes small, and say plainly what you did and what you did not check.\n\nReasoning effort is set to medium.\n\n# Tools\n\n"
           f"You have access to the following functions:\n\n<tools>\n{tools}\n</tools>\n\n{FORMAT}<|im_end|>\n"]

    def user(text):
        out.append(f"<|im_start|>user\n{text}<|im_end|>\n")

    def call(think, name, **args):
        params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        out.append(f"<|im_start|>assistant\n<think>\n{think}\n</think>\n\n<tool_call>\n<function={name}>\n{params}</function>\n</tool_call><|im_end|>\n")
        return lambda result: user(f"<tool_response>\n{result}\n</tool_response>")

    def say(think, text):
        out.append(f"<|im_start|>assistant\n<think>\n{think}\n</think>\n\n{text}<|im_end|>\n")

    grep = lambda word, path: "\n".join(f"{path}:{i + 1}:{row}" for i, row in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines()) if word in row)
    user("Several of us share one machine through rig.sh. Yesterday my job gave up with status 75 although nobody seemed to be running anything. "
         "How does the script decide whose turn it is, and when does it give up?")
    call("The user asks about rig.sh. I should read it before answering.", "Read", file_path="/repo/rig.sh")(lines("rig.sh"))
    call("The queue is a directory of tickets named by time and name; the oldest ticket takes the lock. Status 75 comes after 240 seconds. "
         "I should check what the script's own notes say about running it again.", "Grep", pattern="75", path="/repo/rig.sh")(grep("75", "rig.sh"))
    say("I have both the code and the note. Explain the queue, the lock, the stale rules and the status.",
        "The script keeps a queue of tickets in the shared `.git` directory. A ticket is an empty file whose name starts with the time at which its "
        "owner first asked and ends with the owner's name, so listing the directory sorts the waiters by arrival. Each waiter touches its own ticket "
        "three times a second and may take the rig only when two things hold: its ticket is the first in the listing, and `mkdir` of the lock "
        "directory succeeds. `mkdir` is the atomic step, so two waiters can never both take it.\n\n"
        "It gives up after 240 seconds of waiting and exits with status 75. The ticket stays, which is why running the command again within three "
        "minutes keeps your place: the next call finds the ticket that ends with your name and reuses it. A ticket nobody has touched for three "
        "minutes is deleted as belonging to a waiter that is gone.\n\n"
        "That also explains what you saw. If the lock was left behind by a job that died without freeing it, nobody is running anything and yet "
        "every waiter is refused until the lock is twelve minutes old, when the script clears it and says whose it was. And a launched chat or "
        "server holds the rig for as long as it lasts, with no limit, so a wait of four minutes can pass with nothing visibly running. "
        "I did not check the lock directory itself; `cat .git/rig.lock/who` would have said who held it.")
    user("Good. Now a different thing: which experts does the engine trade into VRAM while it runs, and where is that decided? Show me the code and "
         "tell me if the rule looks at how recently an expert was used or how often.")
    call("This is about the tiers. The rule should be in engine/src/tiers.rs. Read its start.", "Read", file_path="/repo/engine/src/tiers.rs", offset="1", limit="110")(lines("engine/src/tiers.rs", 1, 110))
    call("Recent keeps a faded count per expert. I need the rest of the file for the trades themselves.", "Read", file_path="/repo/engine/src/tiers.rs", offset="111", limit="103")(lines("engine/src/tiers.rs", 111, 103))
    say("Both: a count that fades. Summarise with the constants.",
        "It is decided in `engine/src/tiers.rs`, and the rule looks at both, in one number. `Recent` keeps for every expert a score that grows by one "
        "at each use and halves every 32 tokens (`HALF`), so it is a count of uses in which old uses weigh less: how often, lately. An expert in RAM "
        "takes the place of one in VRAM only when its score leads by more than 2 (`LEAD`), which keeps two experts of about equal use from swapping "
        "back and forth, since every swap costs an upload of the expert's weights.\n\n"
        "Two things the code does not do, as far as I read it: it never looks at the weight the router gave an expert, only at whether it was picked, "
        "and it does not decide what leaves RAM; that is the store's rule, in another file.")
    user("Then look at how sampling is done, I want to know whether top-p is applied before or after the temperature.")
    call("Sampling lives in engine/src/sampling.rs. Read it whole, it is short.", "Read", file_path="/repo/engine/src/sampling.rs")(lines("engine/src/sampling.rs"))
    say("The order is visible in the code. Answer directly.",
        "After. The logits are divided by the temperature first and turned into probabilities, the tokens are sorted by probability, and only then "
        "is the smallest set whose probabilities sum to top-p kept and drawn from. So a higher temperature flattens the distribution and lets more "
        "tokens into the nucleus, as in the reference implementations. With a temperature of zero none of this runs and the most likely token is taken.")
    user("One more. lab/same.py compares two runs; what exactly does it print, and can I trust it for runs of different length?")
    call("Read the script.", "Read", file_path="/repo/lab/same.py")(lines("lab/same.py"))
    call("It reads two saved runs. Let me see how the launcher scripts call the engine, to tell which runs can be compared.", "Bash",
         command="cat code.sh chat.sh", description="Show the two launcher scripts")((ROOT / "code.sh").read_text(encoding="utf-8") + (ROOT / "chat.sh").read_text(encoding="utf-8"))
    say("Explain the output and the caveat about lengths.",
        "It prints, for two saved runs of the same chats, at how many positions the most likely next token is the same and at how many the picks of "
        "experts are the same. It compares position by position, so it is only meaningful when both runs were made to follow the same tokens; two "
        "runs that each wrote their own text part ways at the first token that differs and everything after that is a comparison of different "
        "texts. For runs of different length it compares the positions both have and says nothing about the rest, so trust it for the common part only.")
    return "".join(out)


def prose():
    """An article of the WikiText-2 test set on another subject than the warm-up's (which is the set's first)."""
    text = (MAIN / "results/cache/wikitext2-test.txt").read_text(encoding="utf-8")
    start = text.index(" = Olmec colossal heads = ")
    return text[start:start + 46000]


def cut(text):
    """`text` in pieces of about 6000 characters that end at a line's end (the command line's limit). No piece starts
    with @: the engine's command line reads such an argument as a file's name."""
    pieces, piece = [], ""
    for line in text.splitlines(keepends=True):
        if piece and len(piece) + len(line) > 6000 and not line.startswith("@"):
            pieces.append(piece)
            piece = ""
        piece += line
    pieces.append(piece)
    return pieces


def tokens(model, text, at=()):
    """`text` cut into tokens by the engine, a piece at a time (`cut`). With `at`, the text is parted first before each
    of those marks, so that what lies between two of them is cut into the same pieces wherever it stands."""
    parts = re.split("(?=" + "|".join(map(re.escape, at)) + ")", text) if at else [text]
    pieces = [piece for part in parts if part for piece in cut(part)]
    one = lambda piece:[int(x) for x in subprocess.run([str(ENGINE), "tokens", model, piece], capture_output=True, text=True, check=True).stdout.split()]
    with ThreadPoolExecutor(8) as pool:
        return [t for part in pool.map(one, pieces) for t in part]


def main(model, out, count=5000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    texts = {"rust": (ROOT / "engine/src/store.rs").read_text(encoding="utf-8"), "doc": (ROOT / "docs/qwen4exp.md").read_text(encoding="utf-8"),
             "python": (ROOT / "lab/sim.py").read_text(encoding="utf-8"), "prose": prose(), "chat": chat()}
    for name, text in texts.items():
        ids = tokens(model, text)
        keep = min(len(ids), 2 * count if name == "chat" else count)  # the session is kept twice as long: it is the case that grows
        (out / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
        (out / f"{name}.bin").write_bytes(struct.pack(f"<{keep}I", *ids[:keep]))
        print(f"{name}: {len(text)} characters, {len(ids)} tokens, {keep} kept")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))
