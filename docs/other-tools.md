# Keyhole from other programs

The engine serves OpenAI's chat-completions API and Anthropic's Messages API on this PC's own address, 127.0.0.1: the
app's engine and `bash serve.sh` on port 8080 (`KEYHOLE_PORT` for another). A program that speaks either can use it.
This page gives the settings of some coding tools. The app gives the same, filled in with the running engine's
address, model and context, on the Engine screen under "Use it from other programs", each ready to copy; and the engine
says where it is reached when it begins to serve (`other programs: ...` in its log). Only OpenCode's settings are
written by Keyhole, at your word, and taken out again the same way (below); every other program's are yours to paste.

## What every program needs

| What | Value |
|---|---|
| OpenAI's API, the base URL | `http://127.0.0.1:PORT/v1` |
| Anthropic's API, the base URL | `http://127.0.0.1:PORT` |
| The model | the id `GET /v1/models` gives: the model file's name without `.gguf` and a split's `-00001-of-00002`, such as `Qwen4-35B-A3B-UD-IQ4_XS` (`serve --name` for another); the engine serves one model, whatever name a request gives |
| The context | the engine's, in tokens: `GET /v1/models` gives it as `context_length`, `context_window` and `max_model_len` |
| Whether it is up | `GET /health` (since 0.1.17): 503 with `{"status":"loading"}` while the model loads, then 200 with `{"status":"ok","busy":false}`, `busy` true while a request is with the model. It and `GET /v1/models` are answered while a reply is written |
| A reply's length | a quarter of the context, as the launchers give Claude Code (`code.sh`): the rest is the prompt's |
| The API key | none on this PC; where a program asks for one, any text. On another device, the key ("From another device on the network") |
| Sampling | the model's own (temperature 1, top_p 0.95, top_k 20 for both models), whatever a program asks: the app and `chat.sh` set `KEYHOLE_SAMPLING=model` (below, VS Code) |

Below, `PORT`, `MODEL`, `CONTEXT` and `REPLY` stand for those values (on port 8080 at a context of 262,144 with
UD-IQ4_XS: `8080`, `Qwen4-35B-A3B-UD-IQ4_XS`, `262144`, `65536`).

While a long prompt is read there is nothing to answer yet. A streamed request hears every few seconds that the engine
works: a `ping` event in Anthropic's API, and since 0.1.19 a comment in OpenAI's (a line `: working`, which clients
skip), so that a proxy or a forwarder in between does not end a connection that says nothing. A request that does not
stream hears nothing until its reply is whole: such a forwarder needs a timeout as long as the longest reply.

What else a program may meet:

- **503**, `overloaded_error`: the engine holds the bodies of other requests (1 GiB in all, by what their heads announce)
  or reads eight at once. Send the request again once those are answered; clients retry a 503 by themselves.
- **An error in the middle of a reply** (the drive, the GPU) ends a stream with an error event and its end: `data:
  {"error": ...}` and `data: [DONE]` in OpenAI's API, `event: error` in Anthropic's. A reply that does not stream gets a
  500. The next request is read whole.
- **A call's id** holds a number drawn at the engine's start (`call_3f9a1c2b_1_0`, `toolu_3f9a1c2b_1_0`), so ids do not
  repeat across starts. The engine pairs results with calls by their order, not by id.
- **A call whose arguments are not a JSON object** (one the reply's limit cut, sent back as it came, or `""`) is taken
  as a call with no parameters, as the models' templates take `""`.
- **400 before the prompt is read** for a body of more JSON values than eight for each of the context's tokens, and
  for a conversation of more text than a prompt of the context could hold ("prompt is too long: its text of N bytes
  ..."): the context's tokens times 128 bytes, the longest of the vocabulary's tokens.

## From another device on the network

Since 0.1.19 the programs of your network's other devices can use the model too. It is off unless you turn it on, and
every one of their requests must carry a key.

- **In the app**: on the Engine screen, under "Use it from other programs", turn on "Other devices on the network" (the
  same switch is on the Settings screen). The engine that runs takes it at once: the model stays loaded and the
  conversation keeps its context. The card then has **On another device**: this PC's address in the network, the key,
  and the settings of each program below with both filled in. "Make a new key" there shuts out whoever has the old one,
  at once too. Windows asks once whether the engine may be reached on the network.
- **Without the window**: `keyhole-cli serve NAME --lan` says the address and the key as it starts. The key is kept, so
  the next start has the same one.
- **From the launch scripts**: `KEYHOLE_LAN_KEY` with a key of your own, 16 characters or more ([setup.md](setup.md)).

**Which of this PC's addresses.** A PC has an address in each network it is in, and some of those networks are not
the home's. The app lets other devices in on the addresses of a home or office network alone: a private address
(192.168.x.x, 10.x.x.x, 172.16.x.x to 172.31.x.x) of an adapter that is neither a VPN's nor a virtual machine's. It
leaves closed the addresses of Hyper-V's and WSL's switches, VirtualBox's, VMware's, Parallels', QEMU's and Docker's
adapters, of VPNs (WireGuard, Tailscale, ZeroTier, OpenVPN and the VPN apps' own adapters, and Tailscale's range,
100.64.0.0/10), an address Windows gave an adapter that no network answered (169.254.x.x), and a public address,
which the internet may reach. The adapters are told apart by their names and by the first half of their MAC addresses
(`app/engine/lan.mjs`); a VPN whose adapter passes for a network card, with another name and a private address, is not,
so the card shows every address with its adapter's name: under the switch, the addresses other devices are let in at,
and those left closed, with why. While the switch is on, the app looks at the addresses every 3 seconds and gives the
engine that runs the new ones as they change: on another Wi-Fi, with a new address from the router, a cable plugged in
or out, a VPN turned on or off, other devices reach the engine again within seconds, at the address the card then
shows, with no start. With no address of a home network (the cable out, the Wi-Fi off), the card says so, and they are
let in again once there is one. IPv6 addresses are left out.

`keyhole-cli serve --lan` and `KEYHOLE_LAN_KEY` alone let them in on every address of the PC, a VPN's too, and stay so
whatever changes; `KEYHOLE_LAN_AT=ADDRESS,...` beside the key names the addresses instead (a VPN's, to use the model
through it, or a home network's alone). The engine's log names no address in any case.

A program gives the key as its API key. It is taken as either API sends it (`Authorization: Bearer KEY` or
`x-api-key: KEY`); without it the answer is 401. This PC's own programs need none, as before.

- Windows asks once whether `keyhole-engine` may be reached through its firewall: allow it on private networks. If you
  closed that question, allow the program in Windows Security, "Allow an app through firewall".
- **Nothing is encrypted.** Whoever can read the network's traffic can read the key and the conversations, so use it in
  a network you trust. From outside, go through a VPN or an SSH tunnel, which needs neither the switch nor a key: on the
  other device `ssh -N -L 8080:127.0.0.1:8080 USER@PC`, then `http://127.0.0.1:8080` there (not tried here).
- The engine still serves one request at a time: two devices at once wait for each other, as two programs do (below).
- Web pages are refused there too, so a client that runs inside a browser's page cannot use it.

## One conversation at a time

The engine keeps the context of the last request and runs only what follows the longest start the next one shares with
it ([architecture.md](architecture.md), "Only what is new is read"). A program that sends requests of another prompt
between its conversation's own (a title for the chat, a summary, a helper's conversation of its own), or two programs
at once, make the engine read a conversation again from where the two differ: at some 1,000 to 1,300 tokens a second
on the reference PC ([results/now.md](../results/now.md)), a conversation of 50,000 tokens takes 40 to 50 s.
`KEYHOLE_PARK=N` keeps up to N other conversations in RAM and puts each back when it comes again, in about a second
([setup.md](setup.md)). The launchers and the app set `KEYHOLE_PARK=2` for the exact modes where it can park
(`KEYHOLE_PARK=0` under the app's "Further switches" turns it off); it parks no context that holds pictures, none in
the never-waiting mode or with `--shed`; past a context of 131,072, where the launchers keep the old keys in RAM
(`KEYHOLE_KVRAM`), it parks those too. The engine's log has a line for every request
(`results\cache\code.log` in the app): where the tokens it kept are far fewer than the prompt's, the program changed its
prompt from the request before.

## VS Code: Copilot Chat through GitHub Copilot LLM Gateway

The extension's command "GitHub Copilot LLM Gateway: Configure Server" takes the address `http://127.0.0.1:PORT`,
without `/v1`, and no API key. It reads a model's context from the server's `GET /v1/models`, which gives it. Where it
does not, this line in `settings.json` does:

```json
"github.copilot.llm-gateway.modelContextWindows": { "MODEL": CONTEXT }
```

Copilot asks for nearly the most likely token at every step: its requests carry a temperature of its own (0.1, or 0),
which no setting of VS Code's changes. A thinking model decoded so repeats itself without end, as its makers warn: in a
session of VS Code's agent on Qwen4-35B-A3B at a context of 524,288, every written token of the agent's requests was the
most likely one, and from its 17th request on the model wrote the same call of 84 tokens and read the same result of
3,703, 42 times, until it was stopped. So the engine draws every request at the model's own sampling, whatever it
asks (`KEYHOLE_SAMPLING=model`, which the app and `chat.sh` set; the log says what a request asked for); an engine
started by hand needs it set, and `KEYHOLE_SAMPLING=request` gives a program its own way.

## Cline

Cline's settings, with the API provider "OpenAI Compatible": Base URL `http://127.0.0.1:PORT/v1`, API Key any text,
Model ID `MODEL`, and under Model Configuration the Context Window Size `CONTEXT` and the Max Output Tokens `REPLY`.

## Continue

`config.yaml` in the `.continue` folder of the user's folder (`%USERPROFILE%\.continue`); where it has models already,
the entry joins them:

```yaml
name: Keyhole
version: 1.0.0
schema: v1
models:
  - name: Keyhole
    provider: openai
    model: MODEL
    apiBase: http://127.0.0.1:PORT/v1
    apiKey: keyhole
    roles:
      - chat
      - edit
      - apply
    defaultCompletionOptions:
      contextLength: CONTEXT
      maxTokens: REPLY
```

## Aider

In PowerShell, in the project's folder:

```powershell
$env:OPENAI_API_BASE = "http://127.0.0.1:PORT/v1"
$env:OPENAI_API_KEY = "keyhole"
aider --model openai/MODEL
```

and, for its context, `.aider.model.metadata.json` in the user's folder (the context less the reply is what the prompt
may take):

```json
{
  "openai/MODEL": {
    "max_input_tokens": CONTEXT_LESS_REPLY,
    "max_output_tokens": REPLY,
    "max_tokens": REPLY,
    "litellm_provider": "openai",
    "mode": "chat"
  }
}
```

## OpenCode

Keyhole sets OpenCode up itself: on the Engine screen, "Use it from other programs", OpenCode, **Set up OpenCode**; or,
for an engine started by `serve.sh` or `code.sh`, from a terminal in Keyhole's folder (the address is the engine's, the
port 8080 if none is given):

```
node app/opencode.mjs http://127.0.0.1:PORT
node app/opencode.mjs --undo
```

It adds a provider named `keyhole` to OpenCode's own settings file, the one OpenCode reads for your user:
`opencode.json` in `.config\opencode` in your user folder (`$XDG_CONFIG_HOME/opencode` where that is set), or
`opencode.jsonc` there if that is the one you have. The provider is the running engine's address, model and context,
whether the model sees pictures, and replies of up to a quarter of the context; the model is made OpenCode's. The file
as it was is kept beside it as `opencode.json.before-keyhole` (or `.jsonc.before-keyhole`), and Undo takes out what was
added, putting back the model OpenCode had where you did not change it since. A file with comments is left as it is,
since writing it again would lose them; the card shows the lines to add by hand, which also go in a project's own
`opencode.json`:

```json
{
  "provider": {
    "keyhole": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Keyhole",
      "options": { "baseURL": "http://127.0.0.1:PORT/v1" },
      "models": {
        "MODEL": {
          "name": "MODEL (Keyhole)",
          "tool_call": true,
          "limit": { "context": CONTEXT, "output": REPLY },
          "modalities": { "input": ["text", "image"], "output": ["text"] }
        }
      }
    }
  },
  "model": "keyhole/MODEL"
}
```

This is the form OpenCode 1 reads (`provider`, `npm`, `options.baseURL`), which OpenCode 2 reads too, as its guide to
moving from version 1 says; OpenCode 2's own form (`providers`, `package`, `settings.baseURL`) would stop OpenCode 1 from
starting. Fields that OpenCode 2 warns about (`attachment`, `reasoning`) are left out. `"input": ["text"]` where the
model does not see pictures, so that OpenCode does not send them.

## Claude Code

`code.sh` and the app's Claude Code button start Claude Code set up for the engine, with Keyhole's tools
([app.md](app.md)). One started by hand, from PowerShell in the project's folder, takes what `code.sh` sets:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:PORT"
$env:ANTHROPIC_API_KEY = "local"
$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "REPLY"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
$env:CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT = "1"
claude --model keyhole
```

## A program that starts the engine itself

`keyhole-cli`, in Keyhole's folder since 0.1.17 (typed `.\keyhole-cli` in PowerShell), does without the window
what the app does with it: for a terminal, and for a program that keeps several engines and starts the one it needs. It
is `app/cli.mjs` on a release's own Node.js; such a program does best to start `runtime\node.exe app\cli.mjs` itself (in a clone `node
app/cli.mjs`), so that the process it holds is the one that serves.

| Command | What it does |
|---|---|
| `keyhole-cli list` | the model files Keyhole runs: name, size, whether each is here; with `--json` as below |
| `keyhole-cli pull NAME [--json]` | downloads a file with its drafting head and its vision file, each checked as the app checks it, and makes the head's 4-bit copy; stopped, the next pull goes on from there. What it does now is said on standard error, or with `--json` as JSON lines on standard output (below). Refused while the app downloads the same file (and the app is refused while it does), and where the app's models' folder is on a drive that is not plugged in: `--models DIR` names another |
| `keyhole-cli serve NAME [--port N] [--ctx TOKENS] [--ram-gb N] [--lan]` | serves a file as the app would start it, until Ctrl+C; with `--lan` to the network's other devices too (above). `GET /health` says when the model is loaded. One engine runs at a time: beside the app's, it waits for that one to end, and says so. The engine's lines come through as it prints them, its `tune:` line among them where a tune could make this card faster ([setup.md](setup.md#tune-for-this-card)) |
| `keyhole-cli tune [NAME] [--check \| --forget] [--json] [--share]` | this card's own kernel shapes for the file, kept where a session writes or reads faster with them than with the defaults: the engine's `tune` ([setup.md](setup.md#tune-for-this-card)) with the file's drafting head, warm-up and switches as `serve` takes them, at a context of 32,768 unless `--ctx` says another (a few minutes). `--check` judges a saved tune again after a driver update (under a minute), `--forget` takes it out (the defaults run). Without NAME, the file the app would start. Refused while an engine answers on the app's port or another job holds the rig, and on a laptop's battery. Its progress is short lines on standard error; with `--json` the engine's lines on standard output, every one passed through as it is (below), and a failure of the command's own (a refusal, a file that is not here, an engine that could not start or ended without its error line) written as an `error` line too, as the engine writes its own. Ctrl+C stops it and changes nothing. `--share` prints, after it, the report of the run and the link that opens GitHub's form for a new issue with it filled in (the "Tune result" template): the card, its driver, the system, Keyhole's version, the file, the verdict and the shapes kept, no path and no name |

A flag comes before the launchers' variable of the same name ([setup.md](setup.md), "The launch scripts' switches"),
that before the app's setting, and that before this PC's own default. `--models DIR` names the folder of the models'
files. `serve` ends with status 0 when it was asked to stop, and 1 when the engine ended by itself; ended hard, it leaves
no engine behind: on Windows the engine ends with it, and elsewhere a watcher stops the engine about a second later.
`tune` ends with status 0 when the tune ended, whatever it found, and 1 when it failed or was stopped.

`list --json` gives `version`, `folder` (where the models' files are) and `models`, each with:

| Field | What it says |
|---|---|
| `name` | what `pull` and `serve` take, and the model's id in `GET /v1/models` once it is served |
| `family`, `quant` | the model, and what the file's weights are packed in |
| `size`, `installed` | its bytes, and whether all of it is in the folder |
| `url`, `made_from` | its repository on Hugging Face; or no `url` and the name of the file it is made from on this PC, which `pull` makes |
| `context`, `context_max` | the tokens of context a `serve` of it takes unless told, and the most it takes |
| `ram_gb`, `fits` | the RAM it locks for experts, in GB; whether VRAM and RAM hold all of them at that context, so that no token waits for the drive |
| `modes` | the word that starts it in each of its modes ([modes.md](modes.md)); its name alone starts the first |

## The progress of a pull, as JSON lines

`keyhole-cli pull NAME --json` says what the pull does as one JSON object a line on standard output, for a program that
shows a model's download: first every file the pull covers, with its exact size, then each file's steps and bytes as
they go, then one line that ends it. Nothing else is written on standard output; an error's words go to standard error
too. The exit status is the one without the flag: 0 when the pull is done, 1 when it failed or was stopped (Ctrl+C,
SIGTERM), 2 for a command it does not take (said on standard error, with no JSON).

A pull covers the file named; then the extras a start of it uses, its drafting head and its vision file; then, for the
files with 4- and 5-bit experts, the drafting head's 4-bit copy, made on this PC from the head. A file made on this PC
(`made_from` in `list --json`) comes after the file it is made from. A file in several parts counts here as a file a
part: each part is a file on the drive, downloaded and checked by itself.

Every line has `event`. A line about one file has `index` (from 1, in the pull's order), `file_count`, `name` (the
file's name on the drive) and `item` (the name `list` gives the file it is a part of). Every line from `start` to `done`
has `bytes_done` of `bytes_total`: the bytes of all the pull's files, the extras included. `bytes_done` counts a file
that is here already, a download's part that is here already (the download goes on from its end), a download's bytes as
they come, and a file made on this PC once it is made; `bytes_total` stays what `start` said. Every such line has
`files_done` too: the files finished of `file_count`, those here already counted from `start` on, as their bytes are.

| `event` | When | Its fields besides those above |
|---|---|---|
| `start` | first, once | `version` (Keyhole's), `model`, `mode` (the start's word), `folder` (the models' folder), `file_count`, `bytes_to_download` (the bytes still to come from the network), and `files`, each with `index`, `name`, `item`, `role`, `required`, `how`, `bytes`, `bytes_done` and `path` (where it is, or goes) |
| `downloading` | a file's bytes coming: at its start, then about every 0.5 s while bytes come, and once more with `done` equal to `total` when all of it has come | `done` and `total`: the file's bytes here and all of them, `unit` (`bytes`), `rate` (bytes a second, over the last second; 0 in a download's first second) |
| `checking` | the file's SHA-256 read and compared with the catalog's, after its download or its make: at its start, then about every 0.5 s | `done` and `total`: the bytes read and the file's, `unit` (`bytes`) |
| `making` | a file made on this PC by the engine: at its start, then about every 0.5 s while the engine says it goes on | `done` and `total`: the tensors written and all of them, as the engine says them (0 of 0 until its first), `unit` (`tensors`) |
| `file_done` | a file whose bytes are all here, in the pull's order | `how`: `present` (here already, left as it is and not read again), `downloaded`, `linked` (a hard link to the same bytes here under another file's name) or `made`; `bytes` |
| `file_failed` | a file that the pull goes on without (`required` false: the head's 4-bit copy) could not be made | `required`, `message` (why) |
| `done` | last, when the pull is done | `model`, `file_count`, `failed` (the names of the files of `file_failed`, whose bytes `bytes_done` lacks), `exit_code` (0) |
| `error` | last, when the pull failed or was stopped | `message` (words to show), `stopped` (true where it was asked to stop: the next pull goes on from what came), the `index`, `file_count`, `name` and `item` of the file it was at where there was one, `exit_code` (1) |

In `start`'s `files`, `role` is `model` (the file named), `source` (a file the file named is made from), `head` (a
drafting head) or `vision`; `required` is false for what the pull goes on without; and `how` is what the pull does with
it: `present` (here already), `download`, `update` (an earlier release of it is here: downloaded over it), `link` (to the
same bytes here under another file's name) or `make`. `bytes` is the file's size on the drive where it is here, else
its size in the catalog, which a download or a make reaches exactly. A pull whose files are all here gives `start`, a
`file_done` for each, and `done`.

These lines are of `app/tests/cli.mjs`'s repository, which sends zeros in place of the file (so its check fails), for a
pull of Flash-Next's 4-bit file whose first part had 3 MB here already; `start`'s `files` and the folder are cut short:

```json
{"event":"start","version":"0.1.20","model":"Qwen3.8-Flash-Next-IQ4_NL","mode":"qwen","folder":"...","file_count":4,"files_done":3,"bytes_done":104857319328,"bytes_total":104865264896,"bytes_to_download":7945568,"files":[{"index":1,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","role":"model","required":true,"how":"download","bytes":10945568,"bytes_done":3000000,"path":"..."},...]}
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":3000000,"total":10945568,"unit":"bytes","rate":0,"files_done":3,"bytes_done":104857319328,"bytes_total":104865264896}
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":7370069,"total":10945568,"unit":"bytes","rate":3079682,"files_done":3,"bytes_done":104861689397,"bytes_total":104865264896}
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":10945568,"total":10945568,"unit":"bytes","rate":2918487,"files_done":3,"bytes_done":104865264896,"bytes_total":104865264896}
{"event":"checking","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":0,"total":10945568,"unit":"bytes","files_done":3,"bytes_done":104865264896,"bytes_total":104865264896}
{"event":"error","message":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf is not the file expected (its SHA-256 differs), so it was deleted: start the download again","stopped":false,"index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","exit_code":1}
```

A pull that ends well ends so (UD-IQ4_XS with its extras here, the head's 4-bit copy made by a stand-in of the engine,
whose bytes are not the file's):

```json
{"event":"file_done","index":4,"file_count":5,"name":"mmproj-F16.gguf","item":"mmproj-F16","how":"present","bytes":899283200,"files_done":4,"bytes_done":34942629888,"bytes_total":36012500448}
{"event":"making","index":5,"file_count":5,"name":"mtp-Qwen4-35B-A3B-Q4_0.gguf","item":"mtp-Qwen4-35B-A3B-Q4_0","done":2,"total":3,"unit":"tensors","files_done":4,"bytes_done":34942629888,"bytes_total":36012500448}
{"event":"file_failed","index":5,"file_count":5,"name":"mtp-Qwen4-35B-A3B-Q4_0.gguf","item":"mtp-Qwen4-35B-A3B-Q4_0","required":false,"message":"the file made is not the bytes expected (its SHA-256 differs), so it was deleted: the engine's make of head-q4 did not match this PC's source","files_done":4,"bytes_done":34942629888,"bytes_total":36012500448}
{"event":"done","model":"Qwen4-35B-A3B-UD-IQ4_XS","file_count":5,"files_done":4,"bytes_done":34942629888,"bytes_total":36012500448,"failed":["mtp-Qwen4-35B-A3B-Q4_0.gguf"],"exit_code":0}
```

Without `--json` the lines on standard error are as before: on a terminal one line, written over, of what the pull does
now; into a pipe or a file a line when the file or its step changes and every 2 s.

## The progress of a tune, as JSON lines

`keyhole-engine tune MODEL --json` ([setup.md](setup.md#tune-for-this-card)), and `keyhole-cli tune NAME --json` which
passes its lines through, says what the tune does as one JSON object a line on standard output, for a program that shows
it, as `pull --json` does (`keyhole-cli` adds an `error` line of its own where it fails before or around the engine: then
the last line is always `done` or `error`); what its two parts print goes to
`tune-last.log` beside the tune file, and nothing else to standard output. The exit status is 0 when the tune ended
(whatever it found), 1 when it failed.

Every line has `event`; the lines between `start` and the verdict have `step` (1 the search, 2 the verdict; with
`--check`, 1 the verdict) of `steps`.

| `event` | When | Its fields besides those above |
|---|---|---|
| `start` | first, once | `version`, `model`, `card` (`name`, `vendor` and `device` by their PCI numbers, `driver`, `subgroups`: the threads of a subgroup whose operations the kernels use, 0 where they use none), `mode` (`tune` or `check`), `said` (a sentence to show) |
| `searching` | the search's kernels: at its first and last, and about every 0.5 s between | `done` and `total`, `unit` (`kernels`) |
| `deciding` | the verdict's session: likewise | `done` and `total`, `unit` (`tokens`, read and written); `total` grows where the session goes on (a part undecided after a judgment): each round more adds its tokens, up to four times the session's rounds |
| `verdict` | once the verdict is in | `state`: `tuned` (shapes kept), `checked` (the defaults are best here), `none` (could not tell: a part's interval still spanned 2% where the session ended; nothing written) or, of `--check`, `forgotten` (nothing of the tune was left to judge: every kernel it named changed since, or the defaults it found best are no longer the engine's; its entry is taken out of the file and the defaults run); `writes` and `reads`, each with `gain` and `noise` (fractions of the GPU's time; the noise is the half width of the gain's interval), `runs`, `kept` and `decided` (kept, or settled as no gain of 2%), with `runs` 0 where no session ran; `long`, the same of the long pieces where the session judged the placed kernels' shapes on them, else null; `extensions` (the rounds the session went on for, 0 where it did not or none ran) and `long_extensions` (its long rounds' likewise); `kept` (the entries kept); `said`; and `searched` (`kernels`, `seconds`, `proposed`), null where no search ran (`--check`) |
| `done` | last, when it ended | `state`, `said`, `exit_code` (0) |
| `error` | last, when it failed or was stopped | `message`, `stopped` (true where a stop was asked: Ctrl+C, or the file `KEYHOLE_STOP` names; the tune waits for its part to end first), `exit_code` (1) |

`--forget` gives `done` alone, with `state` `forgotten`; where the tune file did not read, its `said` says that it was
kept as `tune.json.bad` and written anew, every tune in it gone. A run on the reference PC, its progress cut to the first and last
lines, is in [results/tune.md](../results/tune.md).

## What was checked

The settings are those each program's own documentation gives (read in December 2026), and `code.sh`'s for Claude
Code, whose sessions on the engine are recorded in [results/client.md](../results/client.md). VS Code's
gateway was run against the engine by a user, who found that the engine's `GET /v1/models` lacked the context's length
under the names it reads; it gives them since. OpenCode's settings as Keyhole writes them were checked against
OpenCode 2.5.1's source (how it finds its files and reads a version 1 provider), and the writing and Undo by
`app/tests/opencode.mjs` and `app/tests/app-page.mjs`; OpenCode itself was not run against the engine. Cline, Continue,
Aider and OpenCode were not run against the engine for this page: how fast each is and how well the model does with its
prompts and tools is not measured.

`keyhole-cli serve` was run on the reference PC with UD-IQ4_XS at a context of 32,768. While the engine read a prompt of
12,307 tokens and wrote 600, `GET /health` and `GET /v1/models` were asked every 100 ms: 188 answers, all 200, the slowest
after 2.2 ms. Release 0.1.16 has no `/health`, and names its model only once the reply has ended. `app/tests/cli.mjs` checks the commands with a
scripted engine; no program that keeps several engines was run with them. It checks `pull --json` with a stand-in of the
repository that sends zeros: the lines all JSON and in order, a download stopped and then gone on from its part with its
bytes adding up to the totals, files here already, a make's steps, a failure's line and status. No `pull --json` has
downloaded a model from Hugging Face yet, so a check that passes and a `file_done` of a download were not seen.

`keyhole-cli serve --lan` was run there too, and asked at this PC's own address in the network, which the engine takes for
another device's: 401 without the key and with a wrong one, on `/health` and `/v1/models` alike; with it, both APIs
answered. A streamed prompt of 12,552 tokens was read and answered in 9.5 s, one line `: working` after 5 s. No second
device was used.
