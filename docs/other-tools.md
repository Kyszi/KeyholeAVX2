# Keyhole from other programs

The engine serves OpenAI's chat-completions API and Anthropic's Messages API on this PC's own address, 127.0.0.1: the
app's engine and `bash serve.sh` on port 8080 (`KEYHOLE_PORT` for another). A program that speaks either can use it.
This page gives the settings of some coding tools. The app gives the same, filled in with the running engine's
address, model and context, on the Engine screen under "Use it from other programs", each ready to copy; and the engine
says where it is reached when it begins to serve (`other programs: ...` in its log). Nothing in Keyhole writes another
program's settings.

## What every program needs

| What | Value |
|---|---|
| OpenAI's API, the base URL | `http://127.0.0.1:PORT/v1` |
| Anthropic's API, the base URL | `http://127.0.0.1:PORT` |
| The model | the id `GET /v1/models` gives: the model file's name without `.gguf` and a split's `-00001-of-00002`, such as `Qwen4-35B-A3B-UD-IQ4_XS` (`serve --name` for another); the engine serves one model, whatever name a request gives |
| The context | the engine's, in tokens: `GET /v1/models` gives it as `context_length`, `context_window` and `max_model_len` |
| A reply's length | a quarter of the context, as the launchers give Claude Code (`code.sh`): the rest is the prompt's |
| The API key | none; where a program asks for one, any text |

Below, `PORT`, `MODEL`, `CONTEXT` and `REPLY` stand for those values (on port 8080 at a context of 262,144 with
UD-IQ4_XS: `8080`, `Qwen4-35B-A3B-UD-IQ4_XS`, `262144`, `65536`).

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

A custom OpenAI-compatible provider in OpenCode's config (its documentation: Providers, "Custom provider"), with the
base URL `http://127.0.0.1:PORT/v1`, the model `MODEL`, a context limit of `CONTEXT` and an output limit of `REPLY`, and
no API key. The form of that file differs between OpenCode's versions (`provider` with `npm` and `options.baseURL` in
some, `providers` with `settings.baseURL` in others), so it is not written out here: its documentation for the version
installed has it.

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

## What was checked

The settings are those each program's own documentation gives (read in December 2026), and `code.sh`'s for Claude
Code, whose sessions on the engine are recorded in [results/client.md](../results/client.md). VS Code's
gateway was run against the engine by a user, who found that the engine's `GET /v1/models` lacked the context's length
under the names it reads; it gives them since. Cline, Continue, Aider and OpenCode were not run against the engine for
this page: how fast each is and how well the model does with its prompts and tools is not measured.
