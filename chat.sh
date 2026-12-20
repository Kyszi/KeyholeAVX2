#!/usr/bin/env bash
# For the user: talk to the engine from a terminal, or (serve.sh) serve it to other programs.
#
#   bash chat.sh [qwen|qwen-lean|qwen-exact|qwen-fixed8|qwen-q8|qwen4-35b-q4|qwen4-35b-unc|qwen4-35b-exact|qwen4-35b|qwen4-35b-q5km|qwen4-35b-q4km|qwen4-35b-iq4xs|qwen4-35b-q4kxl|qwen4-35b-q5kxl|qwen4-35b-q6kxl|qwen4-35b-q3kxl|qwen4-35b-q2kxl|qwen4-35b-iq2xxs|qwen4-35b-gsq-q3k|qwen4-35b-gsq-q3kxl|qwen4-35b-gsq-q4ks|qwen4-35b-gsq-q3kxxs|qwen4-35b-gsq-iq3xxs|qwen4-35b-gsq-iq3s|qwen4-35b-gsq-q2kxl|qwen4-35b-gsq-iq2s|qwen4-35b-unc-q8|qwen4-35b-swift|qwen4-35b-swift-exact|qwen4-35b-swift-q5km|qwen4-35b-swift-q4km|qwen4-35b-swift-q4kxl|qwen4-35b-swift-q5kxl|qwen4-35b-swift-q6kxl|own] [flags of `engine chat`: --reasoning low, --show-reasoning, --temperature 0.8 ...]
#   bash serve.sh [qwen|qwen-lean|qwen-exact|qwen-fixed8|qwen-q8|qwen4-35b-q4|qwen4-35b-unc|qwen4-35b-exact|qwen4-35b|qwen4-35b-q5km|qwen4-35b-q4km|qwen4-35b-iq4xs|qwen4-35b-q4kxl|qwen4-35b-q5kxl|qwen4-35b-q6kxl|qwen4-35b-q3kxl|qwen4-35b-q2kxl|qwen4-35b-iq2xxs|qwen4-35b-gsq-q3k|qwen4-35b-gsq-q3kxl|qwen4-35b-gsq-q4ks|qwen4-35b-gsq-q3kxxs|qwen4-35b-gsq-iq3xxs|qwen4-35b-gsq-iq3s|qwen4-35b-gsq-q2kxl|qwen4-35b-gsq-iq2s|qwen4-35b-unc-q8|qwen4-35b-swift|qwen4-35b-swift-exact|qwen4-35b-swift-q5km|qwen4-35b-swift-q4km|qwen4-35b-swift-q4kxl|qwen4-35b-swift-q5kxl|qwen4-35b-swift-q6kxl|own] [flags of `engine serve`: --port 8080, --ctx 4096 ...]
#
# No word, or qwen: Qwen3.8-Flash-Next with a context of 32,768, never waiting for the SSD, with
# its drafting head where the head's file is (its output differs from exact). qwen-lean: the same, with two
# attention projections in 4 bits (one of them from layer 20 on) and the attention's keys and
# values in 16 (EXPERIMENTAL: 46 to 47 tok/s on a short reply where qwen has 42 to 44, and a
# little further from exact; see below). qwen-exact: the same model, exact, with its drafting
# head (about 23 tok/s in a session). qwen-fixed8: qwen with the 100 tensors every token uses in
# 8 bits, copied once out of the model's 8-bit file (EXPERIMENTAL: nearer the 8-bit file's output,
# at qwen's speed; see below). qwen-q8: the same model from its 8-bit file (experts in
# Q8_0 where the other file has 4 bits), exact, without the head (EXPERIMENTAL: 8 to 11 tok/s,
# half of qwen-exact's; it needs the 163 GB 8-bit file). qwen4-35b: another model, Qwen4-35B-A3B (60 GB in
# 8 bits), never waiting, with its drafting head; qwen4-35b-exact: the same, exact (66 to 77 tok/s on a 600-token
# reply); qwen4-35b-q4: the same model with its experts in 4 bits, a file made once from the 8-bit one, exact (98
# to 120 tok/s; see below). own: a model file of one's own of either family (a fine-tune), from KEYHOLE_OWN_MODEL and
# the variables beside it (see below). `bash chat.sh models` lists the words.
#
# It takes the rig (`rig.sh`) for as long as the chat lasts and gives it back at the end: two
# engines do not fit in this PC's memory, so other jobs wait meanwhile. It takes its turn in
# that queue like any job but has no time limit.
#
# The model files are in models/ beside this script, or in the folder KEYHOLE_MODELS names (the Keyhole app's
# setting for them); qwen-lean's lighter weights in results/cache/qwen-lossy/iq4-finer, or where KEYHOLE_IQ4
# names; qwen-fixed8's tensors in results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf, or where
# KEYHOLE_FIXED8 names. KEYHOLE_RIG_HELD=1 says that the caller holds the rig already (a check inside a job of rig.sh, which
# would otherwise wait here for its own lock): then no lock is taken. KEYHOLE_RAM_GB is the RAM for experts (24) and
# KEYHOLE_VISION=0 serves the model without pictures; KEYHOLE_HEAD=0 starts qwen, qwen-exact and the qwen4-35b words
# without their drafting head. Each of these, unset, leaves the script as it was.
#
# KEYHOLE_SPARE_GB: the GPU memory the engine leaves free for other programs, here 0.6 GB unless it is set (the
# engine's own default, and the gates', is 0.5). It stays free while the engine runs: the load makes the memory a
# session takes later (results/qwen-vram.md, section 6). The engine once grew by some 0.6 GB after its load, so the
# 1.2 GB left here before were some 0.6 once a session's first reply was written; 0.6 leaves that from the start,
# with 191 experts more of Qwen4-35B-A3B's 4-bit-experts file in VRAM than the load of 1.2 held, and 122 more of
# Flash-Next's (section 7). A browser's first seconds with a video page take 1.2 GB, and 1.07 GB is what another
# program can take beside an engine that left 0.5 before the engine's memory moves out and its tokens stall: set 1.2
# to keep room for one.
set -u
cd "$(dirname "$0")" || exit 1
export KEYHOLE_SPARE_GB=${KEYHOLE_SPARE_GB:-0.6}
# Every request served is drawn at the model's own temperature, top_p and top_k, whatever a client asks
# (KEYHOLE_SAMPLING=model; "request": the client's own): VS Code's Copilot asks for nearly the most likely token at every
# step, which makes a thinking model repeat itself without end (docs/other-tools.md). The app's table has the same.
export KEYHOLE_SAMPLING=${KEYHOLE_SAMPLING:-model}
engine=${KEYHOLE_ENGINE:-./engine/target/release/keyhole-engine.exe}
models=${KEYHOLE_MODELS:-models}
word=${1:-}
case "$word" in
    models) # the choices, best first, as WORD<TAB>what it is: code.sh takes each word (the app's are app/engine/modes.mjs)
        printf '%s\t%s\n' qwen "Qwen3.8-Flash-Next, never waiting for the SSD, with its drafting head (about 47 tok/s in a session, 61 on a code reply); the default" qwen-lean "Qwen3.8-Flash-Next, never waiting, lighter weights: EXPERIMENTAL, 46 to 47 tok/s on short replies (a little further from exact than qwen)" qwen-exact "Qwen3.8-Flash-Next, exact (about 23 tok/s)" \
            qwen-fixed8 "Qwen3.8-Flash-Next, never waiting, the tensors every token uses in 8 bits: EXPERIMENTAL, qwen's speed and nearer the 8-bit file's output" \
            qwen-q8 "Qwen3.8-Flash-Next from its 8-bit file, exact: EXPERIMENTAL, about 8 tok/s (11 on short replies), to judge what the 4-bit experts cost" \
            qwen4-35b-q4 "Qwen4-35B-A3B with its experts in 4 bits, another model: exact, with its drafting head (98 to 120 tok/s on a 600-token reply); a little further from the 8-bit file's output" \
            qwen4-35b-unc "Qwen4-35B-A3B uncensored (OpenUncensored's edit of its weights), its experts in 4 bits as qwen4-35b-q4's: exact, with the drafting head; a file made on this PC" \
            qwen4-35b-exact "Qwen4-35B-A3B, another model: exact, with its drafting head (66 to 77 tok/s on a 600-token reply)" \
            qwen4-35b "Qwen4-35B-A3B, another model: never waiting, with its drafting head (no faster than exact: its experts nearly all fit memory)" \
            qwen4-35b-q5km "Qwen4-35B-A3B from unsloth's UD-Q5_K_M file (experts Q5_K and Q6_K): exact, with its drafting head; half as far from the 8-bit file as the 4-bit experts" \
            qwen4-35b-q4km "Qwen4-35B-A3B from unsloth's UD-Q4_K_M file (experts in 4 to 6 bits by layer): exact, with its drafting head" \
            qwen4-35b-iq4xs "Qwen4-35B-A3B from unsloth's UD-IQ4_XS file (experts IQ4_XS and Q4_K): exact, with its drafting head" \
            qwen4-35b-q4kxl "Qwen4-35B-A3B from unsloth's UD-Q4_K_XL file (experts Q4_K, Q5_K and Q6_K by layer): exact, with its drafting head" \
            qwen4-35b-q5kxl "Qwen4-35B-A3B from unsloth's UD-Q5_K_XL file (experts Q5_K and Q6_K by layer): exact, with its drafting head" \
            qwen4-35b-q6kxl "Qwen4-35B-A3B from unsloth's UD-Q6_K_XL file (experts Q6_K): exact, with its drafting head" \
            qwen4-35b-q3kxl "Qwen4-35B-A3B from unsloth's UD-Q3_K_XL file (experts IQ3_S and IQ4_XS by layer, their down Q4_K): exact, with its drafting head; 3.3 GB smaller than UD-IQ4_XS" \
            qwen4-35b-q2kxl "Qwen4-35B-A3B from unsloth's UD-Q2_K_XL file (experts IQ3_XXS, their down IQ3_S and IQ4_XS): exact, with its drafting head; for a PC that holds no 4-bit file" \
            qwen4-35b-iq2xxs "Qwen4-35B-A3B from unsloth's UD-IQ2_XXS file (experts IQ2_XXS to IQ3_XXS by layer): exact, with its drafting head; the smallest, and the furthest from the 8-bit file" \
            qwen4-35b-gsq-q3k "Qwen4-35B-A3B from ISTA-DASLab's GSQ-RCO Q3_K file (3.5 bits a weight; experts Q2_0, Q2_K, Q3_K and Q5_K by layer), its makers' recommended build: exact, with the stock model's drafting head" \
            qwen4-35b-gsq-q3kxl "Qwen4-35B-A3B from the GSQ-RCO Q3_K_XL file (4.0 bits; experts Q2_K, Q3_K, IQ4_XS and Q4_K by layer): exact, with the stock model's drafting head" \
            qwen4-35b-gsq-q4ks "Qwen4-35B-A3B from the GSQ-RCO Q4_K_S file (4.5 bits; experts IQ4_XS and Q4_K, a few layers Q2_K and Q3_K): exact, with the stock model's drafting head" \
            qwen4-35b-gsq-q3kxxs "Qwen4-35B-A3B from the GSQ-RCO Q3_K_XXS file (3.0 bits; experts Q2_0, Q2_K, Q3_K and Q4_K by layer): exact, with the stock model's drafting head" \
            qwen4-35b-gsq-iq3xxs "Qwen4-35B-A3B from the GSQ-RCO IQ3_XXS file (3.25 bits; experts IQ1_M and IQ2_XXS to IQ3_S by layer): exact, with the stock model's drafting head" \
            qwen4-35b-gsq-iq3s "Qwen4-35B-A3B from the GSQ-RCO IQ3_S file (3.5 bits; experts IQ1_M and IQ2_XXS to IQ3_S by layer): exact, with the stock model's drafting head" \
            qwen4-35b-gsq-q2kxl "Qwen4-35B-A3B from the GSQ-RCO Q2_K_XL file (3.0 bits; experts IQ1_S and IQ2_XXS to IQ3_S by layer): exact, with the stock model's drafting head" \
            qwen4-35b-gsq-iq2s "Qwen4-35B-A3B from the GSQ-RCO IQ2_S file (2.75 bits; experts IQ1_S to IQ3_S by layer): exact, with the stock model's drafting head; its makers' smallest" \
            qwen4-35b-unc-q8 "Qwen4-35B-A3B uncensored from OpenUncensored's 8-bit file: exact, with the stock model's drafting head" \
            qwen4-35b-swift "Swift-Qwen4-35B-A3B (ukisai's fine-tune of Qwen4-35B-A3B) from its IQ4_XS file, in the packings of unsloth's UD-IQ4_XS: exact, with the stock model's drafting head" \
            qwen4-35b-swift-exact "Swift-Qwen4-35B-A3B from its 8-bit file: exact, with the stock model's drafting head, as qwen4-35b-exact" \
            qwen4-35b-swift-q5km "Swift-Qwen4-35B-A3B from its Q5_K_M file, UD-Q5_K_M's packings: exact, with the stock model's drafting head" \
            qwen4-35b-swift-q4km "Swift-Qwen4-35B-A3B from its Q4_K_M file, UD-Q4_K_M's packings: exact, with the stock model's drafting head" \
            qwen4-35b-swift-q4kxl "Swift-Qwen4-35B-A3B from its Q4_K_XL file, UD-Q4_K_XL's packings: exact, with the stock model's drafting head" \
            qwen4-35b-swift-q5kxl "Swift-Qwen4-35B-A3B from its Q5_K_XL file, UD-Q5_K_XL's packings: exact, with the stock model's drafting head" \
            qwen4-35b-swift-q6kxl "Swift-Qwen4-35B-A3B from its Q6_K_XL file, UD-Q6_K_XL's packings: exact, with the stock model's drafting head" \
            own "A model file of one's own of Qwen4-35B-A3B or Qwen3.8-Flash-Next (a fine-tune), named by KEYHOLE_OWN_MODEL: exact, with the drafting head the engine finds that fits"
        exit ;;
    qwen | qwen-lean | qwen-exact | qwen-fixed8 | qwen-q8 | qwen4-35b-q4 | qwen4-35b-unc | qwen4-35b-exact | qwen4-35b | qwen4-35b-q5km | qwen4-35b-q4km | qwen4-35b-iq4xs | qwen4-35b-q4kxl | qwen4-35b-q5kxl | qwen4-35b-q6kxl | qwen4-35b-q3kxl | qwen4-35b-q2kxl | qwen4-35b-iq2xxs | qwen4-35b-gsq-q3k | qwen4-35b-gsq-q3kxl | qwen4-35b-gsq-q4ks | qwen4-35b-gsq-q3kxxs | qwen4-35b-gsq-iq3xxs | qwen4-35b-gsq-iq3s | qwen4-35b-gsq-q2kxl | qwen4-35b-gsq-iq2s | qwen4-35b-unc-q8 | qwen4-35b-swift | qwen4-35b-swift-exact | qwen4-35b-swift-q5km | qwen4-35b-swift-q4km | qwen4-35b-swift-q4kxl | qwen4-35b-swift-q5kxl | qwen4-35b-swift-q6kxl | own) shift ;;
    *) word=qwen ;; # no word (what follows is the engine's flags): the model this project is built for
esac
case "$word" in
    qwen | qwen-lean | qwen-exact | qwen-fixed8 | qwen-q8)
        # Exact: with the head that drafts further tokens (the same text, 22% faster in a session). Never waiting:
        # with it too where its file is, unless KEYHOLE_HEAD=0 (faster: the code reply about 61 tok/s for 51, a
        # session about 47 for 42; but its 2.2 GB of VRAM leave fewer experts there, so a few more picks are stood in
        # for and the text is a little further from exact: results/qwen.md, "The head in a session"), and waiting
        # for a layer's heaviest missing expert as it always did. Waiting less (`--wait-heaviest 1 --wait-share 0.16`)
        # is a quarter faster on the same kind of reply and the model acts worse with it (results/qwen.md): no word here.
        head=$models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
        # A long prompt's products stay off the card's matrix units, measured a gain on Qwen4-35B-A3B's files only
        # (KEYHOLE_MMA; results/qwen-read.md, "Flash-Next on the 0.1.5 release's engine").
        export KEYHOLE_MMA=${KEYHOLE_MMA:-0}
        case "$word" in
            qwen) fast=(--no-wait 0)
                  [ "${KEYHOLE_HEAD:-1}" != 0 ] && [ -f "$head" ] && fast+=(--head "$head") ;;
            # qwen-lean: never waiting, and two switches the engine reads from the environment: attn_q of every
            # attention layer and attn_qkv_gate from layer 20 on in IQ4_NL (the lab's copies under results/cache;
            # the first 15 attn_qkv_gate stay as the file has them: they carried half of the distance), and the
            # keys and values in 16 bits. The code reply at 46 to 47 tok/s for 42 to 44. On a kept code reply the
            # mean KL from exact is 1.4e-2 for this set and 1.8e-2 for the plans beside it, where never waiting's
            # own is 1.5e-2 and all layers in 4 bits had 2.9e-2 (results/qwen-lossy.md, "Closer to exact"). Not
            # the same bits as qwen.
            qwen-lean)
                fast=(--no-wait 0)
                export KEYHOLE_IQ4=${KEYHOLE_IQ4:-results/cache/qwen-lossy/iq4-finer} KEYHOLE_KV16=1
                [ -f "$KEYHOLE_IQ4/blk.3.attn_q.weight.bin" ] || { echo "qwen-lean needs the 4-bit copies in $KEYHOLE_IQ4 (results/qwen-lossy.md, \"Closer to exact\", says how they are made)" >&2; exit 1; } ;;
            # qwen-fixed8: never waiting, and the 100 tensors every token uses that the file holds in 4 bits (the
            # mixers' hc_ffn_down_inject and hc_ffn_up, the output mixer's two, the n-gram layer's ple_key and
            # ple_value) in 8 bits instead, as the model's 8-bit file has them: a file of 0.38 GB made once from it
            # (lab/qfixed8.py, docs/setup.md), 0.18 GB more of VRAM. The experts stay in 4 bits. Most of the 4-bit
            # file's distance from the 8-bit one is in those tensors (results/qwen-mixed.md). Not the same bits as qwen.
            qwen-fixed8)
                fast=(--no-wait 0)
                export KEYHOLE_FIXED8=${KEYHOLE_FIXED8:-results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf}
                [ -f "$KEYHOLE_FIXED8" ] || { echo "qwen-fixed8 needs the 8-bit file's always-used tensors in $KEYHOLE_FIXED8 (docs/setup.md says how they are made)" >&2; exit 1; } ;;
            # qwen-q8: the model's 8-bit file, exact, to judge what the 4-bit experts cost (results/qwen-q8.md):
            # an expert is 5.2 MB for 2.8, so VRAM and RAM hold about half as many and a token reads more from the
            # SSD. Without the head: its file is the 4-bit file's companion, and it was not checked with this one.
            qwen-q8) fast=() ;;
            # qwen-exact: with its head where the head's file is. KEYHOLE_HEAD=0, or no file: exact without its head, the
            # same text written slower (and 2.2 GB of VRAM to experts).
            *) fast=()
               [ "${KEYHOLE_HEAD:-1}" != 0 ] && [ -f "$head" ] && fast=(--head "$head") ;;
        esac
        model=$models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
        if [ "$word" = qwen-q8 ]; then
            model=$models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf
            [ -f "${model/-00001-of-/-00002-of-}" ] || { echo "qwen-q8 needs the model's 8-bit file, both parts, in $models/Qwen3.8-Flash-Next-GGUF (docs/setup.md)" >&2; exit 1; }
        fi
        # 24 GB of RAM for its experts (20: 2 tok/s less; it leaves Windows and the rest 7 GB)
        # The context: 32,768 positions, or KEYHOLE_CTX (the app's choice, up to 131,072). A position
        # takes its 52 KB of VRAM from the experts only once the context has reached it: about 3,500 experts are
        # there at the start whatever the size, and a context that is full leaves 2,385 of them at 65,536 and
        # 1,142 at 131,072 (results/qwen-kernels.md, "The fourth pass").
        # Served (Claude Code, the chat window, serve.sh), the model sees pictures: the vision part's file, read only
        # when a picture comes (834 MB of RAM for a second or two, 0.2 to 0.9 s to encode one; a picture is 1,024
        # tokens at most).
        # Served to a client through code.sh, stale parts of a session's history leave the prompt from a mark on
        # (`engine serve --shed MARK --shed-whole K`; code.sh sheds only where KEYHOLE_SHED names a mark, none
        # by default). serve.sh serves as before; `bash serve.sh qwen --shed 49152` turns it on for another program.
        # The warm-up: which experts 1,200 tokens of an article used; a start fills VRAM and RAM from it. The
        # cache's file if it is there, else the copy the repository carries (the same bytes: a fresh clone has
        # no cache, and no recorded command makes the file).
        warm=results/cache/qwen-engine/warm-wiki-1200.bin
        [ -f "$warm" ] || warm=engine/fixtures/qwen-warm-wiki-1200.bin
        vision=()
        eyes=$models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
        [ "${KEYHOLE_COMMAND:-chat}" != chat ] && [ -f "$eyes" ] && [ "${KEYHOLE_VISION:-1}" != 0 ] && vision=(--vision "$eyes") # KEYHOLE_VISION=0: no pictures
        # KEYHOLE_RAM_GB: another amount of RAM for experts than 24 GB.
        set -- "$model" "$warm" --ctx "${KEYHOLE_CTX:-32768}" --ram-gb "${KEYHOLE_RAM_GB:-24}" "${fast[@]}" "${vision[@]}" "$@" ;;
    # qwen4-35b: Qwen4-35B-A3B (Flash-Next's architecture smaller, docs/qwen4-35b.md) from its 8-bit file (60 GB in
    # two parts; the second is its n-gram table alone, read a row at a time as Flash-Next's), never waiting for the
    # drive, with its drafting head where the head's file is (KEYHOLE_HEAD=0: without). qwen4-35b-exact: the same,
    # exact. Its 10,240 experts (34 GB) nearly all fit VRAM and RAM, so never waiting stands in for few picks: on the
    # code reply exact with the head was the faster, 78 to 80 tok/s for 73 to 77 (results/qwen4-35b.md). The context, the RAM and the GPU's room as the Qwen words have them;
    # served, pictures through its vision part (mmproj-F16.gguf, docs/qwen4-35b.md, "Pictures") where it is there and
    # KEYHOLE_VISION is not 0. Its warm-up its own, the cache's file or its tracked twin.
    #
    # qwen4-35b-q4: the same model from a file whose experts are in 4 bits (IQ4_NL) and everything else as the 8-bit
    # file has it, made once from that file by llama.cpp's llama-quantize (docs/qwen4-35b.md, "The experts in 4
    # bits": 7 minutes, 21.7 GB for 38.2). Exact, with the head. An expert is 1.77 MB for 3.34, so VRAM holds about
    # 5,000 of the 10,240 for 2,600 and serves 85 to 90% of a token's picks for 62 to 72%; RAM holds all the others
    # in 16 GB (KEYHOLE_RAM_GB for another amount), and no token reads the drive. On a 600-token reply 98 to 120
    # tok/s for the 8-bit file's 66 to 77; on that file's own text its most likely token is the same at 96.8 to
    # 97.6% of the positions (results/qwen4-35b.md).
    #
    # qwen4-35b-q5km, qwen4-35b-q4km, qwen4-35b-iq4xs, qwen4-35b-q4kxl, qwen4-35b-q5kxl, qwen4-35b-q6kxl: unsloth's UD files of the same model (experts in 4 to 6 bits by
    # file and layer, results/quants.md), each exact to its file, run as qwen4-35b-q4 runs its file: the head's 4-bit
    # copy, a checking run in one piece, 16 GB of RAM, which hold every expert VRAM does not. qwen4-35b-unc-q8:
    # OpenUncensored's 8-bit file itself, run as the 8-bit word runs the stock one. qwen4-35b-swift and the words after
    # it: ukisai's fine-tune Swift-Qwen4-35B-A3B from its files, which are unsloth's recipes (the same tensors in the
    # same packings), each run as the stock word of its packing runs unsloth's file (`like`: qwen4-35b-swift as
    # qwen4-35b-iq4xs, qwen4-35b-swift-exact as qwen4-35b-exact, qwen4-35b-swift-q5km as qwen4-35b-q5km, ...), with the
    # stock model's drafting head and vision part (docs/qwen4-35b.md, "Swift-Qwen4-35B-A3B"). qwen4-35b-q3kxl,
    # qwen4-35b-q2kxl, qwen4-35b-iq2xxs: unsloth's UD files under 4 bits; qwen4-35b-gsq-q3k and the words after it:
    # ISTA-DASLab's GSQ-RCO files of the same model in 2.75 to 4.5 bits a weight (results/quants.md, "The files with
    # packings under 4 bits"). Their experts are in the packings Q2_0, Q2_K, Q3_K and IQ1_S to IQ3_S, by layer; each runs
    # as qwen4-35b-iq4xs runs its own file (`like`), with the stock model's head and vision part, exact to its file as
    # the load takes it: a GSQ-RCO build's tensors in BF16, and the attention's in a K-quant, are computed in Q8_0,
    # which the load says. They are smaller and further from the 8-bit file: for a PC whose VRAM and RAM hold no 4-bit
    # file's experts.
    qwen4-35b-q4 | qwen4-35b-unc | qwen4-35b | qwen4-35b-exact | qwen4-35b-q5km | qwen4-35b-q4km | qwen4-35b-iq4xs | qwen4-35b-q4kxl | qwen4-35b-q5kxl | qwen4-35b-q6kxl | qwen4-35b-q3kxl | qwen4-35b-q2kxl | qwen4-35b-iq2xxs | qwen4-35b-gsq-q3k | qwen4-35b-gsq-q3kxl | qwen4-35b-gsq-q4ks | qwen4-35b-gsq-q3kxxs | qwen4-35b-gsq-iq3xxs | qwen4-35b-gsq-iq3s | qwen4-35b-gsq-q2kxl | qwen4-35b-gsq-iq2s | qwen4-35b-unc-q8 | qwen4-35b-swift | qwen4-35b-swift-exact | qwen4-35b-swift-q5km | qwen4-35b-swift-q4km | qwen4-35b-swift-q4kxl | qwen4-35b-swift-q5kxl | qwen4-35b-swift-q6kxl)
        like=$word
        case $word in qwen4-35b-swift | qwen4-35b-q3kxl | qwen4-35b-q2kxl | qwen4-35b-iq2xxs | qwen4-35b-gsq-*) like=qwen4-35b-iq4xs ;; qwen4-35b-swift-*) like=qwen4-35b-${word#qwen4-35b-swift-} ;; esac
        dir=$models/Qwen4-35B-A3B-GGUF
        head=$dir/mtp-Qwen4-35B-A3B-Q8_0.gguf
        # The 4-bit words draft with the head's 4-bit copy where it has been made (docs/qwen4-35b.md, section 9): a
        # draft step 1.0 to 1.2 ms for 1.7, and 385 experts more in VRAM; the drafts are checked as any.
        case $like in qwen4-35b-q4 | qwen4-35b-unc | qwen4-35b-q5km | qwen4-35b-q4km | qwen4-35b-iq4xs | qwen4-35b-q4kxl | qwen4-35b-q5kxl | qwen4-35b-q6kxl) [ -f "$dir/mtp-Qwen4-35B-A3B-Q4_0.gguf" ] && head=$dir/mtp-Qwen4-35B-A3B-Q4_0.gguf ;; esac
        eyes=$dir/mmproj-F16.gguf
        vision=()
        [ "${KEYHOLE_COMMAND:-chat}" != chat ] && [ -f "$eyes" ] && [ "${KEYHOLE_VISION:-1}" != 0 ] && vision=(--vision "$eyes")
        fast=()
        [ "$like" = qwen4-35b ] && fast=(--no-wait 0)
        [ "${KEYHOLE_HEAD:-1}" != 0 ] && [ -f "$head" ] && fast+=(--head "$head")
        # The exact words with the head: where a reply's text is drawn, its drafts are drawn from its ten most likely tokens and kept
        # by rejection sampling (KEYHOLE_REJECT; results/qwen4-35b.md, "The head's drafts kept by rejection sampling,
        # built"): the reply is distributed as without it, a seed gives another text, and some 2.5% more is written
        # on the same passes. KEYHOLE_REJECT=0: the head's most likely token, kept where the draw takes it. Not
        # tried never waiting, so qwen4-35b stays without it.
        [ "$like" != qwen4-35b ] && [ "${KEYHOLE_HEAD:-1}" != 0 ] && [ -f "$head" ] && export KEYHOLE_REJECT=${KEYHOLE_REJECT:-1}
        # The 4-bit words write up to 8 tokens a pass (7 of them drafts), past the third only while the head's confidence stays at 0.9
        # or above and never while a reply's text is drawn (results/qwen4-35b.md, "Deeper drafts with the head of 2026-12-07"): UD-IQ4_XS wrote
        # the code reply at 220.5 and 216.9 tok/s for 211.5 and 212.4 with three. Their first three drafts need a
        # confidence of 0.5 where the engine's own floors (0.7, 0.8 in drawn text) were set where a draft taken back
        # costs reads from the drive (KEYHOLE_SURE, KEYHOLE_SURE_DRAWN): a reply that thinks 4% faster, the same tokens.
        # They also send into RAM only the logits a pick needs (KEYHOLE_FEW): drawn text 2.5% faster, the same tokens.
        case $like in qwen4-35b-q4 | qwen4-35b-unc | qwen4-35b-q5km | qwen4-35b-q4km | qwen4-35b-iq4xs | qwen4-35b-q4kxl | qwen4-35b-q5kxl | qwen4-35b-q6kxl)
            [ "${KEYHOLE_HEAD:-1}" != 0 ] && [ -f "$head" ] && { fast+=(--draft 8); export KEYHOLE_DEEP=${KEYHOLE_DEEP:-0.9} KEYHOLE_SURE=${KEYHOLE_SURE:-0.5} KEYHOLE_SURE_DRAWN=${KEYHOLE_SURE_DRAWN:-0.5} KEYHOLE_FEW=${KEYHOLE_FEW:-1}; } ;;
        esac
        warm=results/cache/qwen4-35b/warm-wiki-1200.bin
        [ -f "$warm" ] || warm=engine/fixtures/qwen4-35b-warm-wiki-1200.bin
        # The experts' buffers in VRAM not mapped for the CPU (KEYHOLE_BAR=0): mapped, past about 2,900 of this
        # model's experts (9.7 GB) the GPU's experts take twice as long and the code reply is written 28% slower
        # (results/qwen4-35b.md, "VRAM the CPU writes"). KEYHOLE_BAR=1 maps them.
        export KEYHOLE_BAR=${KEYHOLE_BAR:-0}
        # The head's drafts over the vocabulary's first 65,536 tokens and the special ones (KEYHOLE_HEAD_LIST): a
        # draft step reads a quarter of its 508 MB output matrix, 0.9 to 1.0 ms for 1.7; the model checks every
        # draft, so the text is the same. KEYHOLE_HEAD_LIST=0: over all of the vocabulary.
        # The 4-bit words, which are exact: the vocabulary's first 32,768 tokens and up to 4,096 tokens the context
        # comes to hold (KEYHOLE_HEAD_SEEN), since a reply's rarer tokens are mostly ones its context already holds:
        # the shorter list drafts as much and a draft step reads half the rows, 1.5% more written on the code reply
        # and 2.4% deep in a long session, the same text (results/qwen4-35b.md, "The drafting head's list with the
        # tokens the context holds"). KEYHOLE_HEAD_SEEN=0: the list of 65,536 alone, as before.
        list=65536
        case $like in qwen4-35b-q4 | qwen4-35b-unc | qwen4-35b-q5km | qwen4-35b-q4km | qwen4-35b-iq4xs | qwen4-35b-q4kxl | qwen4-35b-q5kxl | qwen4-35b-q6kxl)
            [ "${KEYHOLE_HEAD_SEEN:-4096}" != 0 ] && { list=32768; [ "${KEYHOLE_HEAD_LIST:-$list}" != 0 ] && export KEYHOLE_HEAD_SEEN=${KEYHOLE_HEAD_SEEN:-4096}; } ;;
        esac
        export KEYHOLE_HEAD_LIST=${KEYHOLE_HEAD_LIST:-$list}
        [ "$KEYHOLE_HEAD_LIST" = 0 ] && unset KEYHOLE_HEAD_LIST
        # The embedding table (515 MB) in RAM, as never waiting has it, so that a pass's rows are not read
        # from the drive before its first layer (some 0.15 ms a pass; KEYHOLE_TABLE=0: read from the drive).
        export KEYHOLE_TABLE=${KEYHOLE_TABLE:-1}
        # Past 131,072 positions the attention's keys and values in 16 bits (KEYHOLE_KV16=1), as the app has them: in
        # 32 they would take 10.7 GB at 262,144, more than the weights leave on a 16 GB card. At 120,000 positions 16
        # bits gave the same most likely token at 95.2% of the positions, KL 8.3e-3 (results/qwen4-35b.md).
        [ "${KEYHOLE_CTX:-32768}" -gt 131072 ] && export KEYHOLE_KV16=${KEYHOLE_KV16:-1}
        # Past 131,072 positions too, in the exact modes, the old positions' keys and values in RAM past a cache of
        # 81,920 (KEYHOLE_KVRAM=1; 0: every position's in VRAM): exact, nothing until the context passes the cache, the
        # same experts held in all with more of them in VRAM; a session written at 168 to 175 tok/s from 132,000 to
        # 255,000 tokens on the 4-bit-experts file and 127 to 130 on UD-Q6_K_XL (results/kv-ram.md, "Ported"). The
        # never-waiting word stays without it: its restart was not tried with the cache.
        [ "${KEYHOLE_CTX:-32768}" -gt 131072 ] && [ "$like" != qwen4-35b ] && export KEYHOLE_KVRAM=${KEYHOLE_KVRAM:-1}
        model=$dir/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf ram=24
        if [ "$word" = qwen4-35b-unc ]; then
            # OpenUncensored's copy, made into this layout on this PC (docs/qwen4-35b.md, "An uncensored copy").
            model=$models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf ram=16
            [ -f "$model" ] || { echo "qwen4-35b-unc needs $model: docs/qwen4-35b.md, \"An uncensored copy\", says how it is made from OpenUncensored's 8-bit file" >&2; exit 1; }
            export KEYHOLE_HALVES=${KEYHOLE_HALVES:-0}
        elif [ "$word" = qwen4-35b-q4 ]; then
            model=$dir/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf ram=16
            [ -f "$model" ] || { echo "qwen4-35b-q4 needs the file with the experts in 4 bits, $model: docs/qwen4-35b.md, \"The experts in 4 bits\", says how it is made from the 8-bit file (7 minutes)" >&2; exit 1; }
            # A pass's checking run in one piece (KEYHOLE_HALVES=0): with so few experts left to the CPU, a run in
            # two halves reads the layers' weights twice for nothing (a pass of four 24.0 ms for 28.6).
            export KEYHOLE_HALVES=${KEYHOLE_HALVES:-0}
        elif [ -n "$(case ${like#qwen4-35b-} in q5km | q4km | iq4xs | q4kxl | q5kxl | q6kxl) echo ud ;; esac)" ]; then
            # The XL files with experts of 2.58 MB lock 17 GB: 16 leave some 180 of UD-Q5_K_XL's and UD-Q6_K_XL's experts
            # on the drive (results/quants.md, "The XL files").
            ram=16
            case ${like#qwen4-35b-} in q5km) ud=UD-Q5_K_M ;; q4km) ud=UD-Q4_K_M ;; iq4xs) ud=UD-IQ4_XS ;; q4kxl) ud=UD-Q4_K_XL ;; q5kxl) ud=UD-Q5_K_XL ram=17 ;; q6kxl) ud=UD-Q6_K_XL ram=17 ;; esac
            # Past 131,072 positions a full context's keys take the VRAM of experts, and 16 GB of RAM no longer hold
            # every expert of UD-Q4_K_M and UD-Q4_K_XL that VRAM then lacks: at a full context of 262,144, 1,661 and
            # 1,685 of them were left to the drive and the moves no longer arrived late. 21 GB hold them all with the
            # moves' room (UD-Q4_K_XL wrote 74.1 tok/s for 70.6: results/quants.md, "A context of 262,144 with
            # 16-bit keys"). The files with larger experts were not measured there and keep their amount.
            [ "${KEYHOLE_CTX:-32768}" -gt 131072 ] && case $ud in UD-Q4_K_M | UD-Q4_K_XL) ram=21 ;; esac
            model=$models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-$ud-00001-of-00002.gguf
            # Swift's file of the same recipe, named as unsloth's is without its "UD-"; unsloth's files under 4 bits; and
            # a GSQ-RCO build by its makers' name of it.
            case $word in
                qwen4-35b-swift*) model=$models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-${ud#UD-}-00001-of-00002.gguf ;;
                qwen4-35b-q3kxl) model=$models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf ;;
                qwen4-35b-q2kxl) model=$models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ;;
                qwen4-35b-iq2xxs) model=$models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf ;;
                qwen4-35b-gsq-*)
                    case ${word#qwen4-35b-gsq-} in q3k) gsq=Q3_K ;; q3kxl) gsq=Q3_K_XL ;; q4ks) gsq=Q4_K_S ;; q3kxxs) gsq=Q3_K_XXS ;; iq3xxs) gsq=IQ3_XXS ;; iq3s) gsq=IQ3_S ;; q2kxl) gsq=Q2_K_XL ;; iq2s) gsq=IQ2_S ;; esac
                    model=$models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-$gsq-00001-of-00002.gguf ;;
            esac
            export KEYHOLE_HALVES=${KEYHOLE_HALVES:-0}
        else
            [ "$word" = qwen4-35b-unc-q8 ] && model=$models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0.gguf
            [ "$word" = qwen4-35b-swift-exact ] && model=$models/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
            # The 8-bit file: the GPU waits for the CPU's experts in every layer, and reads the next layer's weights
            # into its cache meanwhile (KEYHOLE_WARM=64, which a model with the head does not have by itself, and
            # with which a checking run goes in one piece): a pass 3 to 4 ms shorter.
            export KEYHOLE_WARM=${KEYHOLE_WARM:-64}
        fi
        # The files in 4 and 5 bits: the GPU's cache warm-up only in the runs where the CPU computes a fifth of the picks
        # or more, as a long context leaves it (KEYHOLE_WARM=share; results/qwen4-35b.md, "The cache warm-up where VRAM
        # holds few experts"). The 8-bit files have theirs set above.
        export KEYHOLE_WARM=${KEYHOLE_WARM:-share}
        # A LoRA adapter made for Flash-Next (KEYHOLE_LORA, such as the Swift adapter) does not fit this model's
        # tensors, which are 2,048 wide where Flash-Next's are 2,560; the engine would refuse to load. It is left out.
        case "${KEYHOLE_LORA:-}" in *Flash-Next*) echo "KEYHOLE_LORA names an adapter for Flash-Next: not used with Qwen4-35B-A3B" >&2; unset KEYHOLE_LORA ;; esac
        set -- "$model" "$warm" --ctx "${KEYHOLE_CTX:-32768}" --ram-gb "${KEYHOLE_RAM_GB:-$ram}" "${fast[@]}" "${vision[@]}" "$@" ;;
    # own: a model file of one's own, as the app's "Use own model" starts it (app/engine/modes.mjs, `ownPlan`), exact.
    # KEYHOLE_OWN_MODEL: the model's GGUF file (its first part, where it is split). KEYHOLE_OWN_PLE: the n-gram (engram,
    # PLE) table's file, for a fine-tune's file that leaves it out (`--ple`: a file of the table alone, unsloth's
    # engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file, or the -00002-of-00002.gguf part of unsloth's split files).
    # KEYHOLE_OWN_MTP: the drafting head, `default` (the engine takes the first mtp-*.gguf beside the model or in the
    # folders beside its folder that fits it, else the head in the model's file, else none), `off`, or a head's file; a
    # head that does not fit is said in the log and the model writes without it. KEYHOLE_OWN_VISION: a vision file,
    # served. KEYHOLE_OWN_NAME: the model's id the server gives (`--name`; unset, the file's name). KEYHOLE_OWN_FAMILY:
    # Qwen4-35B-A3B or Qwen3.8-Flash-Next, for its warm-up, RAM and switches; unset, the engine's `inspect` says it from
    # the file's header (Qwen4-35B-A3B where it cannot). Qwen4-35B-A3B's switches are its 4-bit words' above; Flash-Next's
    # its words'. KEYHOLE_HEAD=0 starts it without a head, as for every word.
    own)
        model=${KEYHOLE_OWN_MODEL:-}
        [ -f "$model" ] || { echo "own needs KEYHOLE_OWN_MODEL, the model's GGUF file (its first part, where it is split)${model:+: there is no $model}" >&2; exit 1; }
        family=${KEYHOLE_OWN_FAMILY:-}
        if [ -z "$family" ]; then
            for look in bin/keyhole-engine.exe engine/target/release/keyhole-engine.exe; do
                [ -f "$look" ] && { case "$("$look" inspect "$model" --json 2>/dev/null)" in *'"family":"Qwen3.8-Flash-Next"'*) family=Qwen3.8-Flash-Next ;; esac; break; }
            done
        fi
        family=${family:-Qwen4-35B-A3B}
        mtp=${KEYHOLE_OWN_MTP:-default}
        case $mtp in default) fast=(--mtp default) ;; off) fast=(--no-mtp) ;; *) fast=(--mtp "$mtp") ;; esac
        [ "${KEYHOLE_HEAD:-1}" = 0 ] && fast=(--no-mtp)
        ple=()
        [ -n "${KEYHOLE_OWN_PLE:-}" ] && ple=(--ple "$KEYHOLE_OWN_PLE")
        vision=() name=()
        [ "${KEYHOLE_COMMAND:-chat}" != chat ] && [ -n "${KEYHOLE_OWN_VISION:-}" ] && [ -f "$KEYHOLE_OWN_VISION" ] && [ "${KEYHOLE_VISION:-1}" != 0 ] && vision=(--vision "$KEYHOLE_OWN_VISION")
        [ "${KEYHOLE_COMMAND:-chat}" != chat ] && { n=${KEYHOLE_OWN_NAME:-$(basename "$model")}; n=${n%.gguf_file}; n=${n%.gguf}; [[ $n =~ -[0-9]{5}-of-[0-9]{5}$ ]] && n=${n%-*-of-*}; name=(--name "$n"); }
        if [ "$family" = Qwen3.8-Flash-Next ]; then
            ram=24
            export KEYHOLE_MMA=${KEYHOLE_MMA:-0}
            warm=results/cache/qwen-engine/warm-wiki-1200.bin
            [ -f "$warm" ] || warm=engine/fixtures/qwen-warm-wiki-1200.bin
        else
            ram=16
            [ "${fast[0]}" = --mtp ] && export KEYHOLE_REJECT=${KEYHOLE_REJECT:-1} KEYHOLE_HEAD_LIST=${KEYHOLE_HEAD_LIST:-65536}
            [ "${KEYHOLE_HEAD_LIST:-}" = 0 ] && unset KEYHOLE_HEAD_LIST
            export KEYHOLE_BAR=${KEYHOLE_BAR:-0} KEYHOLE_TABLE=${KEYHOLE_TABLE:-1} KEYHOLE_HALVES=${KEYHOLE_HALVES:-0} KEYHOLE_WARM=${KEYHOLE_WARM:-share}
            [ "${KEYHOLE_CTX:-32768}" -gt 131072 ] && export KEYHOLE_KV16=${KEYHOLE_KV16:-1} KEYHOLE_KVRAM=${KEYHOLE_KVRAM:-1}
            warm=results/cache/qwen4-35b/warm-wiki-1200.bin
            [ -f "$warm" ] || warm=engine/fixtures/qwen4-35b-warm-wiki-1200.bin
        fi
        set -- "$model" "$warm" --ctx "${KEYHOLE_CTX:-32768}" --ram-gb "${KEYHOLE_RAM_GB:-$ram}" "${ple[@]}" "${fast[@]}" "${vision[@]}" "${name[@]}" "$@" ;;
esac
# Conversations parked in RAM (KEYHOLE_PARK=2; 0: none) where the engine can park: the exact words, where nothing is
# shed (KEYHOLE_SHED). A program that sends requests of another conversation between its own (Claude Code's side
# requests, VS Code's) then finds its conversation again in about a second, where the engine read it again from where
# the two part (results/park.md: two conversations interleaved, 29 to 31 s at the client for 114 to 118). The same
# bits. With the old positions' keys in RAM (KEYHOLE_KVRAM, which the exact words of Qwen4-35B-A3B set past 131,072)
# the VRAM cache's slots and the RAM pools' blocks are parked too. The app's table (app/engine/modes.mjs, `parkVars`)
# has the same rule.
case $word in
    qwen | qwen-lean | qwen-fixed8 | qwen4-35b) ;;
    *) [ "${KEYHOLE_SHED:-0}" = 0 ] && export KEYHOLE_PARK=${KEYHOLE_PARK:-2} ;;
esac
# With KEYHOLE_DRY set: what would run, and nothing is run (no rig is taken, no model is read).
if [ -n "${KEYHOLE_DRY:-}" ]; then
    echo "$engine ${KEYHOLE_COMMAND:-chat} $*"
    exit
fi
if [ -n "${KEYHOLE_RIG_HELD:-}" ]; then
    exec "$engine" "${KEYHOLE_COMMAND:-chat}" "$@"
fi
# The rig's lock and queue are in .git, where every worktree of a checkout finds the same ones. A tree that is
# no git checkout (downloaded as an archive) has none: there they go under results/cache, beside the scripts,
# which git ignores. (Without this they went to /rig.lock and /rig.queue, in Git Bash's own folder.)
shared="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
[ -n "$shared" ] || { shared="$PWD/results/cache"; mkdir -p "$shared"; }
lock="$shared/rig.lock"
ticket="$shared/rig.queue/$(date +%s%N).owner"
mkdir -p "$shared/rig.queue"
trap 'rm -f "$ticket"' EXIT
trap 'exit 130' INT TERM HUP
echo "waiting for the rig: another job may be running, 3 minutes at most ..." >&2
[ -f "$lock/who" ] && echo "  held by: $(cat "$lock/who" 2>/dev/null)" >&2
until [ "$shared/rig.queue/$(ls "$shared/rig.queue" | head -n 1)" = "$ticket" ] && mkdir "$lock" 2>/dev/null; do
    touch "$ticket"
    # As rig.sh does, so that a launch never waits behind what is gone when no other job comes to clear it:
    # a ticket nobody has touched for 3 minutes belongs to a waiter that is gone, and a lock nobody has touched
    # for 12 minutes to a holder that died without freeing it (a session keeps its own lock fresh, below).
    find "$shared/rig.queue" -type f -mmin +3 -delete 2>/dev/null
    if [ -n "$(find "$lock" -maxdepth 0 -mmin +12 2>/dev/null)" ]; then
        echo "  clearing a lock left behind by: $(cat "$lock/who" 2>/dev/null)" >&2
        rm -f "$lock/who"; rmdir "$lock" 2>/dev/null
    fi
    sleep 0.3
done
trap 'rm -rf "$lock"; rm -f "$ticket"' EXIT
rm -f "$ticket"
what=${KEYHOLE_COMMAND:-chat} # serve.sh sets it to serve
echo "owner, since $(date +%H:%M:%S): $what" > "$lock/who"
# rig.sh clears a lock that nobody has touched for 12 minutes: keep this one fresh while it lasts. `touch -c`
# makes nothing: when the lock went between the test and the touch, a plain touch left an empty FILE of its
# name, and every job's mkdir failed on it for 12 minutes (seen after a session of seconds, 2026-11-26).
(while [ -f "$lock/who" ] && grep -q '^owner' "$lock/who"; do touch -c "$lock"; sleep 30; done) < /dev/null > /dev/null 2>&1 &
"$engine" "$what" "$@"
