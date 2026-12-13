#!/usr/bin/env bash
# A against B on the same prompt, back to back, ROUNDS times in the order A B B A (so that a warm
# drive or a hot card favors neither): the prompt's and the reply's tok/s of each run, and whether
# B's reply is A's, word for word. The most likely token every time (no --temperature), so two
# builds that compute the same numbers write the same reply.
#
#   A=path/to/main/keyhole-engine.exe B=path/to/branch/keyhole-engine.exe \
#   MODEL=path/to/Qwen4-35B-A3B-UD-IQ4_XS.gguf WARM=path/to/warm.bin PROMPT=path/to/prompt.bin \
#   [A_ENV="KEYHOLE_KV16=1"] [B_ENV="KEYHOLE_KV8=1"] [ARGS="--ctx 262144 --batch 1024 --ram-gb 16"] \
#   [TOKENS=200] [ROUNDS=2] [OUT=ab-out] bash results/strata/ab.sh
#
# ENV (both runs, before A_ENV and B_ENV): the switches of your usual launch, e.g.
#   ENV="KEYHOLE_KVRAM=1 KEYHOLE_KV16=1 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share"
# With SAVE=1, A's first run keeps its logits (--save) and every B run follows them (--follow):
# B then writes A's tokens and prints how far its logits are from A's at each (same most likely
# token share, mean KL). SAVE=1 keeps every token's logits whole, which costs a little speed, so
# time without it and measure the distance with it, in a second call.
set -u
: "${A:?A=the engine of main}" "${B:?B=the engine of the branch}" "${MODEL:?MODEL=the gguf}" "${WARM:?WARM=the warm file}" "${PROMPT:?PROMPT=the tokens of a prompt (.bin)}"
ENV=${ENV:-}; A_ENV=${A_ENV:-}; B_ENV=${B_ENV:-}; ARGS=${ARGS:-}
TOKENS=${TOKENS:-200}; ROUNDS=${ROUNDS:-2}; OUT=${OUT:-ab-out}; SAVE=${SAVE:-0}
mkdir -p "$OUT"
run() { # which, round
    local which=$1 r=$2 exe envs follow=()
    if [ "$which" = A ]; then exe=$A; envs="$ENV $A_ENV"; else exe=$B; envs="$ENV $B_ENV"; fi
    if [ "$SAVE" = 1 ]; then
        if [ "$which" = A ] && [ ! -f "$OUT/A.kept" ]; then follow=(--save "$OUT/A.kept"); fi
        if [ "$which" = B ]; then follow=(--follow "$OUT/A.kept"); fi
    fi
    echo "== $which, round $r: $envs $exe run ... $ARGS --tokens $TOKENS ${follow[*]}"
    env KEYHOLE_TIMES=1 $envs "$exe" run "$MODEL" "$WARM" "$PROMPT" --tokens "$TOKENS" $ARGS "${follow[@]}" > "$OUT/$which-$r.txt" 2>&1
    grep -E "^(prompt|written): |against the kept run" "$OUT/$which-$r.txt" | sed 's/^/   /'
    # The reply's text: between "--- written" and the closing "---".
    awk '/^--- written$/{on=1; next} on && /^---$/{exit} on' "$OUT/$which-$r.txt" > "$OUT/$which-$r.reply"
}
for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then run A "$r"; run B "$r"; else run B "$r"; run A "$r"; fi
done
echo "== the replies"
for r in $(seq 1 "$ROUNDS"); do
    if cmp -s "$OUT/A-1.reply" "$OUT/B-$r.reply"; then echo "   B round $r: the same reply as A's, word for word"; else echo "   B round $r: NOT A's reply (diff $OUT/A-1.reply $OUT/B-$r.reply)"; fi
    if [ "$r" -gt 1 ] && ! cmp -s "$OUT/A-1.reply" "$OUT/A-$r.reply"; then echo "   A round $r: not A round 1's reply: the runs are not repeatable here, so the comparison says little"; fi
done
[ "$SAVE" = 1 ] && echo "   (with SAVE=1, B writes A's tokens: compare the KL lines, not the replies)"
echo "== the mean tok/s"
for which in A B; do
    for what in prompt written; do
        grep -h "^$what: " "$OUT/$which"-*.txt | sed -E 's/.*= ([0-9.]+) tok\/s.*/\1/' | awk -v w="$which" -v k="$what" '{s+=$1; n++} END {if (n) printf "   %s %s: %.2f tok/s over %d runs\n", w, k, s/n, n}'
    done
done
