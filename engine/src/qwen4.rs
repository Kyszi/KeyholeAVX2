//! Qwen3.8-Flash-Next (`qwen4exp`), as docs/qwen4exp.md writes it down: the code follows its
//! sections, names and order, so that a correction there lands in one place here.
//!
//! All fixed weights are in VRAM, loaded once (4.6 GB). Every layer runs on the GPU
//! (qwen4_kernels.rs) up to the experts' input h′ and the router's picks, and the state stays
//! there: the linear-attention layers' matrices S and convolution windows, the n-gram layer's
//! history, the attention layers' keys and values. The CPU reads each token's embedding row and
//! its 16 n-gram rows, which depend on the tokens alone: the embedding before the token starts,
//! the n-gram rows while a step's first layer runs, as the second layer is the one that takes
//! them (`rows_ask`, `cpu_part`); a batch's piece reads both before it starts.
//!
//! The routed experts are in three tiers (results/archive/engine.md): in VRAM a hot set, as
//! many of the experts a recorded warm-up used most as the VRAM left beside the rest holds,
//! computed by the GPU (kernels::gate_up_iq4nl and down_iq4nl, per position, or for the experts
//! of the model's 8-bit file, Q8_0, gate_up_q8 and down_q8; a long piece of a batch by expert,
//! below); in RAM the
//! experts the warm-up used last and then the most worthy of those used since (store.rs: by
//! worth, which counts uses and how long ago; `--keep lru`: those used lately), computed by the CPU
//! (cpu::experts_many); the rest read from the SSD when a token needs them, and waited for:
//! exact. A step moves a few into VRAM and a batch many (both below).
//!
//! Never waiting (`no_wait`, results/archive/engine.md section 6), a step's router picks
//! among the experts VRAM and RAM hold (RAM from the moment a read starts), through a mask per
//! layer the CPU writes at the end of its part of the layer before and the GPU copies in before
//! the router runs. What stands in for a wanted expert that neither holds is `stand`'s rule,
//! and the `wait` heaviest of a layer's wanted are waited for instead, each only if its weight
//! among the wanted is at least `share` (0: whatever its weight; qwen4_kernels.rs PICK).
//! An expert wanted and not held is read into RAM the `wanted`-th time, behind the layer's own
//! reads, and is held from then on. Which expert leaves RAM follows from the calls alone, so the
//! same tokens give the same picks on every run. A batch still routes exactly and waits.
//!
//! After an error half way through a step or batch the sequence is neither what it was nor what
//! it was to become: every step and batch then refuses, until `rewind` or `restart` starts it
//! over.
//!
//! For whoever goes on with this (what the code does not say by itself):
//! - Why a step and a batch hand off differently. A step's GPU work is one submission, made
//!   during the step before (`Qwen4::ahead`), and the GPU and the CPU meet through events and
//!   RAM both keep mapped: the GPU waits inside the submission for each layer's
//!   CPU sum, so no submission or readback sits between layers. Between two submissions this GPU
//!   spends some 49 µs whatever the CPU does (`kbench gaps`), so a submission a layer, as a step
//!   was sent before, cost a written token of a model the engine ran then 2.2 ms of 9.1 (results/archive/ornith.md, "One
//!   submission a step"). A run the step before did not make (the first step after a prompt, a
//!   run of several positions, another mode) still goes a layer a submission, each layer's GPU
//!   work submitted before the CPU's part of the layer before. A batch reads its picks and h′
//!   back with `Gpu::read` and submits again, 48 round trips a call (some 24 ms; measured as the
//!   batch's GPU and hand-offs
//!   a call against `timing --batch N`), because a layer's CPU work there depends on what was
//!   read back (the moves, the grouping by expert). A run of up to SHORT positions has no such
//!   need and goes as a step does (`step_inner`), its positions' outputs computed at once: of
//!   the GPU and the hand-offs a run of 4 takes 24 ms and one of 8 26 ms, where a batch's piece
//!   took 52 and 56 and four steps take 62 (the prose prompt, hot set pinned and still). Its
//!   products have a kernel of their own, a row and k::TB positions a workgroup
//!   (`Product::short`): with the batch's, which computes eight positions for a run's two on
//!   an eighth of a step's workgroups, a run of 2 took 20.8 ms and one of 4 22.8 after the
//!   kernel study's two rewrites; with its own, 16.4 and 18.8 (the same prompt and flags,
//!   `--batch 2` and `4`, the two engines in turn in one job).
//! - Where a step's time goes: `run` with KEYHOLE_TIMES=1 says, on the GPU's clock (Vulkan
//!   timestamps around each layer's parts) and on the CPU's. The code reply, exact, 250 tokens,
//!   ms a token. The GPU: the layers up to their picks 14.9, their shared and VRAM experts 4.4
//!   (41 µs a layer and 8.0 µs a VRAM expert: what `timing` says the kernels take alone), idle
//!   until the CPU's sums 25.1 (never waiting 8.1), the output 1.3. The CPU: encoding and
//!   submitting 4.1 (it is never late: no layer's picks were there before it asked), idle until
//!   the picks 12.6, the experts that are there 8.0 (33 µs a call, the workers' wake-up, and
//!   44.5 µs an expert), waiting for reads 17.6, the rest 2.3. So a step is the GPU's layers,
//!   then the CPU's experts and the drive, one after the other 48 times; a VRAM expert is cheap.
//!   Of the GPU's 14.9 the Q8_0 products are 8.4, at 489 GB/s of a card whose memory is rated 576:
//!   the fixed weights' bytes are the floor. Tried and dropped: not zeroing the kernels'
//!   workgroup memory (16.82 ms for 16.94 a position, `timing`); a step's products with RB rows
//!   a workgroup (the IQ4_NL ones 2.87 ms for 1.10); the picks' ranks as sums of vec4 (1.69 ms
//!   for 1.32). The output matrix in two steps, 4 bits then the exact rows of the candidates,
//!   was not built: the 4-bit kernels read 240 to 300 GB/s where Q8_0 reads 524, so half the
//!   bytes take as long, and the copy would take 129 experts' VRAM.
//! - Traps. The products' bits: left to it, the GPU's compiler contracts multiplies and adds
//!   differently in a kernel of several rows or positions than in one of one, so a batch stopped
//!   giving a step's numbers (position 6 of 8 differed); every product's multiply-add is now an
//!   explicit fma (qwen4_kernels.rs DOT4) and a batch kernel and a step kernel agree to the bit
//!   (a test). Any new kernel that should agree with another needs the same. The products'
//!   walk offsets rows (kernels::Q8's lesson: rows at one offset ran at a third of the speed),
//!   which is why a batch workgroup's rows are PERIOD apart. wgpu drops a binding a shader does
//!   not use from the pipeline's layout, so a bind group with it fails validation. A binding's
//!   offset is a multiple of 256 on this card (MASKS). WGSL has no tuples (`let (a, b) =`).
//!   `Store::get` hands out RAM that stays valid only until the store's next call: compute
//!   before prefetching more. The hot set follows free VRAM, so the hash of an exact run moves
//!   with it unless --vram-gb pins it (two loads an expert apart give a KL of 5e-13). And it
//!   pins only while VRAM has room for all it asks for: at a context of 32,768 with batches of
//!   1,354 that is 7.08 GB, so `--vram-gb 9`, the 46-token gates' pin, pins nothing there (two
//!   loads in a row held 2,564 and 2,563 experts, and differed from the batch's layer 38 on);
//!   the commands say when a pin does not hold (`open`). With one that holds, an exact run and a
//!   run that never waits repeat to the bit, a batch with its moves and 250 steps (four runs and
//!   two). To find where two runs part: KEYHOLE_TRACE=FILE writes, for every layer of every
//!   batch and step, hashes of h′, the picks, the CPU's sum, and for a batch of where the layer's
//!   experts are; then of the logits. `cmp` two runs' files. A step's line ends with its picks
//!   and their weights: runs whose experts are in other places differ in every hash, and part
//!   for good only where a pick differs (lab/qparts.py); if it has the other's weight to the digits
//!   shown, at a tie. The code reply has one (position 1,556, layer 27: expert 98 or 490, at
//!   0.070063 either way): exact runs on either side of it agree on the most likely token at
//!   247 of its 249 positions.
//! - The SSD's part of an exact step is the drive's, not the schedule's. A layer's missing
//!   experts are asked for the moment its picks are known and computed last (`cpu_part`), and
//!   the picks are handed over before the shared expert runs. What is left: 0.23 + 0.47 n ms
//!   for a layer that misses n experts (`ssdprobe MODEL one each2 each3`: 4 GB/s for one
//!   expert, 5.8 for ten; the store itself takes 5 µs to report a read), 24 to 33 misses a
//!   token. Tried and dropped, their code and numbers in commit 3d06bc9: reading ahead what the
//!   next layers' routers rank first on this layer's h′ (that finds 62% of the next layer's
//!   ten, but of the experts it names that RAM lacks only 18 to 31% are then picked: slower);
//!   an expert in one read instead of three (0.77 ms for 0.70), or in more pieces (the same);
//!   other rules for what leaves RAM (at best 10% fewer misses, lab/qram.py; the one needed
//!   furthest ahead, which nobody knows, 60% fewer).
//! - Provisional: the attention is one workgroup per head and position (slow at thousands of
//!   positions); a piece of fewer than `long` positions re-reads its VRAM experts' weights for
//!   every position; never waiting reads nothing ahead within a token (--no-wait above 0; its
//!   steps move 8 experts a token, below); the 25 (AGAIN) and the keep rule were measured on another model (results/archive/engine.md), not
//!   here; RECORDED and MAX are round numbers.
//!
//! The kernels take a run of positions. `step` runs one token: the GPU computes a layer up to
//! the picks, then the picked experts it holds; the CPU, meanwhile, those it does not. The
//! hand-off: memory that both keep mapped and two events per layer, the whole step in
//! one submission that waits for each layer's CPU part on the GPU (above): the picks' kernel
//! writes into RAM (`Layer::hand`), the CPU into VRAM where the card lets it (`cpu_bar`), and
//! neither way is copied by the GPU (qwen4/encode.rs `encode_layer`, `encode_join`). The two sums meet in
//! the next layer's first kernel. `batch` runs the tokens of a prompt
//! layer by layer, all positions at once: the fixed weights are read once
//! for all of them, the linear attention walks them in order inside its kernels, and each expert
//! the CPU computes is read from RAM once for all the positions that picked it. The same kernels
//! give each position the same operations in the same order either way, and the CPU's experts
//! are cpu::experts to the bit, so a batch gives a step's numbers to the bit when every expert
//! is where it was for the step (`still`; `engine verify --batch N --still`).
//!
//! The VRAM experts and the context share memory (`open_with`, `make_room`). A position's keys
//! and values are 49 of the 52 KB of VRAM it takes, in 24 buffers (twelve attention layers'
//! keys, and their values), and a context fills slowly. So each of those buffers also holds
//! the VRAM experts of two MoE layers, in slots of an expert each from the slot the keys have
//! reached on: an expert is 1,350 positions of a buffer (2,700 with KEYHOLE_KV16). The load
//! fills every slot the budget allows; when the keys reach the next slot, every 1,350
//! positions, each buffer's least worthy expert leaves VRAM and the one in the keys' way
//! takes its slot. Nothing is allocated or freed after the load, and no kernel knows of it:
//! keys are filed by position and experts read by slot, both from the buffer's first byte.
//! At a full context VRAM holds what a load that took the whole context's room at once
//! would, less a slot's rounding (at most one expert a buffer). Which experts are in VRAM
//! does not change exact mode's picks; its bits follow them as they follow the moves. When a
//! context starts again at position 0 (a server's prompt read from zero once the client
//! compacts or clears), the keys' room goes back to a batch's and each buffer gets back as
//! many experts as it had lost, the ones of its layers that RAM holds and that were used most
//! lately (`come_back`).
//!
//! The batch's rows lent (KEYHOLE_LEND=N in the environment, read where a command asks for
//! pieces of LEND_FROM positions or more; off unless set). A batch's rows take some 0.6 MB of
//! VRAM a position, so rows for long pieces take the room of experts for good, which every
//! written token pays for, while a long prompt reads faster in long pieces (results/qwen-read.md).
//! Lent, the rows are made for N positions, all on one block of VRAM (`lay_out`), and the
//! slots of the block that lie wholly in the rows' part for positions past LEND_FROM (its holes)
//! hold experts: the block is one more home after the shared buffers, of whole layers whose
//! VRAM experts fill the holes (`lenders`). While no piece of more than LEND_FROM positions
//! runs, those are VRAM experts like any other. A longer piece first empties the holes
//! (`lend_out`): its experts leave VRAM as the keys' leavers do, read back into RAM behind; the
//! first token written after it fills them again from RAM (`lend_back`). To wgpu the rows and
//! the experts' home are buffers of their own on the same memory (Gpu::alias), so it orders
//! nothing between them: a barrier comes at each change of hands. The kernels check no index:
//! every run asserts the rows' room (`rows_room`), and `lent_right` that no expert of the block
//! lies where a run may write. Without the variable none of it is made. The block's experts' home
//! is one buffer, so N is bounded by the largest binding: on a card that binds 2^31 - 1 bytes, as
//! the one measured does, some 3,480 positions (4,096 stops the load and says so).
//!
//! A step's moves (`trade`, tiers::trades): once a
//! token's layers are done and while the GPU computes its output, in the `moves` layers
//! (--moves; 2, never waiting 8) where it gains most the token's pick in RAM that was used
//! most lately takes the place of the layer's VRAM expert used least lately, if it leads by
//! more than two uses.
//! The one that comes is packed from RAM into memory the GPU copies from, behind the output
//! and before the next token (0.13 ms of the CPU a move); the one that leaves is read back
//! into RAM, not waited for: left out of memory it came back as a read waited for often
//! enough to undo the gain. It is asked for once the next run's rows are (`left`): asked for at
//! once, eight leavers held the drive while the next token read its rows (the drive's part of
//! a token that never waits 3.0 ms for 1.0; now 1.6). Its bytes do not come from the drive
//! (`back`, unless KEYHOLE_BACK=0): the GPU copies it, as VRAM holds it, into mapped RAM
//! before the one that comes takes its slot, and the store puts it into the slot its read
//! would have taken (`Store::prefetch_from`), in the file's layout, while the CPU waits for the
//! next token's picks (`cpu_part`). RAM holds what it held with the read, so the text is the
//! same; the drive, busy 96% of a written token, reads a quarter less (the code reply 37.5 to
//! 39.8 tok/s for 41.4 to 42.9, waiting for reads 3.0 to 4.0 ms a token for 1.2 to 1.5;
//! results/qwen-kernels.md, the fifth pass). An exact run with moves keeps the lab's picks, and its bits
//! follow where each expert is: the gates run `--still`. Followed token by token over the two
//! replies of record with the hot set pinned (2,350 experts), 0 and 2 moves a token: the
//! picks in VRAM 60.6 and 63.8% of all (code), 40.1 and 47.8% (prose), the GPU's and the
//! CPU's parts together 28.9 and 28.0 ms, 30.6 and 29.0; 21.6 and 23.4 tok/s, 22.6 and 23.2,
//! of which the drive's part, 13 to 18 ms from run to run, decides more than the moves. 1 and
//! 4 moves gave 28.2 and 27.9 ms, 29.6 and 28.7. More than 2 gain an exact step nothing: the
//! five requests of `lab/session.sh qwen-exact short` wrote at 15.0 to 17.4 tok/s at 0, 2 and
//! 4 moves, the reply's text deciding more than the moves, and at 8 slower on every request
//! of the same text (14.5 for 15.0 and 15.5): each leaver is one more read on a drive that the
//! token waits for.
//!
//! Never waiting, a step moves 8. What VRAM holds when a reply starts is what the prompt
//! before it left, a tool's result as often as not, and while the reply is written nothing
//! else corrects it: on the replies of record VRAM serves 62% of a written token's picks
//! before any move, in a session 40%. The eight requests of `lab/session.sh qwen session`,
//! one run each at 0, 4 and 8 moves a token: VRAM served 40.1, 47.4 and 49.7% of the written
//! picks, the session wrote at 25.7, 26.5 and 27.3 tok/s (2 moves: 44.9% and 25.9; 16, with
//! the leavers still asked for at once: 52.4% for 8's 52.9 and 24.9 tok/s for 26.8), read its
//! prompts in the same 43 to 44 s, and stood in for 9.8, 9.6 and 8.9% of the written picks.
//! That is 2.3 ms of a token's 38.9 for ten points of the picks: what the share is worth
//! (a pick 8 us in VRAM, 47 on the CPU), no more. On the replies of record, where the moves
//! have less to correct, 0 and 8 moves: code 32.0 and 32.6 tok/s with VRAM at 62.3 and 67.5%,
//! the same most likely token as exact at 244 and 240 of 249 positions, KL 1.51e-2 and 1.58e-2
//! to 1.98e-2 (it changes that much with what else memory holds: 4 moves gave 1.91e-2, 2 gave
//! 1.68e-2), 5.3 and 5.6% of the picks not held; prose 29.3 and 30.6 tok/s, 41.9 and 57.8%,
//! 233 and 233 of 249, 2.64e-2 and 2.71e-2, 5.6 and 5.6%. Two runs with 8 moves give the same
//! trace.
//!
//! The moves that arrive late (moves.rs `Late`; KEYHOLE_LATE=0: as above). Where RAM holds every
//! expert VRAM lacks (Qwen4-35B-A3B's 4-bit-experts file at 16 GB), a pass waited for its moves:
//! for the packer and the copy engine before its checking run, and in a pass of one position
//! for the packing behind its output (on the chat prompt of 10,000 tokens, 600 written: 0.3 to
//! 0.5 ms a pass at 2 moves a step, about a millisecond at 8). Now a call of `trade` settles its
//! moves where it did, the one that leaves VRAM leaves at once, and the one that comes stays
//! RAM's, pinned there, while a thread of its own packs it over the pool once the next run's
//! layers are done (while the GPU computes the output and the head drafts the next pass, when
//! the CPU's experts do not run) and the copy engine copies it into the slot the other left. It
//! becomes VRAM's at the start of the second run of the model after the run whose picks moved
//! it, one run later than before and whatever the copies took: a run waits there for a copy that
//! is late, so the hot set at each token follows from the tokens alone. A step then moves up to
//! LATE_MOVES (8) in exact mode too: with RAM holding every expert, none that leaves is read
//! from the drive again. Elsewhere (Flash-Next, the 8-bit file, a small RAM) the moves are as
//! above. Replayed (the passes' sizes as the engine wrote them), arriving a pass later costs
//! VRAM 0.2 to 1.0 points of the written picks. Measured on the chat prompt (600 tokens written,
//! the head, one run each beside main's build in the same job): the most likely token, 5,388
//! experts in VRAM 112.90 tok/s for 107.84 (RAM computed 8.0% of the picks for 11.9%), 3,955
//! 100.30 for 92.44 (13.4% for 20.1%), 2,825 104.98 for 94.67 (18.0% for 27.4%); drawn as the
//! server draws, 5,388 141.94 for 142.05 (11.0% for 11.7%: that reply gains little from moves),
//! 3,955 107.30 for 99.38 (13.5% for 23.4%). A pass of one position drafts 0.08 to 0.10 ms for
//! 0.36 to 0.47 and spends 1.06 to 1.10 ms after its layers for 1.42 to 1.51. Where an expert
//! is computed moves the last bits and no pick (the gates without `--still`).
//!
//! Where they arrive late the layers whose experts share a buffer also trade with each other (moves.rs `Rule`;
//! KEYHOLE_TRADES=own: as above): a slot serves any of them, and a layer no longer keeps for good the number of
//! experts in VRAM that the load's warm-up text gave it. KEYHOLE_TRADES=back: the positions a pass takes back count
//! as uses too and may move, a use fades to half in 64 tokens for 32, one that comes leads by four uses for two, and
//! up to 16 a position and two a layer move for 8 and one: a third to a half fewer moves for about as many picks in
//! VRAM, which pays where VRAM holds few experts.
//!
//! A batch's moves and reads (results/archive/engine.md sections 11
//! and 14). Once a layer's picks are known for every position, the experts the batch picked
//! most that VRAM lacks trade places with the ones of the layer VRAM holds that it picked
//! least, while the first leads by more than two picks (tiers::bulk). A move is made before
//! the layer's experts are computed, so that the GPU computes the newcomer for the batch (the
//! picks run again for the new places), if the one that leaves is picked by none of the
//! positions or by AGAIN fewer; otherwise once the layer is computed, as the CPU would have to
//! read the one that left from the SSD at once. The one that came leaves RAM, the one that left
//! memory. RAM gives room first to the experts of the layers the batch is done with, but for
//! the ones each picked most, which stay for what follows; then to those of the layers furthest
//! ahead. The CPU computes what RAM holds while the SSD reads what it lacks, then those CHUNK
//! at a time as they arrive; behind them the SSD reads ahead the next layer's first guess of
//! each position (the next layer's router on this layer's h′, on the GPU).
//!
//! Where the moves arrive late (moves.rs `Late`), those made once the layer is computed by a
//! piece alone or by a pair's second piece arrive late too (`move_up_late`;
//! KEYHOLE_LATE_PROMPTS=0: as above): the one that leaves VRAM leaves the tables then, the one
//! that comes stays RAM's, pinned, and the moves' thread packs it once the GPU is done with the
//! layer (two layers on) and the copy engine copies it into its slot, not the main thread over
//! the pool and wgpu's queue. No piece uses the layer before the next one begins, and they
//! arrive before it (or before the next run of the model, or the next step's moves are
//! settled): every use of the layer finds VRAM holding what it held, so the read and the reply
//! keep their bits. A pair's first piece makes them at once, as its second uses the layer next.
//!
//! What a prompt's piece may take from VRAM: a piece trades by its own counts, and what the
//! model then writes is of another kind than what it just read (a tool's result, a file), so a
//! reply started with the piece's experts in VRAM and not its own. The engine therefore counts
//! each expert's uses by written tokens (`written`: a `step`, not a prompt's run), and in a
//! piece's trades an expert that written tokens used outranks every expert they did not,
//! whatever the piece's counts (`standing`): the piece fills
//! the places written experts do not claim. Where RAM holds every expert VRAM lacks, those experts keep
//! their places altogether and the piece trades the others among themselves, for a lead of a 64th of its
//! positions, a piece of fewer than 1,024 nothing (batch.rs `written_keep`, `picks_lead`; `TRADES_HELD`):
//! ranked, a read's first piece after a reply put back the experts written most often over the ones the
//! reply's own moves had brought in (results/qwen-read.md, "A session's reads after its replies"). A step's
//! moves are as they were. A warm-up
//! recorded from written tokens alone (`run --learn-written`) can seed the counts at load
//! (`written_from`, `--warm-written`), for a session's first reply. KEYHOLE_WRITTEN=0 in the
//! environment gives the old trades; KEYHOLE_TURNS=1 prints, at each prompt, where the tokens
//! written before it found their experts. Measured so, on a conversation of five answers of
//! 120 tokens through `engine chat` (temperature 0, the same tokens either way; the second
//! and fourth questions carry a pasted source file and a document, 1,255 and 1,682 tokens):
//! VRAM served 43, 44, 61, 51 and 58% of the answers' picks, where the old trades gave 43,
//! 27, 45, 21 and 45%. The long questions were read no slower (120 to 132 tok/s for 115 to
//! 120: fewer experts change places). In the eight requests of lab/session.sh, never waiting,
//! whose replies are less alike (calls of several kinds), it is 40.6% of the written picks
//! for 35.5%, 25.5 tok/s for 24.9, and 43.5 s of reading for 46.4: what was written before
//! predicts the next reply only in part.
//!
//! A piece of fewer than TRADES positions trades nothing (`trades`, --trades N; 0: every piece
//! trades, as before). A prompt's tail of 19 to 59 tokens is such a piece before every reply,
//! and its trades cost it more than they give: in the scripted session's short form two tails
//! of 32 tokens were read in 1.24 and 1.03 s for 2.05 and 1.34 (the moves 0.1 ms a layer for
//! 10.0 and 1.9, and no second run of the picks for newcomers). Such a piece leaves VRAM as
//! the last reply's steps and the last longer piece made it; its picks still count for the
//! steps' moves that follow (`recent`). The reply after the tail finds as much there: the
//! same session in exact mode with 8 moves a token, where the text is the same either way,
//! has 46.4% of that reply's picks in VRAM for 46.9% (149 tokens), and 56.7% for 56.8% after
//! a read's last piece of 59 (results/qwen-kernels.md, "A prompt's tail and a long read").
//! A piece of TRADES positions or more trades as before.
//!
//! A long piece (`long` positions or more: --long N, 512) computes its experts on the GPU by
//! expert (`long_experts`, k::experts_many): each is read once for up to eight of the
//! positions that picked it. VRAM's first; then, through a scratch, those of RAM and the SSD
//! that `scratch_from` positions or more picked (--scratch-from N, 32), packed into RAM the
//! GPU copies from, as many at a time as the scratch holds; the CPU computes the rest, each
//! for few positions. The scratch and the pairs' results are the mixers' p, n and g_up and the
//! VRAM experts' activations, which nothing else uses between a layer's router and the next
//! layer: the hot set gives up nothing (at 1,354 positions the scratch holds 32 experts). Such
//! a piece does not give a step's bits: experts the CPU computes for a step the GPU computes
//! here, and rounds otherwise. Its gate is the lab's picks and KL with the long way forced on
//! the check files (`verify --batch 46 --still --long 1 --scratch-from 1`, and the budget-of-8
//! file), and that it repeats: what goes through the scratch, and in which order, follows from
//! the picks and from what RAM holds (a read on its way counts), not from what has arrived.
//! What RAM keeps after it is what the old way keeps: the scratch's experts count with the
//! CPU's for the layer's most picked, and what was read ahead for nothing makes room first
//! (without both a reply found 29.0 picks a token on the SSD for 26.2, and never waiting stood
//! in for 5.9% of picks for 5.4%).
//!
//! What a long prompt costs, measured (the 1,354-token code prompt, hot set pinned at 2,350,
//! 24 GB of RAM; `run` with KEYHOLE_TIMES=1 prints a piece's layer): 117 to 125 tok/s the old
//! way, 150 to 155 the long way; the 2,743-token encyclopedia prompt 129 and 150. In pieces of
//! 128, 256 and 512 the two ways read 45 and 43, 64 and 64, 88 and 92 tok/s, hence the line. A
//! layer of the 1,354 takes 176 ms: 79 until its picks are read back (the GPU's fixed part is
//! 63: `timing --batch 1354`, 2.23 ms a position, the Q8_0 products 1.39 of them and at 3.7 T
//! multiply-adds a second, arithmetic there), 15 for the batch's moves, 15 for the scratch
//! (9 of packing, at the memory's rate), 67 for the CPU's experts and their reads. On the GPU's
//! clock an expert takes 2.9 µs a position by expert, where a step's takes 8. Under all of it
//! is the drive: 1,354 positions pick 405 of a layer's 512 experts, 19,440 in all (54 GB of
//! the file's 68); VRAM and RAM hold a part, and 13,700 are read, 38 GB, 6.5 s at the drive's
//! rate of the 9.0 the prompt takes. So a long piece reads ahead ten guesses a position for the next layer
//! where the old way reads one (LONG_GUESSES; with one the CPU, which has less to compute, sat
//! waiting for what it had not asked for: 127 to 133 tok/s; ten without the scratch: 123), a
//! tenth of them for nothing. An expert through the scratch costs 0.19 ms of packing and its
//! copy, one on the CPU 22 µs a position: they meet near 30 positions (from 16 and from 8:
//! 143 and 140 tok/s before the last two changes).
//!
//! For the server (server.rs): `ctx`, `no_wait`, `step`, `batch`, `rewind` and
//! `restart`.
//!
//! The context goes back to a checkpoint (`keep`, `rewind`). What a position reads of the ones
//! before it is either filed by position (the attention's keys and values, the indexer's pooled
//! keys, the head's cache: a position that is run again writes its own before anything reads
//! them) or of fixed size and summed over all of them: the linear-attention layers' S and
//! windows, the n-gram layer's history and its two tokens, the head's residual of the position
//! before; and the indexer's raw keys of the block of four the checkpoint falls in, which are
//! not pooled yet and whose places in their ring later positions take. A
//! checkpoint is a copy of the second kind, 118.0 MB (docs/qwen4exp.md section 11), in RAM that
//! the GPU copies into and from (`Gpu::host`): none of VRAM. One is kept where every batch
//! ends, which is where a reply starts and, a server's prompt going a call a piece, every
//! `batch_max` positions of a long prompt; and behind a written token once EVERY positions have
//! passed since the last. At most CHECKPOINTS: one more, and the one leaves whose neighbours
//! are closest for how far back they lie (`leaves`), so that they stand close near the
//! context's end, where a client's next prompt differs if it does, and far apart early. Two
//! of them may be made to stay (`pin`, `Stay`): the server's, where it knows its next prompts
//! will differ far from the end (where the system text and the tools end, which a new
//! conversation starts with, and the edge of what it has shed of a conversation's history).
//! `rewind` goes back to the latest at or before the position asked for, or to 0. After it the
//! engine computes what it computes on a fresh read of the same tokens: the same bits where a
//! fresh read repeats to the bit (no expert moves, the hot set pinned, the pieces cut alike
//! and none through the scratch: `engine back`, the gate; measured at 55, 1,354 and 2,743
//! tokens, with the head, with the indexer choosing). A piece through the scratch adds its
//! sums in an order that follows what RAM holds, so two reads of it differ in their last
//! bits, from zero as after going back, and part where the model has a tie (the 2,743-token
//! text's at position 1,845: results/qwen.md). Never waiting, what is kept was computed with
//! stand-ins and stays as it was computed, the tokens read again are routed exactly, and what
//! is then written depends, as always in that mode, on what VRAM and RAM hold by then; the
//! same calls give the same bits.
//!
//! A picture in the sequence (docs/qwen4-vision.md section 6; `see`, `Picture`, `pictured`):
//! where one stands the run reads the vision encoder's rows in place of embeddings, the token
//! there being the picture's own, which the n-gram layer hashes; and its places turn by the
//! picture's first position and their row and column (`rotary`), the text after it by the
//! positions it left. The rotary table is filed by place, so the kernels, the checkpoints and
//! going back are what they were: a picture changes the rows a run starts from and the rows of
//! that table, written as its places are run, and a sequence that never saw one writes
//! neither. Its gate is the lab's pass of an image prompt (`verify --picture ROWS.bin`): with
//! the lab's rows every pick and a KL at the reference's own rounding, as for text; with the
//! engine's encoder's rows, which are 8e-6 from the lab's, h′ up to 1.5e-4 off and the same
//! picks and most likely tokens. The head reads the picture's token's row of its own table
//! at a picture's places: not held against a reference, and its drafts are checked as ever.
//!
//! The attention's indexer (section 7) keeps, per attention layer, the pooled, normed, turned
//! key of every complete block of 4, and the raw keys only until their block is pooled, in a
//! ring of a run's positions and a few more (k::raw_ring): 512 bytes of VRAM a position of the
//! context less in each of the twelve layers. Up to position
//! 2,050 it chooses every block, and the attention reads every position; past that, each
//! position's query scores every complete block, the best 512 are chosen (of equal scores the
//! lower blocks), and the attention reads those and the tail of its own block
//! (qwen4_kernels.rs IDX_*, ATTEND). With `open_with`'s budget (`--top-k N`, as lab/qwen4.py's)
//! a short prompt goes past it.
//!
//! The head that drafts further tokens (docs/qwen4-mtp.md; `Head`, `head_run`): a 49th layer in
//! a file of its own, loaded when `open_with` is given that file. It is a sparse-attention layer
//! of the model's kernels on Q4_0 weights (k::q4, k::q4_0: IQ4_NL's kernels with another table of
//! levels), with an input of its own (k::head_in, and eh_proj as two products: the embedding's
//! half once a position, the residual's half once a stream) and its own output mixer and output
//! matrix. It keeps no buffers of its own but its cache (as an attention layer's), its weights
//! and its `Pos`: it runs on the layers' buffers, between two of the model's runs. All of it is
//! on the GPU: its 512 experts are in VRAM (1.42 GB) and its router picks among them all, so
//! the CPU has no part in it but to decode a token's row of its embedding (358 MB of RAM). In
//! VRAM it takes 1.92 GB at a context of 94 (measured: 6.86 to 6.88 GB used with it, 4.95
//! without, no expert of the model in VRAM; by size the experts, the output matrix 0.36, the
//! other weights 0.06) and 4.7 KB a position of cache, 0.16 GB at 32,768: about 750 experts'
//! room that the hot set gives up, until fewer of the head's experts are held.
//! What it computes is held against the lab's reference by `engine mtp` (`mtp`): on both check
//! files every draft, every list of ten tokens in order and every pick of experts is the lab's
//! at each of three steps (82 and 91 chains), log-probabilities within 8.0e-4 nats, the
//! residual within 4.6e-5 of its size. That is further off than a layer of the model (2.9e-6
//! over all 48): the head's attention scores are seven times a layer's (its norms' weights are
//! 3.7 where the layers' are 1.3 to 1.6), and the first mixer's output, which no attention has
//! touched, is within 6.5e-7. A position's entry in its cache is made of the first mixer's
//! output alone, so a position the model has run costs the head only as far as that (`whole`
//! false): filled so in runs, the cache has the bits the chains' first steps leave.
//!
//! Writing with the head (`write`, a pass of docs/qwen4-mtp.md section 12; `--head FILE` on
//! `run` and `verify --steps`, off without it). The head drafts the tokens it expects after the
//! last one written (`drafts`: at most `draft`, 3, while its confidence stays at `sure`), the
//! model runs that token and the drafts as one short run with every position's output
//! (`step_inner`, checked), and the caller's `pick` is asked position by position: a draft
//! stays while it is the token picked. What is run past the first that is not is taken back
//! (`take_back`): the recurrent layers' state is kept in a ring of copies, the most drafts and
//! one, inside the kernels that update it (k::RING: a position reads the copy the one before
//! left and writes the next, so nothing is copied; 118 MB of VRAM a copy), the n-gram
//! history's update waits until the picks are known, the attention's keys are written again
//! before they are read, and only the positions that stay move experts and count as used.
//! Every run of the model is followed by the head's catch-up on its positions.
//! Exact, still and pinned, the text and every logit are the ones without the head: `verify
//! --steps 46 --batch 8 --head` gives the step's hash with 3 drafts and with 7 always (58 of
//! 91 drafts taken back), the budget-of-8 file too (the indexer choosing, 51 of 75 taken
//! back), and `run --save` on the two replies of record keeps the same bytes with the head
//! and without. Measured (250 tokens, 24 GB of RAM): exact, still, the hot set pinned at 1,627
//! experts, code 18.4 tok/s to 26.5 (3.01 tokens a pass) and prose 18.2 to 22.5 (1.84); never
//! waiting, code 37.1 to 38.3 without and 45.0 to 49.0 with it (3.3 to 3.6 tokens a pass; the
//! same most likely token as exact at 242 of 249 positions for 238 without). 5 drafts gave
//! 45.3 and 7 gave 42.5: a pass's time is the CPU's experts, which its positions share little
//! (35.4 ms of a pass of four's 79.5; 52.5 at six positions, 67.8 at eight; a distinct expert
//! 48 us as in a step), and the head took 880 experts' room from the hot set (1,775 for
//! 2,658: VRAM serves 57 to 60% of the picks for 69 to 70%). A draft step is 1.0 ms on the
//! GPU's clock and 1.9 ms of the pass (its logits read back, its ten best found by the CPU).
//!
//! In a session (`lab/session.sh`, one run each, 3 drafts; the server and the chat write
//! through `write` when given --head): never waiting at temperature 0, 29.2 tok/s written
//! without the head and 32.0 with it (3.46 tokens a pass: thinking 3.27, calls 3.83; 86% of
//! the drafts stay), the prompts read in 43.3 s and 47.8; with the server's sampling 30.3 and
//! 29.9 (3.14 a pass: thinking 2.74, calls 3.80: the draw is the most likely token at 82% of
//! the tokens of thinking); exact, the first five requests, 18.6 and 22.6. So it is off unless
//! --head is given. A session's pass is slower than the code reply's: beside the head VRAM
//! serves 38 to 40% of the written picks (50 to 52% without), and the CPU's experts are half
//! of a pass. A pass's positions that stay move as the steps they stand for would (`trade`,
//! each: a pass of four tokens moves what four steps move, not what one does): VRAM's share
//! rose from 38.5% to 44.0% and the speed did not (32.3 tok/s for 32.0), the moves' own time
//! (0.13 ms each, 28 a pass, with the GPU idle) being what the share gives back.
//! The floor follows what the request does (`sampled`, which the server sets before a pass;
//! SAMPLED): exact with the server's sampling the session wrote at 19.5 tok/s without the head
//! and 24.0 with it; never waiting with sampling no floor made the head win (29.0 to 29.9 for
//! 30.3, and 25.5 when it drafts only in calls: beside the head a pass of one token costs
//! more than a step, by the experts the hot set gave up and by what a pass does around its
//! run). So the head pays where a token is dear, exact, at either sampling, and is level
//! with nothing where a token never waits.

use crate::gguf::{self, Gguf};
use crate::gpu::{bytes, Gpu};
use crate::mxfp4::{half, Format};
use crate::store::Store;
use crate::tiers::{self, plan, Trace};
use crate::{cpu, kernels, qwen4_kernels as k};
use ash::vk;
use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// No expert, no slot.
pub(crate) const NONE: u32 = u32::MAX;

/// Seconds per part of the work and where expert reads were served from, summed over `tokens`.
#[derive(Default, Clone)]
pub struct Stats {
    pub tokens: usize,
    pub gpu: f64,         // all but the CPU's experts and the drive: the CPU waits for the GPU's input and picks, or the logits, and encodes meanwhile
    pub ssd: f64,         // reading experts that were not in RAM
    pub cpu_experts: f64, // the CPU's experts, and guessing the next layer's to read ahead; a batch's packing of its moves
    pub from_vram: usize,
    pub from_ram: usize,
    pub from_ssd: usize,
    pub substitutes: usize, // experts the router wanted and did not get, as none of VRAM and RAM held them
    pub late: usize,        // experts held, but still on their way from the SSD when the CPU needed them
    pub moves: usize,       // experts moved into VRAM
}

mod open; // the load: weights, buffers, pipelines
mod layout; // VRAM's layout: dimensions, rows, slots
mod step; // a token's step
mod encode; // a run's GPU commands
mod reels; // a run's GPU commands recorded once and played again
mod warm; // the card's cache warmed in a wait
mod busy; // the card kept busy in a piece's wait
mod cpu_part; // a layer's experts on the CPU, the read rule
mod draft; // the head's drafts and their checking run
pub mod mtp; // which head a start writes with: --head, --mtp default|off|FILE, --no-mtp
pub mod fit; // packings repacked in Q8_0 where the load has no product for a file's
pub mod shape; // what a model file must hold for the load, checked before it
mod lookup; // drafts copied from the context
mod room; // room for the keys, rows lent
mod moves; // experts that trade places
mod batch; // a prompt in batches
mod direct; // the scratch's experts laid out by the GPU from RAM
mod pairs; // a prompt's pieces two at a time
mod rows; // embedding and n-gram rows
mod quants; // unsloth's files: K-quants and IQ4_XS at the load
mod keep; // checkpoints, rewind, restart
mod park; // a conversation's context parked in RAM and taken back
mod replay; // a refused draft's kept positions walked again in the recurrent layers
mod picture; // pictures and their places
mod times; // where the time goes
mod jobs; // every kernel of a written pass on the GPU's clock (KEYHOLE_JOBS)
mod commands; // the engine's commands
mod few; // the logits a pick needs, into RAM
mod kvram; // old positions' keys and values in RAM (KEYHOLE_KVRAM)
mod foresight; // run --foresight: h′, picks and VRAM's experts of every written position, for lab/foresight.py
mod twin; // two sets of kernel shapes in one load, run in turn (engine tune's verdict)

use layout::{spare, reach, head_reach, fewest, below, slot_sizes, deal_by_size, spare_slots, vacate, returning, Dims, row_widths, beside, ledger, lay_out, clear_of};
use encode::{chosen, enc, Ahead, Enc, Made, dispatch};
use warm::{WarmUp, WARM_MIB};
use cpu_part::{cpu_view, CpuPart, CpuSplit, ReadRule};
pub use draft::{head_choice, head_flags};
use draft::{behind, Head, Split, SplitRun, ALL};
use room::{Lend, leaves, lenders, deal_lent};
use batch::Grouped;
use rows::{early, Next, PAGE, RowReads, Ngram, Rows};
pub use keep::Stay;
pub use park::Parked;
use keep::{Checkpoint, Back};
pub use picture::Picture;
use picture::{frequencies, rope_table};
use times::{Couple, Hand, RunLog, Times, Watch};
pub use commands::{is, runs, command};
use commands::most_likely;
use crate::sampling::Row;
#[cfg(test)]
use layout::MARGIN;
#[cfg(test)]
use batch::standing;
#[cfg(test)]
use picture::{rope_row, rotary};

/// Most positions in a batch, unless `--batch` says otherwise (past 2,050 positions the attention
/// goes through the indexer's choice of blocks, as the model's does). A batch's buffers take some 0.57 MB of VRAM a
/// position from the hot set, and a longer prompt goes in pieces, each reading its experts again
/// (the 1,354-token code prompt: 56.6 tok/s in pieces of 256, 72.4 of 512, 100.0 as one).
pub const MAX: usize = 2048;
/// With KEYHOLE_LEND=N (module documentation, the batch's rows lent): the positions of the
/// batch's rows a piece may use while their part for positions past it holds experts. A piece
/// of more positions empties that part first (`lend_out`).
const LEND_FROM: usize = 1024;
/// Most positions a batch records h for (`record`).
const RECORDED: usize = 256;
/// Most positions that go through the model together as a step does, layer by layer with its
/// hand-off (`step_inner`): what the hand-off's memory holds, and a workgroup of a batch's
/// product (k::TB). A longer run is a batch's piece (`piece`).
const SHORT: usize = 8;
/// From how many positions on a run computes the delta rule by chunks (qwen4_kernels/delta_chunk.rs),
/// or None for never: 512, a prompt's long pieces, where steps, checking runs and shorter pieces keep
/// the kernels they had, so that every gate prints its hash as before. KEYHOLE_DELTA_CHUNK=0: never;
/// KEYHOLE_DELTA_CHUNK_FROM=N: from N positions (at least 9, past a short run), to check the chunks'
/// arithmetic on a short prompt.
fn delta_chunk_from() -> Option<usize> {
    static FROM: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        let on = std::env::var_os("KEYHOLE_DELTA_CHUNK").is_none_or(|v| v != "0");
        on.then(|| std::env::var("KEYHOLE_DELTA_CHUNK_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(SHORT + 1))
    })
}
/// From how many positions on a run convolves its linear attention's projection a thread a channel and position
/// (qwen4_kernels/delta.rs `conv_long`), or None for never: 512, a prompt's long pieces; shorter runs keep `conv`, whose
/// thread walks a channel's positions. Both give every word the same. KEYHOLE_CONV_LONG=0: never; KEYHOLE_CONV_FROM=N:
/// from N positions (at least 2), to check the words on a short prompt.
fn conv_long_from() -> Option<usize> {
    static FROM: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        let on = std::env::var_os("KEYHOLE_CONV_LONG").is_none_or(|v| v != "0");
        on.then(|| std::env::var("KEYHOLE_CONV_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(2))
    })
}
/// From this many positions on, a batch's piece computes its experts on the GPU by expert, the
/// most picked of RAM's through a scratch (`long_experts`), unless --long says otherwise: such
/// a piece no longer gives a step's bits. And how many positions must have picked an expert of
/// RAM for it to go through the scratch (--scratch-from).
const LONG: usize = 512;

/// `items` cut into pieces as a prompt goes through the model (`Qwen4::batch`) and as the server's calls
/// take a request's tokens (server/request.rs `feed`): `most` at a time, then the rest, but where that
/// leaves a piece of `most` with no other to go with it as a pair, followed by a last piece shorter than
/// `pairs` (the shortest piece that goes in a pair), those two are cut into two even ones instead, which
/// go through the layers as a pair: 1,300 tokens in pieces of up to 1,024 go as 650 and 650, where 1,024
/// alone and the last 276 the short way took a fifth longer (results/qwen-read.md, "Even pieces").
/// KEYHOLE_EVEN=0: as before.
pub fn pieces<T>(items: &[T], most: usize, pairs: usize) -> Vec<&[T]> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let most = most.max(1);
    let mut cut: Vec<&[T]> = items.chunks(most).collect();
    let (full, rest) = (items.len() / most, items.len() % most);
    let on = *ON.get_or_init(|| std::env::var("KEYHOLE_EVEN").map_or(true, |v| v != "0"));
    if on && full % 2 == 1 && 0 < rest && rest < pairs && most + rest >= 2 * pairs {
        let both = &items[items.len() - most - rest..];
        let (a, b) = both.split_at(both.len().div_ceil(2));
        cut.truncate(full - 1);
        cut.extend([a, b]);
    }
    cut
}
const SCRATCH_FROM: usize = 32;
/// The same where the copy engine copies the scratch's experts from RAM and the CPU packs none
/// (qwen4/direct.rs, unless KEYHOLE_SCRATCH_RAM=0; `scratch_threshold`), where no balance sizes the
/// scratch: 32, so that every output is as without it. From 24 the GPU takes
/// the experts that 24 to 31 positions picked for less than the CPU spends on them: at a full
/// context's experts (1,899 of 10,240 in VRAM) the chat prompt read at 971.80 tok/s from 24
/// positions, 894.17 from 32, 855.08 without the copy engine; but a piece's sums then follow another
/// split between the GPU and the CPU, and a long read's last bits are other ones (results/qwen4-35b.md,
/// "The scratch's experts from RAM without the CPU's packing").
const SCRATCH_FROM_COPIED: usize = 32;
/// A batch's piece of fewer positions than this trades no experts between RAM and VRAM
/// (module documentation; --trades N): a quarter of a batch, 2,560 picks a layer over its
/// 512 experts, where a tail of 19 has 190.
const TRADES: usize = 256;
/// The same where RAM holds every expert VRAM lacks (`trades_from`): a whole piece of 1,024. There an expert
/// out of VRAM costs the CPU's time for it, not a read from the drive, and once a session has written, a
/// piece's trades put back the experts written tokens used most over the ones the reply before moved in
/// (`standing`): a read of 330 tokens after a reply moved some 1,600 experts and took 531 ms, and 389 with
/// none moved, the reply after it written as fast (results/qwen-read.md, "A session's reads after its replies").
const TRADES_HELD: usize = 1024;

/// The fewest positions of a piece that trades (`Qwen4::trades`): TRADES, or TRADES_HELD where RAM's `slots`
/// hold every one of the model's `experts` that VRAM (`in_vram`) does not.
fn trades_from(slots: usize, experts: usize, in_vram: usize) -> usize {
    if slots >= experts.saturating_sub(in_vram) { TRADES_HELD } else { TRADES }
}
/// Slots for experts per position in the VRAM experts' activations (kernels::ROUTED holds 12).
const SLOTS: usize = 12;
/// A batch's move whose expert leaving VRAM some of its positions picked waits until the layer
/// is computed, unless the one coming is picked by more than this many positions more
/// (AGAIN; here an expert read from the SSD costs about 0.4 ms, a pick on the CPU 0.02).
const AGAIN: usize = 25;
/// Most experts a step moves into VRAM unless --moves says otherwise (`Qwen4::moves`, `trade`):
/// writing exactly, and never waiting (module documentation). And the most it can: the room of
/// the memory they go through (`Qwen4::moved_room`: MOVED, or with the head what a pass's
/// positions move at 8 each).
const MOVES: [usize; 2] = [2, 8];
/// The same where the moves arrive late (moves.rs `Late`), in either mode: they no longer hold
/// a pass up, and with RAM holding every expert VRAM lacks none that leaves is read back from
/// the drive (module documentation, "The moves that arrive late").
const LATE_MOVES: usize = 8;
const MOVED: usize = 16;
/// `Qwen4::moves` until something sets it: MOVES, by the mode the step writes in.
pub const BY_MODE: usize = usize::MAX;
/// Writing with the head (`Qwen4::write`), a pass drafts on while the head's confidence in its
/// drafts so far stays at this or above (the product of each draft's probability among the
/// head's own ten most likely): writing exactly, and never waiting. From docs/qwen4-mtp.md
/// sections 12 and 13: a refused position costs an exact pass its reads from the SSD.
const SURE: [f64; 2] = [0.7, 0.3];
/// The same where the caller draws the tokens and what is written is thinking or an answer
/// (`Qwen4::sampled`): a draft then stays only if the draw is it, which in the session it is
/// at 78 to 85% of the tokens of thinking, and a draft taken back costs a pass what one that
/// stays costs. Exact, 0.8 (2.68 tokens a pass in thinking, the session 24.0 tok/s for 19.5).
/// Never waiting, the mode's own 0.3: the sampled session wrote at 29.9 tok/s with 0.3
/// everywhere, 29.5 with 0.6 everywhere, 29.0 with 0.6 here and 0.3 in calls, and 25.5 with no
/// draft here at all (a floor above 1: the head then only keeps up, `drafts`), for 30.3
/// without the head: beside the head a pass of one token is slower than a step, so drafting
/// less loses more. In calls the draw is the most likely token at 99% of positions and a pass
/// writes 3.7 to 3.9 tokens at either sampling: SURE. Both were set on Flash-Next, where a draft
/// taken back costs reads from the drive; on the Qwen4-35B-A3B files VRAM and RAM hold, the app sets
/// 0.5 for both (draft.rs `first_floors`: a reply that thinks 4% faster, the same text;
/// results/qwen4-35b.md, "The head's floor on the files VRAM and RAM hold").
const SAMPLED: [f64; 2] = [0.8, 0.3];
/// `Qwen4::sure` until something sets it: SURE, by the mode the pass writes in, and DEEP past
/// the third draft.
pub const BY_RULE: f64 = f64::NAN;
/// The most drafts a pass makes unless --draft says otherwise: what the head was measured to
/// (docs/qwen4-mtp.md: three steps). Each one more is a copy of the recurrent layers' state
/// in VRAM (118 MB, some 43 experts). More drafts by default were measured and lost where it
/// counts (results/qwen.md, "Deeper passes where the head is sure"): six with DEEP wrote the code
/// reply 5% faster, but with the Swift adapter 2% slower, prose no faster, a scripted session
/// no faster, and the 129 experts the copies took from VRAM stood in for 0.2 points more of the
/// picks on the code reply of record.
const DRAFT: usize = 3;
/// Past its third draft (DEEP_FROM), where --draft asks for more, a pass drafts on only while the
/// head's confidence stays at DEEP or above, and the mode's floor where that is higher; where the
/// caller draws and no call is being written (SAMPLED), not at all (what the scripted sessions
/// were measured with; drafting deeper while drawing was not measured). Never waiting, six drafts
/// wrote the code reply again token for token at 66.8 and 69.7 tok/s on two texts with DEEP, at
/// 67.2 and 68.6 with 0.5, and seven with no floor at all (--sure 0) at 51.0; against SURE's 0.3
/// at every depth it was not settled (results/qwen.md).
const DEEP: f64 = 0.7;
const DEEP_FROM: usize = 3;
/// With KEYHOLE_HALVES=share, a pass's checking run goes in halves while the CPU computes at least
/// this share of the picks of the runs before (`Qwen4::cpu_share`), and in one piece below it; with
/// KEYHOLE_WARM=share, a run has the cache warm-up (`WarmUp`) likewise (`warm_share_from`).
const SHARE: f64 = 0.2;

/// The CPU's share of the picks from which a run has the cache warm-up with KEYHOLE_WARM=share:
/// SHARE unless KEYHOLE_WARM_SHARE gives another (0: every run, with the next runs' commands still
/// made on their thread, which KEYHOLE_WARM=64 does not do).
fn warm_share_from() -> f64 {
    static FROM: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| std::env::var("KEYHOLE_WARM_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(SHARE))
}
/// Checkpoints of a sequence (`Qwen4::keep`, `rewind`): at most this many, each 118 MB of RAM
/// (43 experts' worth) and none of VRAM; and behind a written token one is kept once this many
/// positions have passed since the last. Eight, by the counts of a session of Claude Code that
/// reached 27,824 tokens (results/qwen.md): a prompt that differs in the context's last 3,000
/// tokens then reads at most 916 tokens more than it must, one that differs 6,000 to 20,000
/// tokens back 39 to 56% more. The two a server pins (`Stay`) are among them.
const CHECKPOINTS: usize = 8;
const EVERY: usize = 1024;
/// Bytes of one of the indexer's raw keys (128 floats): a checkpoint carries four a layer.
const RAW_KEY: u64 = 128 * 4;

/// Bytes a layer's mask for the router's picks takes, a bit for each of 512 experts, and how
/// far apart the layers' masks are (a binding's offset is a multiple of 256).
const MASK: u64 = 64;
const MASKS: u64 = 256;

/// How a run's number of positions enters a kernel's grid of workgroups.
#[derive(Clone, Copy, PartialEq)]
enum Per {
    None, // the kernel walks the positions itself
    X,    // one workgroup a position in x
    Y,    // in y
    Z,    // in z
    /// In y, and for a run of more than SHORT positions not run at all: a kernel a step and a
    /// short run have for themselves (k::ATT_SCORES).
    Short,
    /// In y, and for a run of SHORT positions or fewer not run at all: a batch's piece's own
    /// kernel, where a step and a short run have another (`Job::long`).
    Long,
    /// As Long, a workgroup taking so many positions: y is the run's positions over it, rounded
    /// up (k::idx_scores_long).
    LongBy(usize),
    /// As None, for runs of up to so many positions alone: a kernel that longer runs have another
    /// for (the delta rule's: `k::delta_relay` for a step and runs of up to 4, `k::delta_runs`
    /// past them).
    Upto(usize),
    /// As None, for runs of more than so many positions alone.
    Past(usize),
    /// As None, for runs of more than the first so many positions and up to the second
    /// (`k::delta_runs` where `k::delta_chunks` takes the longer runs).
    Between(usize, usize),
    /// In y, for runs of some lengths alone: of n positions where bit n is set, of more than SHORT where bit 0 is
    /// (`Job::but`).
    Of(u16),
    /// As Of, but for no run of more positions than the first number and up to the second (`Job::not_for`).
    OfBut(u16, usize, usize),
    /// In y, for runs of more than the first so many positions alone: the run's positions over the
    /// second, rounded up, and the third more (k::delta_chunk_prep's chunks, k::delta_chunk_norm's
    /// positions).
    PastBy(usize, usize, usize),
}

/// One kernel run: which pipeline, on which buffers, how many workgroups; the bytes of its
/// weights if it is a product (`time_gpu`), and a product's kernels for more than one position
/// (`Product`): each for runs of up to so many positions, with its grid,
/// whose x is the positions a workgroup takes; `dispatch` takes the first that serves the run.
#[derive(Clone)]
struct Job {
    kernel: usize,
    bind: BindGroup,
    grid: [u32; 3],
    per: Per,
    bytes: u64,
    batch: Option<Vec<(usize, usize, BindGroup, [u32; 3])>>,
    /// Where the load holds a second set of kernel shapes (`Qwen4::use_shapes`, crate::tune) and this job is another in
    /// it: the job as that set has it, which `swap` puts in its place.
    alt: Option<Box<Job>>,
}

/// A descriptor of a load's kernels for each of its two sets of shapes (`Qwen4::use_shapes`): the first set's, then the
/// second's, the same as the first's where the load holds one set.
type Two<T> = [T; 2];

/// `f` of each set (0 and 1): of the second only where the load holds two (`two`), else the first's again.
fn both<T: Clone>(two: bool, mut f: impl FnMut(usize) -> T) -> Two<T> {
    let first = f(0);
    let second = if two { f(1) } else { first.clone() };
    [first, second]
}

/// Whether two jobs run the same kernels on the same grids for every length of run.
fn same(a: &Job, b: &Job) -> bool {
    let runs = |j: &Job| j.batch.as_ref().map(|many| many.iter().map(|m| (m.0, m.1, m.3)).collect::<Vec<_>>());
    (a.kernel, a.grid, a.per) == (b.kernel, b.grid, b.per) && runs(a) == runs(b)
}

/// The jobs of the first set of shapes, `a`, each with the second's, `b`, beside it where that differs (`Job::alt`):
/// where one list is the longer (one set has a kernel that does what several do, `Job::but`), the other's places past
/// its end hold those jobs never run (`Job::never`), so that both lists have the same places.
fn union(mut a: Vec<Job>, mut b: Vec<Job>) -> Vec<Job> {
    for i in a.len()..b.len() {
        a.push(b[i].clone().never());
    }
    for i in b.len()..a.len() {
        b.push(a[i].clone().never());
    }
    a.into_iter().zip(b).map(|(a, b)| if same(&a, &b) { a } else { a.or(Some(b)) }).collect()
}

/// A product's kernels (qwen4_kernels.rs PRODUCT): a step's, a row and a position a
/// workgroup; a short run's, a row and k::TB positions; and a batch's, k::RB rows `period`
/// apart and k::TB positions, its workgroups in blocks and its halving spread over its threads
/// where that is faster (k::batch). A short run with the batch's kernel computed eight
/// positions for its two and had an eighth of a step's workgroups: its second position cost 7
/// to 8 ms of the layers up to their picks (the kernel profile in results/qwen.md).
///
/// A run of 2 or of 3 and 4 has a short run's kernel of 2 and of 4 positions a workgroup
/// (`pair`, `quad`): k::TB's computes 8 whatever the run, and on the small matrices that cost
/// it 2.3 ms of a run of 2's layers up to their picks, against a step's (`kbench step`: the
/// hc_attn and hc_ffn products, 4.10 ms for 1.79). Each position's sums are the same in every
/// kernel of a product (qwen4_kernels.rs PRODUCT), so the bits are too.
#[derive(Clone, Copy, PartialEq)]
struct Product {
    step: usize,
    pair: usize,
    quad: usize,
    short: usize,
    batch: usize,
    rows: usize,
    lines: usize, // the workgroups for all the rows of a step's and a short run's kernels (`run_rows`)
    tiles: usize, // the batch's workgroups for all the rows
    wide: usize,  // the positions a workgroup of the batch's takes
    /// A long piece's kernel (mma::long_in) for runs of mma::from() positions or more, with its grid: Q8_0 products,
    /// where the device has matrix units, on them or in f32 off them.
    mma: Option<(usize, [u32; 3])>,
    /// Its kernels for runs of up to 1, 2, 4, 6 and SHORT positions in the shapes chosen for the card, each with the
    /// positions a workgroup takes and the grid of its rows (step_shapes.rs); None: as built. Of the kernels as built
    /// one that no run takes is not made, and its place holds NONE.
    shapes: [Option<(usize, [u32; 3])>; 5],
}

impl Product {
    /// Its kernels for a step and the short runs, as open.rs `prod_one` gives them to a job: for runs of up to 1, 2, 4, 6
    /// and SHORT positions, each with its grid (x: the positions a workgroup takes).
    fn short_runs(&self) -> [(usize, usize, [u32; 3]); 5] {
        let z = self.lines.div_ceil(256) as u32;
        let (six, eight) = if self.rows < 100_000 { ((self.pair, 2), (self.quad, 4)) } else { ((self.short, k::TB), (self.short, k::TB)) };
        let built = [(1, self.step, 1), (2, self.pair, 2), (4, self.quad, 4), (6, six.0, six.1), (SHORT, eight.0, eight.1)];
        std::array::from_fn(|i| {
            let (most, kernel, t) = built[i];
            let (kernel, grid) = self.shapes[i].unwrap_or((kernel, [t as u32, 256, z]));
            (most, kernel, grid)
        })
    }
}

/// A constant's name for the second kernel of a joined one: with k::SECOND behind it.
fn second_name(name: &'static str) -> &'static str {
    match name {
        "ROWS" => "ROWS_2",
        "BLOCKS" => "BLOCKS_2",
        "PERIOD" => "PERIOD_2",
        other => Box::leak(format!("{other}{}", k::SECOND).into_boxed_str()),
    }
}

/// The kernels of a projection's two parts for a step and the short runs (`Product::short_runs`, quants.rs
/// `KProduct::short_runs`: `a`, then `b`), as one kernel a length of run (k::joined): for runs of up to 1, 2, 4, 5, 6
/// and SHORT positions, each with its grid; a length whose two kernels do not join has a grid without workgroups, and
/// the parts keep their own kernels for it (`Job::but`). Runs of 5 and of 6 have one or none, both: a part's job may
/// serve the two with one kernel. None where no length has one. `texts`: every kernel's source and constants, by its
/// number. Two kernels of their own are two dispatches with a barrier between them (wgpu's, between two that write
/// one buffer), which the card ends the first for: on an RX 7900 GRE some 7 us a small product of a step.
fn joined_runs(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, texts: &std::cell::RefCell<Vec<(String, Vec<(&'static str, f64)>)>>, a: &[(usize, usize, [u32; 3])], b: &[(usize, usize, [u32; 3])]) -> Option<Vec<(usize, usize, [u32; 3])>> {
    let of = |runs: &[(usize, usize, [u32; 3])], count: usize| runs.iter().find(|r| count <= r.0).map(|r| (r.1, r.2));
    let mut made: Vec<(usize, Option<(usize, [u32; 3])>)> = vec![];
    for most in [1, 2, 4, 5, 6, SHORT] {
        let ((first, grid_a), (second, grid_b)) = (of(a, most)?, of(b, most)?);
        let sources = {
            let texts = texts.borrow();
            texts.get(first).zip(texts.get(second)).map(|(a, b)| (a.clone(), b.clone()))
        };
        let joined = sources.and_then(|((source_a, constants_a), (source_b, constants_b))| {
            // A first kernel of larger workgroups than the second's: as many of the second's in one.
            let slots = k::threads(&source_a)? / k::threads(&source_b)?;
            let rows = constants_b.iter().find(|c| c.0 == "ROWS")?.1 as usize;
            let (source_b, grid_b) = match slots {
                1 => (source_b, grid_b),
                _ if slots == 0 || rows % slots != 0 || rows / slots > 256 => return None,
                _ => (k::widened(&source_b, slots)?, [grid_b[0], (rows / slots) as u32, 1]),
            };
            let (source, grid) = k::joined(&source_a, &source_b, [grid_a, grid_b])?;
            // Both write their workgroup memory before they read it: not to be cleared where the first's is not.
            let source = if crate::kquant_reads::uncleared(&source_a) { [crate::kquant_reads::UNCLEARED, &source].concat() } else { source };
            let constants = constants_a.into_iter().chain(constants_b.into_iter().map(|(name, value)| (second_name(name), value))).collect();
            Some((make("joined products", (source, constants)), grid))
        });
        made.push((most, joined));
    }
    if made[3].1.is_none() != made[4].1.is_none() {
        (made[3].1, made[4].1) = (None, None);
    }
    let any = made.iter().find_map(|m| m.1)?.0;
    Some(made.into_iter().map(|(most, joined)| joined.map_or((most, any, [1, 0, 0]), |(kernel, grid)| (most, kernel, grid))).collect())
}

/// The shapes `set` has for a product in `format` ("q8", "q4" or "bf") of `rows` rows by `cols`, by length of run
/// (`Product::shapes`).
/// The kernels of a product of `rows` rows by `cols` in `format` in the step's shapes chosen for it, by length of run,
/// writing its rows from element `at` on of a position's row of `row` elements (`row` equal to `rows`: the whole row).
/// A part of a row takes the shapes chosen for it, or where the set has none those of the whole row's product: of the
/// projection it is a part of, as the set had it before the projection had parts (`engine tune` searches each part).
fn product_shapes(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: &'static str, format: &str, rows: usize, cols: usize, row: usize, at: usize) -> [Option<(usize, [u32; 3])>; 5] {
    let (source, period): (fn(k::Tile) -> String, usize) = match format {
        "q8" => (k::q8_as, k::period(cols / 4)),
        "q4" => (k::q4_as, k::period(cols / 8)),
        _ => (k::bf16_as, 1),
    };
    let mut made: Vec<(k::Tile, usize)> = vec![];
    crate::step_shapes::LENGTHS.map(|length| {
        let tile: k::Tile = set.step.shape(&format!("{format}:{rows}x{cols}"), length).or_else(|| set.step.shape(&format!("{format}:{row}x{cols}"), length).filter(|_| row != rows))?;
        let kernel = match made.iter().find(|m| m.0 == tile) {
            Some(m) => m.1,
            None => {
                let source = if row == rows { source(tile) } else { k::into(source(tile), row, at) };
                let kernel = make(kind, (source, vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)]));
                made.push((tile, kernel));
                kernel
            }
        };
        Some((kernel, tile.grid(rows, period)))
    })
}

/// Makes the kernels of a product of `rows` rows by `cols` in the format of `source`, whose
/// rows' walks start at the same word every `period` rows, with the `shapes` chosen for it.
fn product_in(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, kind: &'static str, source: impl Fn(usize, usize) -> String, rows: usize, cols: usize, period: usize, shapes: [Option<(usize, [u32; 3])>; 5]) -> Product {
    let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
    let apart = [constants.clone(), vec![("PERIOD", period as f64)]].concat();
    let r = run_rows();
    let of_run = if r == 1 { &constants } else { &apart };
    // Which lengths of run take which of them: open.rs `prod_on`.
    let (few, left) = (rows < 100_000, shapes.map(|s| s.is_none()));
    let mut some = |wanted: bool, source: String| if wanted { make(kind, (source, of_run.clone())) } else { NONE as usize };
    let step = some(left[0], source(r, 1));
    let pair = some(left[1] || few && left[3], source(r, 2));
    let quad = source(r, 4);
    let quad = match r == 1 && rows <= AHEAD_ROWS && quad_ahead() {
        true => k::ahead(&quad, 4).unwrap_or(quad),
        false => quad,
    };
    let quad = some(left[2] || few && left[4], quad);
    let short = some(!few && (left[3] || left[4]), source(r, k::TB));
    let batch = make(kind, (k::batch(source(k::RB, k::TB), rows, cols), apart));
    Product { step, pair, quad, short, batch, rows, lines: if r == 1 { rows } else { period * rows.div_ceil(period).div_ceil(r) }, tiles: k::tiles(rows, period), wide: k::TB, mma: None, shapes }
}

/// `product_in` with every kernel as built.
fn product(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, kind: &'static str, source: impl Fn(usize, usize) -> String, rows: usize, cols: usize, period: usize) -> Product {
    product_in(make, kind, source, rows, cols, period, [None; 5])
}

/// The shared expert's activation and down product of `rows` rows by `cols` in one kernel (k::glu_as), for the runs
/// with a shape of it in `set` (step_shapes.rs `fused`).
fn glu(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: &'static str, q8: bool, rows: usize, cols: usize) -> Option<Vec<(usize, usize, [u32; 3])>> {
    let period = k::period(cols / if q8 { 4 } else { 8 });
    set.step.fused(&format!("glu{}:{rows}x{cols}", if q8 { 8 } else { 4 }), |tile: k::Tile| {
        (make(kind, (k::glu_as(q8, tile), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)])), tile.grid(rows, period))
    })
}

/// Rows a workgroup of a step's and a short run's products takes, each input read once for all of them
/// (k::q8's R): 1, as built, unless KEYHOLE_RUN_ROWS gives another. The same bits.
fn run_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| std::env::var("KEYHOLE_RUN_ROWS").ok().map_or(1, |v| v.parse().ok().filter(|r| [1, 2, 4, 8].contains(r)).unwrap_or_else(|| panic!("KEYHOLE_RUN_ROWS is {v}: 1, 2, 4 or 8"))))
}

/// A Q8_0 product's kernels (`product`), and where `units` (Gpu::mma) a long piece's kernel
/// (mma::long_in) as well; with a shape for such rows among `set`'s read shapes the
/// batch's in that shape, where the units do not take the piece: the same bits (crate::kquant_reads).
/// Its rows go from element `at` on of a position's row of `row` elements (`row` equal to `rows`: the
/// whole row), as a K-quant's do (quants.rs `kproduct`): a projection whose tensors are in two packings,
/// ISTA-DASLab's files' BF16 attn_k and attn_v beside a Q8_0 attn_q, is a product of each into the one row.
fn q8_product(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, units: bool, rows: usize, cols: usize, row: usize, at: usize) -> Product {
    use crate::kquant_reads as reads;
    let period = k::period(cols / 4);
    let shapes = product_shapes(make, set, "Q8_0 products", "q8", rows, cols, row, at);
    let mut p = match row == rows {
        true => product_in(make, "Q8_0 products", k::q8, rows, cols, period, shapes),
        false => product_in(make, "Q8_0 products", move |r, t| k::into(k::q8(r, t), row, at), rows, cols, period, shapes),
    };
    if let Some(shape) = reads::product_shape(set.read.as_ref(), "q8", cols) {
        let batch = make("Q8_0 products", (reads::product_q8_in(cols, shape, (row != rows).then_some((row, at))), vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)]));
        p = Product { batch, tiles: reads::tiles_q8(shape, rows, period), wide: shape.positions, ..p };
    }
    let mma = units.then(|| {
        let (kernel, grid) = crate::mma::long_in(&set.placed, crate::mma::Codes::Q8, rows, cols, row, at);
        (make("Q8_0 products", kernel), grid)
    });
    Product { mma, ..p }
}

/// A BF16 product's kernels (k::bf16s) in the step's shapes chosen for it, its rows from element `at` on of a position's
/// row of `row` elements, as `q8_product`'s. No matrix units: their int8 codes cannot hold a BF16 weight, and a long
/// piece takes the batch's kernel, with a step's bits.
fn bf16_product(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, set: &crate::tune::Set, kind: &'static str, rows: usize, cols: usize, row: usize, at: usize) -> Product {
    let shapes = product_shapes(make, set, kind, "bf", rows, cols, row, at);
    match row == rows {
        true => product_in(make, kind, k::bf16s, rows, cols, 1, shapes),
        false => product_in(make, kind, move |r, t| k::into(k::bf16s(r, t), row, at), rows, cols, 1, shapes),
    }
}

/// A product of this many rows or fewer (the mixers' down products, 260 rows of 8,192 at
/// Qwen4-35B-A3B's shapes) takes a run of 3 and 4 with its walk asking for 4 steps at once
/// (k::ahead), as a run of 2's does: with few rows and long ones, each thread's walk is long and
/// there are too few threads for one's wait to hide behind the others'. The same sums in the same
/// order, so the same bits. Larger products keep the walk of one step at a time, which was faster
/// there (results/qwen-kernels.md, the ninth pass). KEYHOLE_QUAD_AHEAD=0: none, as before.
const AHEAD_ROWS: usize = 300;

fn quad_ahead() -> bool {
    std::env::var_os("KEYHOLE_QUAD_AHEAD").is_none_or(|v| v != "0")
}

/// Whether a step's and a short run's layers read weights into the card's cache ahead of the
/// products that read them (k::fetch; KEYHOLE_FETCH=0: not, as before), each fetch beside a kernel
/// that waits on the memory more than it reads: the router's whole beside the write-back after the
/// token mixer (every layer); in the attention layers the indexer's q and k projections whole beside
/// the attention mixer's down product, the attention's output product's first FETCH_SEL bytes beside
/// the indexer's choice (KEYHOLE_BESIDE=0; else the input product runs there) and its next FETCH_CLS beside the attention
/// by class; in the linear layers their output product's first FETCH_OUT beside the delta rule; and in every layer the token
/// mixer's input matrix's first FETCH_IN beside the mixer's up product before it (KEYHOLE_FETCH_IN=0: not). Read cold, a small product waits on
/// the memory more than it reads: at Qwen4-35B-A3B's shapes kbench took the router's 40 runs 0.27 ms
/// of a step in the step and 0.14 alone with their 42 MB in the cache, the indexer's 10 runs 0.15 and
/// 0.06 (results/qwen-kernels.md, "The twenty-first pass"). A fetch writes nothing a kernel reads:
/// every bit is the same either way.
fn fetches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_FETCH").is_none_or(|v| v != "0"))
}

/// The workgroups of a fetch (k::fetch) at most: 16, each 32 KB a round. With 48 the fetches beside
/// the kernels that wait slowed those kernels more than the cache gave back (kbench, the twenty-first pass).
const FETCH_GROUPS: u32 = 16;
/// Bytes of a token mixer's output product that the fetches read (`fetches`): beside the delta rule,
/// beside the indexer's choice, and after those beside the attention by class. Larger fetches beside
/// the delta rule took longer than the cache gave back (kbench, the twenty-first pass).
const FETCH_OUT: usize = 4 << 20;
const FETCH_SEL: usize = 2 << 20;
const FETCH_CLS: usize = 4 << 20;
/// Of a token mixer's input matrix, beside the mixer's up product, which takes 7 to 9 us for 3 us of bytes. On an RX 7900 GRE
/// with UD-IQ4_XS, ms of a pass's layers up to their picks on the engine's clock, with none, 1, 2, 3 and 4 MiB: a run of
/// 1 4.76, 4.74, 4.73, 4.73, 4.75; of 3 5.46, 5.44, 5.38, 5.38, 5.43; of 4 5.84, 5.82, 5.75, 5.75, 5.81. Beside the down product
/// before it 2 MiB gained nothing (5.86), nor did the up matrix there (5.89).
const FETCH_IN: usize = 2 << 20;

/// Makes the kernel of a mixer's low-rank step, up product and output in one (k::mixer_up), for
/// a stream of `d`, `low` low rows and `inject` rows after them (none at the output), the up
/// product's weights in `format`: "q8" (Q8_0), "iq4" (IQ4_NL), "q4" (Q4_0) or "bf" (BF16): one position a
/// workgroup, for a short run a workgroup a position. At Qwen4-35B-A3B's shapes kbench took the layers up to their picks from
/// 6.62 and 6.65 ms to 6.46 and 6.50 a step, from 7.07 and 7.10 to 6.97 and 7.01 a run of 2, and
/// from 8.57 and 8.59 to 8.49 and 8.49 a run of 4. Of two positions a workgroup it was no faster
/// than the three kernels it stands for (7.02 and 7.15, 8.61 and 8.61), and of four it gave other
/// bits (`kbench rewrites mixer`; results/qwen-kernels.md, the tenth pass).
fn mixer_up(make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, kind: &'static str, format: &str, d: usize, low: usize, inject: usize) -> usize {
    let iq4 = matches!(format, "iq4" | "q4");
    // BF16's walk starts every row at word 0 (k::mixer_up_bf16); the others' start by row.
    let words = low / 32 * if iq4 { 4 } else { 8 };
    assert!(format == "bf" || d % k::period(words) == 0, "the up product's rows of the four streams of an element do not start their walks at the same word");
    let constants = vec![("ROWS", (4 * d) as f64), ("BLOCKS", (low / 32) as f64), ("PERIOD", d as f64), ("D", d as f64), ("CROW", (low + inject) as f64), ("INJECT", inject as f64)];
    let source = match format {
        "bf" => k::mixer_up_bf16(1),
        "q4" => k::q4_0(k::mixer_up(true, 1)),
        _ => k::mixer_up(iq4, 1),
    };
    make(kind, (source, constants))
}

impl Job {
    /// This job, with `other` beside it as the load's second set of shapes has it (`alt`), where there is one.
    fn or(mut self, other: Option<Job>) -> Job {
        self.alt = other.map(Box::new);
        self
    }

    /// The second set's job in this one's place, and this one beside it (`Qwen4::use_shapes`).
    fn swap(&mut self) {
        if let Some(alt) = self.alt.take() {
            let was = std::mem::replace(self, *alt);
            self.alt = Some(Box::new(was));
        }
    }

    /// The same job, never run: every grid of it without workgroups (`dispatch` passes it by). Where one set of shapes
    /// has a kernel that does what several do (`Job::but`) and the other does not, the other's place holds this.
    fn never(mut self) -> Job {
        self.grid[1] = 0;
        self.per = Per::None;
        if let Some(many) = &mut self.batch {
            many.iter_mut().for_each(|m| m.3[1] = 0);
        }
        self
    }

    fn groups(&self, count: usize) -> [u32; 3] {
        let mut g = self.grid;
        match self.per {
            Per::None => {}
            Per::X => g[0] = count as u32,
            Per::Y => g[1] = count as u32,
            Per::Z => g[2] = count as u32,
            Per::Short => g[1] = if count <= SHORT { count as u32 } else { 0 },
            Per::Long => g[1] = if count > SHORT { count as u32 } else { 0 },
            Per::LongBy(n) => g[1] = if count > SHORT { count.div_ceil(n) as u32 } else { 0 },
            Per::Upto(most) => g[1] = if count <= most { g[1] } else { 0 },
            Per::Past(most) => g[1] = if count > most { g[1] } else { 0 },
            Per::Between(least, most) => g[1] = if count > least && count <= most { g[1] } else { 0 },
            Per::Of(lengths) => g[1] = if lengths >> if count > SHORT { 0 } else { count } & 1 == 1 { count as u32 } else { 0 },
            Per::OfBut(lengths, from, to) => g[1] = if lengths >> if count > SHORT { 0 } else { count } & 1 == 1 && !(count > from && count <= to) { count as u32 } else { 0 },
            Per::PastBy(most, by, more) => g[1] = if count > most { (count.div_ceil(by) + more) as u32 } else { 0 },
        }
        g
    }

    /// The job for the runs that `fused` (step_shapes.rs) has no kernel for: a batch's pieces, and the steps and short
    /// runs of the lengths whose grids there have no workgroups. `long` where it has one for every length.
    fn but(mut self, fused: &[(usize, usize, [u32; 3])]) -> Job {
        let has = |count: usize| fused.iter().find(|f| count <= f.0).is_some_and(|f| f.2[1] > 0);
        match &mut self.batch {
            Some(many) => {
                if has(1) {
                    self.grid[1] = 0;
                }
                for m in many.iter_mut().filter(|m| m.0 <= SHORT && has(m.0)) {
                    m.3[1] = 0;
                }
            }
            None => {
                assert!(matches!(self.per, Per::Y), "a job for some runs alone takes its positions in y");
                self.per = Per::Of((1..=SHORT).filter(|&count| !has(count)).fold(1, |bits, count| bits | 1 << count));
            }
        }
        self
    }

    /// The job for a batch's pieces alone (more than SHORT positions): not run for a step or a
    /// short run, which have a kernel of their own in its place (k::mixer_up for the mixers'
    /// low-rank step, up product and output). A product's grids for those runs hold no
    /// workgroups (`dispatch` passes them by); another job's positions go in y (Per::Long).
    fn long(mut self) -> Job {
        self.alt = self.alt.map(|a| Box::new(a.long()));
        match &mut self.batch {
            Some(many) => {
                self.grid[1] = 0;
                for m in many.iter_mut().filter(|m| m.0 <= SHORT) {
                    m.3[1] = 0;
                }
            }
            None => {
                assert!(matches!(self.per, Per::Y), "a job for a batch's pieces alone takes its positions in y");
                self.per = Per::Long;
            }
        }
        self
    }

    /// The job without the runs of more than `least` positions (SHORT or more) and up to `most`: a batch's pieces of those
    /// lengths have a kernel of their own in its place (a mixer's up product and output in one, kquant_reads::mixer_up
    /// and mma::long_mixer_in). A product's kernels for those runs get no workgroups (each serves the runs up to its own
    /// most: the one that serves the runs past `least` is there twice, first for those up to `least`); another job
    /// keeps its other lengths (`Per::OfBut`), and where it is left without runs twice, they are one stretch of lengths.
    fn not_for(mut self, least: usize, most: usize) -> Job {
        assert!(least >= SHORT && most > least, "runs past the short ones");
        self.alt = self.alt.map(|a| Box::new(a.not_for(least, most)));
        match &mut self.batch {
            Some(many) => {
                if !many.iter().any(|m| m.0 == least) {
                    let at = many.iter().position(|m| m.0 > least).expect("a product's kernel for every length of run");
                    let upto = (least, many[at].1, many[at].2.clone(), many[at].3);
                    many.insert(at, upto);
                }
                assert!(many.iter().any(|m| m.0 == most), "the runs a product's kernels serve end elsewhere");
                many.iter_mut().filter(|m| m.0 > least && m.0 <= most).for_each(|m| m.3[1] = 0);
            }
            None => {
                self.per = match self.per {
                    Per::Y => Per::OfBut(!0, least, most),
                    Per::Long => Per::OfBut(1, least, most),
                    Per::Of(lengths) => Per::OfBut(lengths, least, most),
                    Per::OfBut(lengths, from, to) if to == least => Per::OfBut(lengths, from, most),
                    Per::OfBut(lengths, from, to) if from == most => Per::OfBut(lengths, least, to),
                    _ => panic!("a job left without some long runs takes its positions in y, and is left without one stretch of lengths"),
                }
            }
        }
        self
    }
}

/// A layer's runs: up to the token mixer's input h (section 4.2, steps 1 and 2); then the rest,
/// up to the router's picks (steps 3 to 6), which are handed to the CPU; then the shared expert
/// and the picked experts VRAM holds. And for a batch, the next layer's router on this layer's
/// h′: a guess at what it picks, to read ahead (none for the last layer). And for a step's or
/// short run's hand-off in one piece, the picks that also write themselves, and h′ where the CPU
/// computes one of a position's picks, into its memory in RAM (k::pick_host), in place of the last
/// of `rest` and the hand-off's two copies (`Enc::encode_layer`; KEYHOLE_HAND=0: none, the copies
/// as before).
struct Layer {
    mixer: Vec<Job>,
    rest: Vec<Job>,
    vram: Vec<Job>,
    guess: Vec<Job>,
    hand: Option<Job>,
}

pub struct Qwen4 {
    /// The moves that arrive late and the thread that packs them (`moves::Late`). First, so that
    /// it is dropped first: its thread is done with the buffers below before they go.
    late: moves::Late,
    /// A prompt's piece's moves by the copy engine, and the thread that gives it their copies
    /// (`moves::Pieces`), made at the first piece that trades: dropped early as `late` is.
    pieces: Option<moves::Pieces>,
    /// The store's RAM as the GPU's own, for the scratch (`direct::Direct`); its memory is given
    /// back before the store's RAM goes (`Drop`).
    direct: Option<direct::Direct>,
    gpu: Gpu,
    store: Store, // the experts in RAM, and the file's reads
    head: Option<Head>,
    pub layers: usize,
    pub vocab: usize,
    pub experts: usize, // routed, per layer
    pub used: usize,    // per layer and token
    pub ctx: usize,
    pub pos: usize,
    pub d: usize, // the width of a stream
    /// Most positions `batch` runs together; a longer prompt goes in pieces of this many. Set
    /// higher than `open` was given, it stays at that.
    pub batch_max: usize,
    made: usize,   // positions a batch's buffers hold: what `open` was given
    broken: bool,  // a step or batch failed half way: the sequence must start over (`rewind`, `restart`)
    /// Never wait for the SSD (`never_wait`, module documentation): a step's router picks among
    /// the experts VRAM and RAM hold. A batch still routes exactly.
    pub no_wait: bool,
    /// Never waiting, an expert the router wanted and did not get is read into RAM the
    /// `wanted`-th time that happens, and held from then on.
    pub wanted: usize,
    wants: Vec<u32>, // [expert]: times wanted and not held since it was last read in for it
    /// Never waiting, which of those are read and with how many uses they enter RAM
    /// (KEYHOLE_READ_RULE, `ReadRule`); None: each one, with the count it had.
    read_rule: Option<ReadRule>,
    table: Vec<u8>,  // never waiting, the embedding table, as in the file
    kept: Vec<u32>,  // never waiting, `slot` when the mode was switched on: what `restart` puts back
    mask: Buffer,    // [layer][16 words]: which experts the layer's router may pick, for `pick`
    mask_host: Buffer, // in RAM: the same, written by the CPU as a step goes, copied in by the GPU
    mask_out: *mut u8,
    mask_exact: bool, // `mask` holds every expert, and `rule` is exact's
    rule: Buffer,     // qwen4_kernels.rs PICK's Rule
    /// Never waiting, what stands in for a pick that neither VRAM nor RAM holds (PICK's Rule):
    /// 0, the best expert they hold, with its own weight; 1, none, the others'
    /// weights rescaled; 2, none, the others' weights as they were. 0 by measurement: teacher-
    /// forced on 250 tokens after code.bin and after the prose prompt, mean KL from exact 2.3e-2
    /// and 6.2e-2 against 5.2e-2 and 6.1e-2 for 1, 3.4e-2 and 5.7e-2 for 2.
    pub stand: u32,
    /// Never waiting, how many of a layer's heaviest picks are waited for if not held. 1 by
    /// measurement: KL 2.3e-2 and 2.6e-2 (prose's down from 6.2e-2) for some 3% of the speed;
    /// 3 gave 1.3e-2 and 2.6e-2 for 9%.
    pub wait: u32,
    /// And the least weight among the layer's wanted at which one of those is waited for
    /// (--wait-share; 0: whatever its weight, the rule as it was).
    pub share: f32,
    /// Where each expert is: [layer * experts + expert] -> its slot in its layer's VRAM buffer,
    /// or NONE: then the CPU computes it, from RAM.
    slot: Vec<u32>,
    slots: Vec<Buffer>, // [layer]: its part of `slot`, for the router's picks
    hot: Vec<Buffer>,   // [layer]: the buffer its VRAM experts are in, packed (kernels::pack_expert): the shared buffer `home` names
    /// The shared buffers (`open_with`): each holds an attention layer's keys, or its values,
    /// from byte 0 on, `key_bytes` a position, and from slot `first` on the VRAM experts of the
    /// layers whose `home` it is. `first` is the slots the context's positions have reached
    /// (`make_room`): the experts have what the context has not, and leave as it fills.
    /// `first` counts slots of the largest expert (`Store::expert_bytes`); a buffer whose slots
    /// are smaller (`ones`) has its first expert at `below(first, ..)`.
    first: usize,
    /// [layer]: the bytes of a slot of its experts' buffer (layout.rs `slot_sizes`): each layer's
    /// own size in a file whose layers' experts differ in size, the largest otherwise.
    ones: Vec<usize>,
    key_bytes: usize,
    home: Vec<usize>,
    held: Vec<usize>,  // [shared buffer]: the experts the load put in it: as many are in it again when a context starts again (`come_back`)
    kept_first: usize, // never waiting, `first` when the mode was switched on: what `restart` puts back
    /// KEYHOLE_HEAD_ROOM=1: the drafting head's keys and its values, each a buffer made for the
    /// whole context at `key_bytes` a position, are homes of experts too, in what the context has
    /// not reached (`open_with`): their places among the shared buffers (`home`), after the
    /// attention layers' and the rows' block. The head files every position's, whatever
    /// KEYHOLE_KVRAM caps, and its draft steps some past a run's: they reach `head_first` slots
    /// (`make_room`, `head_reach`). None: the head's buffers hold its keys and values alone.
    head_room: Option<[usize; 2]>,
    head_first: usize,
    kept_head_first: usize, // never waiting, as `kept_first`
    head_room_note: Option<String>, // what the load says of KEYHOLE_HEAD_ROOM where it was asked for and not taken
    warm: Vec<u32>,    // [expert]: how often the warm-up used it: of experts used as little lately, the one that leaves VRAM first
    mover: Buffer,     // an expert's room in VRAM: one moves to another slot of its buffer through it (wgpu copies between two buffers only)
    room_x: usize,     // a position counts this many times for the room (KEYHOLE_ROOM_X; 1): for the gates, whose 46 tokens reach no slot
    lend: Option<Lend>, // the batch's rows lent to experts while no long piece runs (KEYHOLE_LEND)
    probe: Option<(Result<(u64, u64), Option<(u64, u64, u64)>>, f64)>, // where KEYHOLE_LEND asked for it: VRAM's budget and use holding all a lent load holds (Gpu::vram_holding), and the seconds that took (`lending`)
    pub in_vram: usize,
    /// No expert moves into VRAM, during a batch or after a step (module documentation): then a
    /// batch gives a step's numbers to the bit, and a run its own again whatever came before.
    pub still: bool,
    /// Most experts a step moves into VRAM (`trade`; BY_MODE: MOVES of the mode it writes in), and
    /// how much each expert was used lately, which decides them.
    pub moves: usize,
    recent: tiers::Recent,
    by_worth: bool, // RAM keeps its experts by worth (store.rs), not by last use
    /// How often written tokens (`step`, not a prompt's runs) used each expert. In a piece's
    /// trades such an expert outranks every expert they did not use (`written_first`; with
    /// KEYHOLE_WRITTEN=0 in the environment: by the piece's counts alone, as before).
    /// It is forgotten with the context (`reset`: a conversation is not ruled by the one before,
    /// and never waiting a restart repeats), but for what a warm-up counted (`written_from`).
    written: Vec<u32>,
    seeded: Vec<u32>,
    pub written_first: bool,
    /// The attention's keys and values are 16-bit floats (KEYHOLE_KV16; `open_with`).
    pub kv16: bool,
    turn: [usize; 8], // the tokens written since the last prompt, their picks from VRAM, RAM and the SSD, and those stood in for (KEYHOLE_TURNS); the passes that wrote them, the drafts made and kept
    /// Writing with the head, the passes since the load by the drafts each made and kept
    /// ([made][kept]), for `run`'s account of them.
    pub drafted: [[usize; SHORT]; SHORT],
    moves_due: usize, // positions a checking run kept whose moves are still to be made (`moves_made`)
    /// A pass's run of one position is under way (`pass`): with `behind`, its moves are left to the
    /// next pass's first draft step, as a checking run's are, and the head's run on it goes behind
    /// its output.
    pass_step: bool,
    /// The next pass's first draft step, run behind the last pass's output on a guess
    /// (`guess_step`): its position, its token, and whether it came after a checking run.
    /// `head_run` takes it.
    guess: Option<(usize, u32, bool)>,
    guess_out: bool,                  // a guessed step went whose event no one has seen set yet
    /// The commands behind a run's last layer, held for one submission (step.rs `one_submit`).
    behind_last: Option<Vec<wgpu::CommandBuffer>>,
    /// Those commands as the maker thread encoded them during the run (draft.rs `Behind`).
    behind_made: Option<draft::Behind>,
    head_wait: Option<vk::Event>,     // the event of the step `head_top` reads next, where it is not `Head::top_host`'s
    head_read: Option<*const u32>,    // where that step's ten are in RAM, where it is not `Head::top_host`'s place (a chain's slot)
    /// The draft steps run on the GPU behind the next pass's first on its guess (`Chain`), as far
    /// as the pass has read them: `head_run` takes the steps that are the pass's own.
    chain_now: Option<draft::ChainNow>,
    /// Of the next run's work before its rows, what a pass did while it waited for its draft
    /// steps (`get_ready`): its moves arrived, the leavers sent back, the events cleared; and
    /// whether the pass may do it now (its moves planned, none being packed).
    ready: [bool; 3],
    ready_ok: bool,
    /// The logits a caller's pick needs, sent into RAM as few (few.rs, KEYHOLE_FEW=1).
    few: Option<few::Few>,
    /// The guessed first steps since the load ([after a pass of one position, after a checking
    /// run][made, held]), for `run`'s account of them.
    pub guessed: [[usize; 2]; 2],
    /// The draft steps after a pass's first since the load: [run in a chain behind the output and
    /// read by the pass, run by the pass itself after a chain] (`Chain`), for `run`'s account.
    pub chained: [usize; 2],
    /// Writing with the head (`write`): the most drafts a pass makes (0: the head, if loaded,
    /// only keeps its cache up), and the confidence the head must keep for a further draft
    /// (BY_RULE: SURE, by the mode the pass writes in).
    pub draft: usize,
    pub sure: f64,
    /// Writing with the head: the context's tokens and the copies out of them (lookup.rs), where
    /// KEYHOLE_LOOKUP leaves them on.
    lookup: Option<lookup::Lookup>,
    /// What the caller says of the passes that follow, for `floor`: None, it takes the most
    /// likely token; Some(calls), it draws, and what is being written is a call or is not.
    pub sampled: Option<bool>,
    /// What the caller's next draws will be, where it draws one number a token and knows it
    /// (`sampling::Draws`): set before each pass, None where a token is not drawn so (the most
    /// likely, a forced token).
    pub draws: Option<crate::sampling::Draws>,
    head_ten: Vec<(u32, f32)>, // the last draft step's ten most likely tokens and their logits (`head_top`)
    /// KEYHOLE_REJECT=1: the drafts of the pass under way that were drawn from the head's
    /// distribution (draft.rs `reject_draft`), by their place among the drafts: the draft, whether it
    /// is another token than the head's most likely, and the distribution it was drawn from.
    rejecting: Vec<Option<(u32, bool, Vec<(u32, f64)>)>>,
    /// KEYHOLE_REJECT=1: the drafts drawn from the head's distribution, of them the tokens other than
    /// its most likely, and of each the drafts kept.
    pub rejects: [usize; 4],
    /// The recurrent layers' state has `copies` copies, the most drafts and one (k::RING), and
    /// is now in copy `ring`.
    copies: usize,
    ring: usize,
    replay: Option<replay::Replay>, // a run's state in one copy: the kept positions walked again (replay.rs)
    hist: (usize, usize), // the n-gram history's update: its layer, and its place among that layer's first runs (`take_back`)
    /// The experts the last step's moves and the keys took out of VRAM, back into RAM once the
    /// next run's rows are asked for (`send_back`); each with its place in `back` if the GPU
    /// copied it there, else read from the file.
    left: Vec<(u32, Option<usize>)>,
    /// The picks of the positions the last pass took back, as `routed` has those that stay, until its moves
    /// are made (moves.rs `Rule::back`; empty where they do not count).
    unkept: Vec<u32>,
    trading: moves::Rule, // how a written token's moves choose
    /// Memory in RAM that a step's moves have the GPU copy the experts they take out of VRAM
    /// into, as VRAM holds them, before the ones that come take their slots: RAM gets them from
    /// there (`Store::prefetch_from`), not from the drive, and their event says when they are
    /// there. None with KEYHOLE_BACK=0 in the environment: they are read from the file again.
    back: Option<Back>,
    /// A piece of at least `long` positions computes its experts by expert on the GPU, those
    /// of RAM that `scratch_from` positions or more picked through the scratch (--scratch-from N);
    /// None: as `scratch_threshold` says.
    pub long: usize,
    pub scratch_from: Option<usize>,
    /// A piece of fewer positions trades no experts (TRADES; 0: every piece trades).
    pub trades: usize,
    grouped: Grouped, // a long piece's experts by expert (`long`)
    pair: Option<Box<pairs::Pair>>, // KEYHOLE_PAIRS: a pair's second piece's runs and rows (pairs.rs)
    moved_host: Buffer, // in RAM: the experts a step moves, packed for VRAM, for the GPU to copy in
    moved_out: *mut u8,
    moved_room: usize, // experts that memory holds
    /// The moves' buffers as the copy engine takes them (`Gpu::dma`), where there is one: a pass's
    /// moves are then copied on it, beside the draft steps (`Qwen4::moves_dma`).
    copier: Option<moves::Copier>,
    /// Copies given to the copy engine and not yet waited for: the checking run, which reads the
    /// slots they fill, waits for them first (`Qwen4::copied`).
    copying: Vec<crate::gpu::Copying>,
    /// The VRAM budget Windows gives the process and what it used once loaded (`Gpu::vram`).
    pub vram: Option<(u64, u64)>,
    many: Vec<cpu::Many>, // the CPU's experts: a batch's that RAM holds, then each CHUNK it reads; a step's that are there, then those it waits for
    embedding: u64,       // file offset of token_embd
    embed_typ: u32,       // its ggml type: Q8_0, in unsloth's files a K-quant or IQ4_NL (docs/quants.md), or BF16
    row_reads: RowReads, // the readers of the embedding and n-gram tables' rows (`rows_ask`)
    ngram_reads: Option<RowReads>, // the n-gram table's own, where it is in another file than the embedding (`ngram_reader`)
    rows_waited: f64,    // seconds the last step waited for its n-gram rows, at the layer before the one that needs them
    ngram: Ngram,
    before: [Option<u32>; 2], // the tokens at p − 1 and p − 2
    /// The token that stands where a picture's row is read (`Picture`).
    pub image_token: u32,
    pictures: Vec<Picture>, // of the sequence, by place (`see`)
    rope: Buffer,           // the rotary table, [place][32 cosines, 32 sines]: a text's until a picture is seen (`pictured`)
    turns: Vec<f32>,        // its frequencies
    turned: bool,           // a picture has been seen: every run writes its places' rows of the table
    /// The staging buffers a park and a take back copy through (park.rs, `stage`), made at the first, each way:
    /// the buffer and its mapped address. Memory of `Gpu::host` is never freed, so one made at every copy
    /// stayed for good, 64 MB each way at every switch of conversations.
    stages: [std::sync::OnceLock<(Buffer, usize)>; 2],
    pipes: Vec<ComputePipeline>,
    kinds: Vec<&'static str>, // [pipeline]: what it computes, for `time_gpu`
    /// The shapes of this load's kernels (crate::tune): one set, or two where `engine tune` asked for a second
    /// (`use_shapes`, twin.rs); which runs now; and where the first came from: this card's tune, its family's built-in
    /// set or none (`tune`, as /health and /v1/models say it).
    shapes: Vec<crate::tune::Set>,
    shapes_now: usize,
    pub tune: crate::tune::State,
    labels: Vec<String>,      // [pipeline]: its constants, for `time_gpu`
    layer: Vec<Layer>,
    output: Vec<Job>,
    output_all: Vec<Job>,  // the output of every position of a short run, on the run's own rows
    logits_all: Buffer,    // [position][vocab], of a short run
    short: usize,          // most positions of a short run: SHORT, or what the buffers hold if that is less
    params: Buffer, // the run's `Pos`
    h: Buffer,      // [position][d]: the token mixer's input
    hm: Buffer,     // [position][d]: h′, the MoE's input
    picked: Buffer, // [position][3 used]: the picks, their weights, the wanted
    cpu_in: Buffer, // [position][d]: the RAM experts' sum the layer adds, or the embedding
    ple_in: Buffer, // [position][d]: E, the token's n-gram rows
    state: Vec<Buffer>, // what a sequence carries: S, the convolution windows, the n-gram history; zeroed by `reset`
    raws: Vec<Buffer>,  // each attention layer's ring of the indexer's raw keys, `raw_ring` positions of it (k::IDX_PREP)
    pooled: Vec<Buffer>, // each attention layer's pooled keys, a row of 128 a block of four positions (k::IDX_POOL): for `park`
    filed: Vec<Buffer>,  // the shared buffers that hold the attention layers' keys and values from byte 0 on, `key_bytes` a position: for `park`
    attn_rows: [Buffer; 4], // the attention's rows of a run: q, qkv, att and the indexer's choice (KEYHOLE_DUMP_ATTN)
    raw_ring: usize,
    checkpoints: Vec<Checkpoint>, // of the sequence so far, by position (`keep`, `rewind`)
    pinned: [Option<usize>; keep::STAYS],   // the positions of those among them that stay whatever `leaves` says, by `Stay` (`pin`)
    spare: Vec<Buffer>,           // the memory of checkpoints that are gone, for the next ones
    logits_buffer: Buffer,
    record_buffer: Buffer, // with `record`: h of every layer, [layer][RECORDED][d]
    rows: Rows,
    start_host: Buffer, // in RAM: the embedding and E of a step, for the GPU
    start_out: *mut u8,
    x_host: Buffer, // in RAM: h′ and the picks of a step's layer, for the CPU
    x_back: *const u8,
    cpu_host: Buffer, // in RAM: the RAM experts' sum, for the GPU
    cpu_out: *mut u8,
    cpu_bar: Option<*mut u8>, // cpu_in where it is in VRAM the CPU writes: a run in one piece's CPU part writes its sums there (encode.rs `join_bar`)
    long_x: Option<batch::LongX>, // a long piece's h′ to the CPU by the copy engine (batch.rs `LongX`)
    events: Vec<[vk::Event; 2]>, // [layer]: h′ and the picks are in x_host; the CPU's sum is in cpu_host
    warm_up: Option<WarmUp>,     // a step's read of the next layer's weights while the GPU waits for the CPU
    busy: Option<busy::Busy>,    // a piece's card kept busy while it waits for the CPU's experts
    warm_share: bool,            // the warm-up only while the CPU computes SHARE of the picks or more (KEYHOLE_WARM=share)
    warm_now: bool,              // the run under way has the warm-up (`Qwen4::warming`)
    split: Option<Box<Split>>,   // with the head, a pass's checking run in two half-runs
    cpu_share: f64,              // of the runs' picks, the share the CPU computed: a running mean, a run's weighing 1/32 (`step_inner`)
    /// The next runs' commands, made while a run's CPU waits for its picks (`step_inner`,
    /// `ahead_for`), each as far as it is made.
    ahead: Vec<Made>,
    reels: reels::Reels, // written runs' commands recorded once (KEYHOLE_RAW_RUNS)
    logits_staging: Buffer,
    /// Where a run in one piece leaves its logits in RAM, where it is mapped, and the event the GPU
    /// sets behind them (`Enc::encode_end`, `step_inner`). Through `logits_staging` and wgpu's
    /// mapping, a run of one position's logits were in the CPU's hands some 0.1 ms after their copy
    /// into RAM was done. None with KEYHOLE_BETWEEN=0 (`encode::between`): through `logits_staging`.
    logits_ram: Option<(Buffer, *const u8, vk::Event)>,
    logits: Vec<f32>,
    sum: Vec<f32>,
    pub stats: Stats,
    /// With `record`, of the last `step` or `batch`: h′ and h of every position and layer,
    /// [position][layer][d] each.
    pub record: bool,
    /// With `run --passes OUT.bin` (foresight.rs `Passes`), what the runs of the model and the
    /// moves did since it was last written out; None without the flag.
    passes: Option<Vec<u8>>,
    pub inputs: Vec<f32>,
    pub mixed: Vec<f32>,
    /// The picks of the last `step` or `batch`: [position][layer][used], best first.
    pub routed: Vec<u32>,
    /// With KEYHOLE_TRACE=FILE, a line of hashes per layer of every step and batch, to find where
    /// two runs first differ (`traced`).
    trace: Option<io::BufWriter<File>>,
    /// With Some (`engine back --trials`), every layer of every position of a run in one piece as
    /// the CPU's part saw it (`Mark`). Kept in memory, so that two reads in one process can be
    /// held against each other without the trace's other way of making the commands (`whole`).
    marks: Option<Vec<Mark>>,
    /// With marks: where each layer's join copies cpu_in as the GPU has it after its wait (in RAM,
    /// a short run's rows a layer), for the next layer's CPU part to hold against the sum it wrote.
    seen: Option<(Buffer, *const u8)>,
    /// With `seen`: the CPU's sums of the run's last two layers as it wrote them, and a line for
    /// each layer whose sum the GPU had otherwise after its join: what it had instead.
    sums_written: [Vec<f32>; 2],
    stale: Vec<String>,
    times: Option<Times>, // with KEYHOLE_TIMES: where a step's time goes
    jobs: Option<jobs::Jobs>, // with KEYHOLE_JOBS: what every kernel of a written pass takes (jobs.rs)
    scores: Option<crate::scores::Scores>, // with KEYHOLE_SCORES: the router's best experts, written (scores.rs)
    watch: Option<Watch>, // with KEYHOLE_BUDGET: a line a second of VRAM and of the tokens written
    kvram: Option<kvram::KvRam>, // with KEYHOLE_KVRAM: old positions' keys and values in RAM (kvram.rs)
    /// `engine dump` (commands.rs `dump`): a staging buffer the head's catch-up runs copy the model's residual rows into,
    /// a row of position p at (p - the first position) rows from its start, and that first position.
    dump: Option<(wgpu::Buffer, usize)>,
}

/// Experts `ids`, all in RAM, packed for VRAM one after another into `out`, as
/// kernels::pack_expert packs one (qwen4exp's experts have no biases), a matrix per task. Of
/// K-quants each as kquant_kernels::pack_expert lays it out, in a slot of `expert_bytes` (the
/// largest expert of any layer), the rest of the slot zero; an expert a task.
fn pack(store: &Store, ids: &[u32], out: &mut [u8]) {
    assert!(out.len() >= ids.len() * store.expert_bytes(), "too little room");
    let to = out.as_mut_ptr() as usize;
    // Safety: `out` holds the experts one after another, `expert_bytes` each.
    unsafe { pack_to(store, ids, &(0..ids.len()).map(|i| to + i * store.expert_bytes()).collect::<Vec<usize>>(), store.expert_bytes()) }
}

/// `pack`, each expert into a place of its own: `places[i]` the address of `room` bytes, at least
/// what the expert takes: `expert_bytes`, or of K-quants its layer's slot in VRAM (`Qwen4::ones`),
/// the rest of which is made zero.
///
/// Safety: every place is writable for `room` bytes, and no two overlap.
unsafe fn pack_to(store: &Store, ids: &[u32], places: &[usize], room: usize) {
    assert!(places.len() == ids.len(), "a place for every expert");
    if !store.kinds.is_empty() {
        let (one, cols, ff) = (room, store.cols, store.ff);
        // Each expert's matrices with their packings, and the bytes its layout takes of its slot.
        let experts: Vec<([(&[u8], crate::kquants::Kq); 3], usize)> = ids
            .iter()
            .map(|&id| {
                let kinds = store.kinds[id as usize / store.experts];
                ([0, 1, 2].map(|part| (store.matrix(id, part), kinds[part])), crate::kquant_kernels::Layout::new(cols, ff, kinds).bytes())
            })
            .collect();
        // Task i writes the i-th expert's place, and no other.
        cpu::run(ids.len(), &|i| {
            let (matrices, bytes) = experts[i];
            let slot = unsafe { std::slice::from_raw_parts_mut(places[i] as *mut u8, one) };
            crate::kquant_kernels::pack_expert(matrices, cols, ff, &mut slot[..bytes]);
            slot[bytes..].fill(0);
            crate::gpu::wrote_host(); // `out` is a host buffer the GPU copies from, and this task's thread wrote it
        });
        return;
    }
    pack_from(&pack_sources(store, ids), places, store.matrix_bytes(), store.format.head(), store.format.body(), None);
}

/// Where each matrix of `ids` is in RAM, for `pack_from`: gate, up and down of each, as
/// (address, bytes).
fn pack_sources(store: &Store, ids: &[u32]) -> Vec<(usize, usize)> {
    ids.iter().flat_map(|&id| (0..3).map(move |part| store.matrix(id, part)).map(|m| (m.as_ptr() as usize, m.len()))).collect()
}

/// Of K-quants (`kq`): each expert's packings, in the order of the places, and the experts'
/// width and their own (`Store::cols`, `ff`).
type Kinds<'a> = Option<(&'a [[crate::kquants::Kq; 3]], usize, usize)>;

/// `pack_to` of the experts whose matrices `sources` names (`pack_sources`), each into its
/// place, `places[i]` the address of the i-th expert's: split into three matrices of `matrix`
/// bytes (IQ4_NL, Q8_0), or of K-quants each by its packing at its place in the expert's layout
/// (`kq`; kquant_kernels::pack_expert's, the rest of the slot left as it was).
///
/// Safety: every source is readable and stays unchanged until this returns; every place is
/// writable for an expert's bytes, and no two overlap.
unsafe fn pack_from(sources: &[(usize, usize)], places: &[usize], matrix: usize, head: usize, body: usize, kq: Kinds) {
    assert!(sources.len() == 3 * places.len() && kq.is_none_or(|(kinds, ..)| kinds.len() == places.len()), "three matrices an expert");
    cpu::run(sources.len(), &|i| unsafe { pack_task(i, sources, places, matrix, head, body, kq) });
}

/// `pack_from` on the calling thread alone, one task after another: for the thread that packs a
/// prompt's moves that arrive late (`moves::Mover`) while the pool computes the CPU's experts.
/// Through the pool, which takes one call at a time, a layer's experts would wait for it.
///
/// Safety: as `pack_from`'s.
unsafe fn pack_alone(sources: &[(usize, usize)], places: &[usize], matrix: usize, head: usize, body: usize, kq: Kinds) {
    assert!(sources.len() == 3 * places.len() && kq.is_none_or(|(kinds, ..)| kinds.len() == places.len()), "three matrices an expert");
    (0..sources.len()).for_each(|i| unsafe { pack_task(i, sources, places, matrix, head, body, kq) });
}

/// Task i of `pack_from`: matrix i % 3 of expert i / 3 at its place, and no other.
///
/// Safety: as `pack_from`'s.
unsafe fn pack_task(i: usize, sources: &[(usize, usize)], places: &[usize], matrix: usize, head: usize, body: usize, kq: Kinds) {
    let (at, bytes) = sources[i];
    let src = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
    match kq {
        None => kernels::split(src, unsafe { std::slice::from_raw_parts_mut((places[i / 3] + i % 3 * matrix) as *mut u8, matrix) }, head, body),
        Some((kinds, cols, ff)) => {
            let (kind, gate) = (kinds[i / 3][i % 3], crate::kquant_kernels::Layout::new(cols, ff, kinds[i / 3]).gate);
            let bytes = crate::kquant_kernels::vram_bytes(kind, ff, cols);
            crate::kquant_kernels::pack(kind, src, unsafe { std::slice::from_raw_parts_mut((places[i / 3] + i % 3 * 16 * gate) as *mut u8, bytes) });
        }
    }
    crate::gpu::wrote_host(); // `out` is a host buffer the GPU copies from, and this task's thread wrote it
}

/// FNV-1a over 32-bit words: equal hashes, the same bits.
/// Layer `l`'s mask for its router into mask_host (at `mask_out`), for the GPU to copy in: the
/// experts VRAM holds (`slot`) or RAM holds (RAM from the moment a read starts).
fn mask_to_host(slot: &[u32], store: &Store, experts: usize, mask_out: *mut u8, l: usize) {
    let mut words = [0u32; 16];
    for e in 0..experts {
        let id = l * experts + e;
        if slot[id] != NONE || store.holds(id as u32) {
            words[e / 32] |= 1 << (e % 32);
        }
    }
    // Safety: mask_host holds MASKS bytes a layer and is mapped for the program's life; the
    // GPU copies layer l's only after the CPU sets the event that follows this write.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mask_out.add(l * MASKS as usize), MASK as usize) };
    crate::gpu::wrote_host(); // the first layer's is handed over by a submission, not an event
}

/// A layer of a position as the CPU's part of a run saw it (`Qwen4::marks`): the hash of the h′
/// the GPU handed over, where the CPU computes one of the position's picks (the GPU writes it only
/// then: 0 elsewhere), of the picks with their weights, and of the CPU's sum; and whether the h′
/// and picks read again after the sum were other than at first.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Mark {
    pub(super) pos: usize,
    pub(super) layer: usize,
    pub(super) h: u64,
    pub(super) picks: u64,
    pub(super) sum: u64,
    pub(super) moved: bool,
    /// The hash of the layer before's CPU sum for the position as the GPU had it after its join
    /// (`Qwen4::seen`), to hold against that layer's `sum`; 0 at the first layer.
    pub(super) seen: u64,
}

fn fnv(words: impl Iterator<Item = u32>) -> u64 {
    words.fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ w as u64).wrapping_mul(0x100_0000_01b3))
}

fn fnv_f(values: &[f32]) -> u64 {
    fnv(values.iter().map(|v| v.to_bits()))
}

/// A layer's table of VRAM slots as the router's picks read it.
fn slot_bytes(slots: &[u32]) -> Vec<u8> {
    slots.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests;
