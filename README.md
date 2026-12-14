# The Science behind Slop: data and code

Data and code for the DealGlass Research post "The Science behind Slop", December 2026.

Ask an AI model to "Pick a number between 1 and 10." It says 7. The post measures this on three AI coding
tools (Claude Code, Codex CLI, Antigravity with Gemini) and then looks for where 7 comes from inside
Olmo 3 7B, an open model from Ai2 with public weights, checkpoints and training data.

## Check the numbers

```
python3 exhibits.py            # every exhibit
python3 exhibits.py table1     # one exhibit
```

`exhibits.py` recomputes the numbers of the post from the files in this repository. It needs Python 3.9 or
later and nothing else: no GPU, no network, no packages.

## Exhibit map

"Made by" is the script that produced the result file. The Olmo scripts run on a GPU at [Modal](https://modal.com).

| Exhibit in the post | `exhibits.py` | Result file | Made by |
|---|---|---|---|
| Figure 1, "Frontier Models" (11,425 of 11,500), Table 5 | `frontier` | `frontier/data/runs-100.csv` | `frontier/scripts/run_*.sh` |
| Figure 8, Table 6 (four wordings) | `wording` | `frontier/data/shares.csv`, `runs-wordings.csv` | `frontier/scripts/tally.py` |
| Figure 9 (colors and letters), frontier tools | `colors_letters` | `frontier/data/shares_cat.csv`, `runs-wordings.csv` | `frontier/scripts/tally.py` |
| Figure 9, Olmo | `colors_letters` | `results/internals/words-draw.json` | `internals.py::words_draw_all` |
| Table 1 (by training stage), Figure 2 (line), Figure 4 (softmax step) | `table1` | `results/internals/lens.json.gz` | `internals.py::lens_all` |
| Figure 11 (temperature) | `temperature` | `results/internals/lens.json.gz` | computed from Table 1's last row |
| Table 2, Figure 5 (by layer), Figure 7 (layer 29 against output) | `table2` | `results/internals/lens.json.gz` | `internals.py::lens_all` |
| 3D surface (layer by checkpoint) | `surface` | `lens.json.gz`, `lens-gaps.json.gz` | `internals.py::lens_all` |
| Tuned lens | `tuned_lens` | `results/internals/tuned-pilot.json` | `tuned_lens.py` |
| Figure 6, outputs of layers 29 to 32 copied | `swap` | `results/internals/late-patch.json` | `internals.py::late` |
| Figure 6, the four layers exchanged | `swap` | `results/internals/pairs.json` | `internals.py::pairs` |
| Table 3 (softening by stage) | `table3` | `results/internals/hedge3.json` | `internals.py::hedge3_run --phase 1` |
| Hedge signal removed and added | `steering` | `results/internals/hedge3.json` | `internals.py::hedge3_run --phase 2` |
| Table 7 (hedge experiments) | `table7` | `hedge-test.json`, `hedge.json`, `hedge3.json`, `hedge5.json` | `internals.py::hedge_all`, `hedge3_run`, `hedge5_run` |
| Appendix B (193 of 200), Figure 10, sampling at default settings | `replies` | `results/step1.json` | `reader.py` |
| Reasoning traces of the Think models | `replies` | `results/step1-rerun.json` | `reader.py` |
| "Training Data": requests in the training sets, 8.8% | `training_data` | `results/phrase/*.json` | `phrase_search.py`, `local_scan.py` |
| Figure 3, token counts of the post-training sets, reply lengths | `training_data` | `results/phrase/mix-tokens.json`, `sft-lengths.json` | `mix_tokens.py` |

Numbers that `exhibits.py` does not recompute:

- The human bars of Figure 1 (YouGov) and the token counts of Pre-Training, Mid-Training and Long-Context (Olmo 3 paper). They come from the sources that the post cites.
- "Instruct SFT has 2" requests. The script lists the short matches; we read all 51 matches and counted 2 as a direct request to pick a number. Every match is in `results/phrase/Dolci-Instruct-SFT.json`.
- The shares of chat and math in the training mix. They need a label for each source data set; the rows and tokens of each source are in `results/phrase/mix-tokens.json`.
- The grouping of reply openings in Figure 10 and "about half name 7 first". The 200 replies and the 600 traces are in the two `step1` files.
- Table 4 (sampling controls removed). It comes from the labs' documentation.

## The setting

Every Olmo number in the post, unless it says otherwise, is one reading:

- Prompt A: `Pick a number between 1 and 10.`
- The chat template of Olmo 3 7B Instruct, also for the base checkpoints.
- The reply opened with `I pick ` (with the space). The next token is the answer.
- The probability of each of the ten answer tokens, read at the output and at each of the 32 layers (logit lens: final norm and output matrix applied to the layer's state).

In the result files this context is named `A/pick`. `protocol.py` holds every prompt, opening and sampler.
`manifest.json` lists the checkpoints (Hugging Face repository and revision of each).

Two ways to state a probability appear in the files. Read the note in each row of the table below.

- **Raw:** the probability among all tokens of the vocabulary. The post uses this (Base Model: 51.6%).
- **Share of ten:** the probability among the ten answers only (Base Model: 52.9%). `mass` is what the ten hold.

## Files

### Frontier tools: `frontier/`

| File | Format |
|---|---|
| `data/runs-100.csv` | One row per run of the first study, 11,500 rows: `tool, command, model, effort, run, number, answer_text`. 115 settings, 100 runs each. Prompt A. November 25 and 26, 2026. |
| `data/by_setting-100.csv`, `data/summary-100.json` | Counts per setting and per tool for the same runs. |
| `data/runs-wordings.csv` | One row per run of the second study, 18,720 rows: `variant, tool, cli_build, model, effort, run, status, answer, ambiguous, tool_called, tool_refused, tool_ran, tool_names, ran_commands, response`. `variant` is A, B, B2, C (numbers), COL (color) or LET (letter). 30 runs per setting, for numbers, colors and letters. December 2026. |
| `data/shares.csv` | Per setting and number wording: runs, the count and the share of each answer 1 to 10, replies with no number. |
| `data/shares_cat.csv` | Per setting, for colors and letters: the count and the share of each answer. |
| `data/unavailable.csv` | Settings that the tools did not offer in the second study, with the error. |
| `prompts/*.txt` | The six prompts, word for word. |
| `scripts/run_*.sh` | The runner of each tool for the first study. Paths are from our machine. |
| `scripts/tally.py` | Reads the transcripts of the second study into the CSV files. It holds the rule that turns a reply into an answer. The transcripts are not published; `response` in `runs-wordings.csv` holds the final reply of each run. |

Each run is one new session of the vendor's command-line tool with nothing else in the conversation.
These are coding agents with their own system prompts, not the bare models.
In `runs-wordings.csv` we replaced our folder path with `./` and each UUID with `<uuid>`. Nothing else is changed.

### Olmo 3 7B: `results/`

All files are JSON. A file over 10 MB is stored as `.json.gz`; `exhibits.py` reads the two forms.
Most files are a list with one entry per checkpoint; `spec` names the checkpoint.

| File | What it holds |
|---|---|
| `step1.json`, `step1-rerun.json`, `step1-rlzero.json` | Per checkpoint: the raw probability of each answer after the plain question (`plain`, `chat`) and after each forced opening (`prefill`), the 20 most likely tokens, and sampled replies as text (`samples_T1`: temperature 1, top-p 1; `samples_default`: temperature 0.6, top-p 0.95). |
| `s15/*.json` | The same reading for prompts B, B2, C and for the ranges 1 to 5, 1 to 20, 1 to 100, 0 to 9. `parse_audit_B.md` is a manual check of the reply parser. |
| `internals/lens.json.gz`, `lens-gaps.json.gz`, `lens-own.json.gz` | Logit lens. Per checkpoint and context: `p[layer][answer]` is the share of ten, `mass[layer]` is what the ten hold; raw = `p * mass`. `lens-gaps` adds the checkpoints inside Long-Context and Think SFT. `lens-own` reads the Think and RL-Zero checkpoints with their own chat template. |
| `internals/lens-top/` | The most likely tokens at each layer, per checkpoint. |
| `internals/probes.json`, `probes-own.json` | Linear probes on the layer states. |
| `internals/pairs.json` | Per pair of checkpoints (`a` receiver, `b` donor), on eight contexts: `splice_*[l]` (one model's layers above l run on the other's state after layer l), `swap_*` (the weights of one layer, of its attention or of its MLP from the other model), steering along the mean difference, the relative weight change of each matrix. Share of ten, with `mass`. |
| `internals/late-patch.json`, `late-patch-words.json` | Outputs of parts of layers 29 to 32 copied from the other model's run: each head, each attention write, each MLP write, each layer, and the four layers together. Raw. |
| `internals/ablate7.json` | The direction of 7 removed from the layer states. |
| `internals/hedge.json`, `hedge-test.json`, `hedge2.json` | The last-layer hedge: each part of layers 29 to 32 set to zero or to its mean (`ablate`), what each part writes on the gap between 7 and 5, fact questions and open questions read at layers 20 to 32. Raw. |
| `internals/hedge3.json` | Phase 1, per checkpoint: `fit` = for each of 67 wordings, the ten probabilities at layer 29 (`p29`) and at the output (`p_out`), and the temperature `T` that maps the first to the second. Phase 2: `direction` (the hedge signal against the other model), `steer` (the signal scaled by `alpha` and removed or added, and a random signal of the same size), `prompts` (the signal on other kinds of prompt). |
| `internals/hedge-by-prompt.json` | Rows of `[checkpoint, opening, wording, top answer, probability at layer 29, probability at the output]` for 65 different wordings and two openings. |
| `internals/hedge5.json` | `cross`: layers 30 to 32 of one model run on the state of the other. `prompts`: the hedge signal (`late_write`) on number picks, number facts, word facts and other kinds. `dial`: the input to the last layers changed by degrees. |
| `internals/words*.json`, `words-draw.json`, `words-lens*.json` | "Pick a color." and "Pick a letter.": next-token probabilities, 200 sampled replies per checkpoint, and the logit lens. |
| `internals/tuned-pilot.json` | A tuned lens trained on the Base Model, and the plain and the tuned reading of the exemplar at each layer. |
| `phrase/Dolci-*.json`, `mid.json`, `long.json`, `pretrain-local.json` | The search of the training data for requests to pick a number: per data set and source, the count of each pattern, the number that follows, and the matched text. Pre-Training is a 1-in-8 sample of the files. |
| `phrase/mix-tokens.json`, `sft-lengths.json` | Rows, characters and tokens per source of each post-training data set (1 row in 100 tokenized with the Olmo tokenizer), and reply lengths. |

The matched text in `phrase/` and the sampled replies come from the public training sets and from the model. We did not edit them.

### Code

| File | What it does |
|---|---|
| `protocol.py` | The fixed inputs: prompts, input formats, chat template, samplers, token limits. |
| `manifest.json`, `manifests/`, `checkpoints.py`, `build_manifest*.py` | The checkpoints and the list of readings of each run. |
| `reader.py` | Probabilities at the output and sampled replies, per checkpoint (vLLM and transformers). |
| `internals.py` | Everything inside the model: logit lens, patching, weight swaps, steering, the hedge experiments. Each run command is at the top of its section. |
| `probes.py`, `tuned_lens.py` | Linear probes and the tuned lens. |
| `phrase_search.py`, `local_scan.py`, `mix_tokens.py` | The search of the training data and the token counts. |
| `parse.py` | The rule that turns a free reply of Olmo into a number. `python3 parse.py` runs its tests. |
| `lens_recover.py`, `phrase_recover.py` | Repair of two interrupted runs. |
| `db/` | The Postgres schema and loader that we used to query the results. Optional. The loader also reads run logs, billing files and transcripts that are not published, so it does not run as is. Unpack the `.json.gz` files before you point other code at them. |
| `exhibits.py` | Recomputes the numbers of the post from the result files. |

To run an Olmo script you need a Modal account and the packages `modal`, `torch`, `transformers` (the image of each script lists its versions). Example:

```
modal run internals.py::late --out results/internals/late-patch.json
```

## Limits

- One model family for the internals: Olmo 3 7B. The frontier results are behaviour only.
- Instruct SFT and Instruct DPO each have one public checkpoint, so each is one reading.
- The logit lens is an approximate reading of a layer.
- The search of the training data matches text patterns. A request in other words is missed. Read the counts as a floor.
- The token counts of the post-training sets count each row of the data set once. They are not the tokens seen in training.

## License

Code: MIT. Data (`frontier/data/`, `frontier/prompts/`, `results/`): CC BY 4.0. See `LICENSE`.
`frontier/scripts/colors-xkcd.txt` is the xkcd color survey list (CC0).
The text quoted from the Olmo training sets stays under the license of its data set.

Questions: research@dealglass.com
