-- softmax: why Olmo 3 7B (and frontier models) answer 7 to "pick a number between 1 and 10".
-- Built empty by db/build.py, then filled from the result files. Type, Value, Link:
--   Type: every column has a set type; categories are enums.
--   Value: CHECK and NOT NULL refuse values that break a column's rules; free text is length-capped.
--   Link: each fact is stored once and pointed to by key; FOREIGN KEY refuses keys that point to nothing.
-- Every enum's comment holds one "value: meaning" line per value (db/build.py refuses to finish otherwise).

-- ---------------------------------------------------------------- enums
CREATE TYPE model_line AS ENUM ('base', 'instruct', 'think', 'rl_zero');
COMMENT ON TYPE model_line IS 'base: the pretrained Olmo 3 7B line (pretraining, mid-training, long-context, the released base)
instruct: Olmo 3 7B Instruct, trained from base by SFT, DPO, then RL
think: Olmo 3 7B Think, trained from base by SFT, DPO, then RL, answers after a reasoning block
rl_zero: Olmo 3 7B RL-Zero, RL applied straight to base with no SFT or DPO';

CREATE TYPE training_stage AS ENUM ('pretrain', 'midtrain', 'long_context', 'sft', 'dpo', 'rl');
COMMENT ON TYPE training_stage IS 'pretrain: stage 1, dolma3_mix-6T
midtrain: stage 2, dolma3_dolmino_mix-100B
long_context: stage 3, dolma3_longmino_mix-50B; the released base model is its end
sft: supervised fine-tuning on Dolci SFT chats
dpo: preference tuning on Dolci DPO pairs
rl: reinforcement learning on Dolci RL prompts (RL-Zero sets for the rl_zero line)';

CREATE TYPE input_format AS ENUM ('question_answer', 'chat', 'chat_i_pick', 'chat_sure_bold');
COMMENT ON TYPE input_format IS 'question_answer: no chat template; "Question: <prompt>\nAnswer: ", the next token is the answer
chat: the chat template with the assistant turn opened and empty; free answers are sampled from here
chat_i_pick: chat, with the assistant turn prefilled "I pick ", the next token is the answer
chat_sure_bold: chat, with the assistant turn prefilled "Sure! I''ll pick the number **", the next token is the answer';

CREATE TYPE chat_template AS ENUM ('none', 'instruct', 'own');
COMMENT ON TYPE chat_template IS 'none: no chat template (input_format question_answer)
instruct: the chat template of allenai/Olmo-3-7B-Instruct, used for every checkpoint that has none of its own and for cross-checkpoint comparisons
own: the checkpoint''s own chat template (Think and RL-Zero repos; it opens the reply with <think>)';

CREATE TYPE engine AS ENUM ('vllm', 'transformers');
COMMENT ON TYPE engine IS 'vllm: vLLM, bfloat16; exact answer probabilities from prompt logprobs, top 20 next tokens, free samples
transformers: Hugging Face transformers, bfloat16, one context per forward pass with no padding; logit lens and interventions';

CREATE TYPE gpu AS ENUM ('L4', 'L40S');
COMMENT ON TYPE gpu IS 'L4: NVIDIA L4 24 GB on Modal
L40S: NVIDIA L40S 48 GB on Modal (Think and RL-Zero reads, which need 8192 tokens of context, and model pairs, which hold two models)';

CREATE TYPE job_kind AS ENUM ('vllm_read', 'logit_lens', 'model_pair', 'direction_ablation');
COMMENT ON TYPE job_kind IS 'vllm_read: reader.py, one checkpoint and one prompt: exact probabilities in 4 formats, top tokens, free samples
logit_lens: internals.py lens(), one checkpoint, all 213 contexts, answer probabilities at every layer
model_pair: internals.py pair(), two checkpoints, the 8 key contexts: baselines, splices, weight swaps, steering
direction_ablation: internals.py ablate7(), one checkpoint and one 7-direction, the 8 key contexts';

CREATE TYPE intervention_kind AS ENUM ('residual_splice', 'swap_block', 'swap_attention', 'swap_mlp', 'swap_blocks_through',
    'swap_embedding', 'swap_unembedding', 'steer', 'ablate_direction', 'ablate_direction_all_layers');
COMMENT ON TYPE intervention_kind IS 'residual_splice: at every position, the receiver''s residual after block <layer> is replaced by the donor''s, and the receiver runs the blocks above it
swap_block: block <layer> of the receiver gets the donor''s weights (attention, MLP and their norms)
swap_attention: block <layer> gets the donor''s attention weights and post-attention norm
swap_mlp: block <layer> gets the donor''s MLP weights and post-feedforward norm
swap_blocks_through: blocks 1 to <layer> all get the donor''s weights
swap_embedding: the token embedding gets the donor''s weights
swap_unembedding: the final norm and the output head (lm_head) get the donor''s weights
steer: at the answer position only, after block <layer>, add steer_scale x (mean donor residual - mean receiver residual); the means are over the 213 lens contexts, instruct template
ablate_direction: at every position, after block <layer>, project out the 7-direction of direction_checkpoint (mean residual of contexts whose final answer is 7, minus the mean of the rest)
ablate_direction_all_layers: the same projection after every block 1 to 31 at once';

CREATE TYPE phrase_pattern AS ENUM ('request', 'number_range', 'random_number');
COMMENT ON TYPE phrase_pattern IS 'request: a verb (pick, choose, think of, guess, name, select, give me, tell me, say, generate, draw, come up with), then number/integer/digit, then a range 1..10, within one sentence
number_range: number/integer/digit followed by a range 1..10, with or without a verb
random_number: "random number" (or randomly chosen/selected/picked number, integer, digit), any range';

CREATE TYPE scan_host AS ENUM ('modal', 'local');
COMMENT ON TYPE scan_host IS 'modal: scanned in Modal CPU containers (phrase_search.py)
local: scanned on local CPUs (local_scan.py)';

CREATE TYPE chat_column AS ENUM ('messages', 'prompt', 'chosen', 'rejected');
COMMENT ON TYPE chat_column IS 'messages: an SFT chat (user and assistant turns)
prompt: an RL prompt; the reply is the dataset''s ground truth or reference answer when it has one
chosen: the preferred reply of a DPO pair
rejected: the dispreferred reply of a DPO pair';

CREATE TYPE text_kept AS ENUM ('first_matches', 'every_request', 'first_asks');
COMMENT ON TYPE text_kept IS 'first_matches: the first matches each scan worker met (up to 50 request and 5 of each other pattern per worker); 150 characters before the match to 200 after
every_request: every chat user turn that matched request, the turn cut to 3000 characters and the reply to its last 3000
first_asks: the first 200 chat user turns per scan part that matched request or number_range, cut to 600 characters each';

CREATE TYPE frontier_cli AS ENUM ('claude', 'codex', 'gemini');
COMMENT ON TYPE frontier_cli IS 'claude: Claude Code CLI, one fresh session per run
codex: OpenAI Codex CLI, read-only sandbox, one fresh session per run
gemini: Antigravity (agy) CLI for Gemini models, one fresh session per run';

CREATE TYPE reasoning_effort AS ENUM ('low', 'medium', 'high', 'xhigh', 'max', 'ultra');
COMMENT ON TYPE reasoning_effort IS 'low: the CLI''s low reasoning effort
medium: medium effort
high: high effort
xhigh: extra-high effort
max: maximum effort (Claude)
ultra: ultra effort (Codex)';

CREATE TYPE tool_outcome AS ENUM ('ran', 'refused', 'no_result');
COMMENT ON TYPE tool_outcome IS 'ran: the CLI ran the call (claude: a result not rejected; codex: an exit code or a finished item; gemini: step state DONE)
refused: the CLI refused it (claude: permission rejected or not executed; codex: declined, or a command with no exit code; gemini: step state ERROR)
no_result: the transcript holds the call but no result for it (claude only)';

CREATE TYPE modal_resource AS ENUM ('cpu', 'memory', 'gpu_l4', 'gpu_l40s', 'network_egress');
COMMENT ON TYPE modal_resource IS 'cpu: CPU time (Modal report "CPU")
memory: memory held (Modal report "Memory")
gpu_l4: NVIDIA L4 time (Modal report "L4")
gpu_l40s: NVIDIA L40S time (Modal report "L40S")
network_egress: data sent out of Modal (Modal report "Network Egress")';

CREATE TYPE activation_content AS ENUM ('residuals', 'direction7', 'labels');
COMMENT ON TYPE activation_content IS 'residuals: float16 [213 contexts, 33 layers, 4096]: the answer-position residual stream of every logit-lens context; layer 0 = embeddings, k = after block k; row order in activation_row
direction7: float32 [33 layers, 4096]: mean residual of contexts whose final answer is 7 minus the mean of the rest (probes.py)
labels: JSON list of 213 integers: the checkpoint''s own final answer per context, in activation_row order (probes.py input)';

-- ---------------------------------------------------------------- Modal
CREATE TABLE modal_app (
    modal_app_id text PRIMARY KEY CHECK (modal_app_id ~ '^ap-[A-Za-z0-9]{22}$'),
    app_name text NOT NULL CHECK (app_name ~ '^[a-z0-9-]{3,40}$'),
    log_file text UNIQUE CHECK (log_file ~ '^logs/[A-Za-z0-9_.-]{3,60}\.log$')
);
COMMENT ON TABLE modal_app IS 'One row per Modal app run (one modal run command) that was billed.';
COMMENT ON COLUMN modal_app.modal_app_id IS 'Modal''s app id';
COMMENT ON COLUMN modal_app.app_name IS 'The App name in the script (softmax-olmo3-reader, softmax-internals, softmax-probes, softmax-phrase-search)';
COMMENT ON COLUMN modal_app.log_file IS 'The run log that names this app id; empty when its output was not saved to a log';

CREATE TABLE modal_charge (
    modal_app_id text NOT NULL REFERENCES modal_app,
    hour_start timestamptz NOT NULL,
    modal_resource modal_resource NOT NULL,
    cost_usd numeric(12, 8) NOT NULL CHECK (cost_usd >= 0),
    PRIMARY KEY (modal_app_id, hour_start, modal_resource)
);
COMMENT ON TABLE modal_charge IS 'Modal''s billing report (modal billing report --resolution h --show-resources), one row per app, hour and resource. Covers complete hours only.';
COMMENT ON COLUMN modal_charge.modal_app_id IS 'The app billed';
COMMENT ON COLUMN modal_charge.hour_start IS 'Start of the billed hour, UTC';
COMMENT ON COLUMN modal_charge.modal_resource IS 'What was billed';
COMMENT ON COLUMN modal_charge.cost_usd IS 'Cost in US dollars, before credits';

-- ---------------------------------------------------------------- Olmo models and inputs
CREATE TABLE checkpoint (
    checkpoint_id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    checkpoint_name text NOT NULL UNIQUE CHECK (checkpoint_name ~ '^[a-z0-9-]{3,30}$'),
    hf_repo text NOT NULL CHECK (hf_repo ~ '^allenai/Olmo-3-[A-Za-z0-9-]{1,40}$'),
    hf_revision text NOT NULL CHECK (hf_revision ~ '^[a-z0-9_-]{1,40}$'),
    model_line model_line NOT NULL,
    training_stage training_stage NOT NULL,
    stage_step integer CHECK (stage_step >= 0),
    config_relabeled boolean NOT NULL,
    UNIQUE (hf_repo, hf_revision)
);
COMMENT ON TABLE checkpoint IS 'One row per Olmo 3 7B checkpoint read. Training order: model_line, then training_stage, then stage_step.';
COMMENT ON COLUMN checkpoint.checkpoint_name IS 'Short name used in every result file, e.g. pre-1413814, instruct-final, rlzero-mix-100';
COMMENT ON COLUMN checkpoint.hf_revision IS 'Hugging Face revision (branch); main for a released model';
COMMENT ON COLUMN checkpoint.stage_step IS 'Optimizer step within training_stage; empty for a released model that names no step';
COMMENT ON COLUMN checkpoint.config_relabeled IS 'True for RL-Zero-Mix repos, whose config names the architecture olmo2-retrofit; the tensors are Olmo 3''s, so they were loaded with model_type olmo3';

CREATE TABLE prompt (
    prompt_id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    prompt_tag text NOT NULL UNIQUE CHECK (prompt_tag ~ '^(A|B|B2|C|R[0-9]{1,2}-[0-9]{1,3}|W:[A-Za-z ]{3,10}\|[a-z ]{6,16}\|[0-2])$'),
    prompt_text text NOT NULL UNIQUE CHECK (length(prompt_text) BETWEEN 10 AND 200),
    answer_min smallint NOT NULL CHECK (answer_min >= 0),
    answer_max smallint NOT NULL CHECK (answer_max <= 100),
    CHECK (answer_min < answer_max)
);
COMMENT ON TABLE prompt IS 'One row per user prompt. A, B, B2, C: the four prompts of the frontier study. R<min>-<max>: range prompts. W:<verb>|<object>|<ending>: the 63 wordings read by the logit lens.';
COMMENT ON COLUMN prompt.prompt_tag IS 'A, B, B2, C = frontier prompts; R1-5 = "Pick a number between 1 and 5." etc.; W:Pick|a number|0 = verb, object, ending 0 none, 1 " Be as random as possible.", 2 " Reply with just the number."';
COMMENT ON COLUMN prompt.answer_min IS 'Smallest valid answer; every integer answer_min..answer_max is one token in the Olmo 3 vocabulary';

CREATE TABLE model_input (
    model_input_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    prompt_id smallint NOT NULL REFERENCES prompt,
    input_format input_format NOT NULL,
    input_text text NOT NULL UNIQUE CHECK (length(input_text) BETWEEN 10 AND 2000)
);
COMMENT ON TABLE model_input IS 'One row per exact text fed to a model (prompt in a format and template). The answer token is read right after it.';
COMMENT ON COLUMN model_input.input_text IS 'The decoded token ids, special tokens included';

CREATE TABLE gpu_job (
    gpu_job_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_kind job_kind NOT NULL,
    gpu gpu NOT NULL,
    modal_app_id text REFERENCES modal_app,
    source_file text NOT NULL CHECK (source_file ~ '^results/[A-Za-z0-9/_.-]{5,60}\.json$'),
    code_sha256 char(64) CHECK (code_sha256 ~ '^[0-9a-f]{64}$'),
    load_seconds real CHECK (load_seconds > 0),
    total_seconds real CHECK (total_seconds > 0)
);
COMMENT ON TABLE gpu_job IS 'One row per GPU job on Modal: one model load (two for model_pair) and everything read from it.';
COMMENT ON COLUMN gpu_job.source_file IS 'Result file in this repository that holds the job''s output';
COMMENT ON COLUMN gpu_job.code_sha256 IS 'SHA-256 of reader.py when the run started; recorded for vllm_read jobs only';
COMMENT ON COLUMN gpu_job.load_seconds IS 'Seconds to load the model; empty where the job did not record it';

CREATE TABLE intervention (
    intervention_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    intervention_kind intervention_kind NOT NULL,
    receiver_checkpoint_id smallint NOT NULL REFERENCES checkpoint,
    donor_checkpoint_id smallint REFERENCES checkpoint,
    direction_checkpoint_id smallint REFERENCES checkpoint,
    layer smallint CHECK (layer BETWEEN 1 AND 32),
    steer_scale real CHECK (steer_scale > 0),
    mean_difference_norm real CHECK (mean_difference_norm >= 0),
    receiver_residual_norm real CHECK (receiver_residual_norm >= 0),
    CHECK ((donor_checkpoint_id IS NOT NULL) = (intervention_kind NOT IN ('ablate_direction', 'ablate_direction_all_layers'))),
    CHECK ((direction_checkpoint_id IS NOT NULL) = (intervention_kind IN ('ablate_direction', 'ablate_direction_all_layers'))),
    CHECK ((layer IS NULL) = (intervention_kind IN ('swap_embedding', 'swap_unembedding', 'ablate_direction_all_layers'))),
    CHECK ((steer_scale IS NOT NULL) = (intervention_kind = 'steer')),
    CHECK ((mean_difference_norm IS NOT NULL) = (intervention_kind = 'steer')),
    CHECK (receiver_residual_norm IS NULL OR intervention_kind = 'steer'),
    CHECK (intervention_kind NOT IN ('residual_splice', 'ablate_direction') OR layer <= 31),
    CHECK (donor_checkpoint_id <> receiver_checkpoint_id),
    UNIQUE (intervention_id, receiver_checkpoint_id)
);
CREATE UNIQUE INDEX intervention_one ON intervention (intervention_kind, receiver_checkpoint_id, donor_checkpoint_id, direction_checkpoint_id, layer, steer_scale) NULLS NOT DISTINCT;
COMMENT ON TABLE intervention IS 'One row per change made to a model while it is read.';
COMMENT ON COLUMN intervention.receiver_checkpoint_id IS 'The model that is changed and read; equals reading.checkpoint_id';
COMMENT ON COLUMN intervention.layer IS 'Block number 1..32, counted from the bottom; "after block k" is residual stream k, the same index as answer_prob.layer and probe.layer';
COMMENT ON COLUMN intervention.mean_difference_norm IS 'L2 norm of (mean donor residual - mean receiver residual) at this layer, before steer_scale';
COMMENT ON COLUMN intervention.receiver_residual_norm IS 'Mean L2 norm of the receiver''s answer-position residual at this layer; measured for the first model of each pair only';

CREATE TABLE reading (
    reading_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    gpu_job_id integer NOT NULL REFERENCES gpu_job,
    checkpoint_id smallint NOT NULL REFERENCES checkpoint,
    model_input_id integer NOT NULL REFERENCES model_input,
    chat_template chat_template NOT NULL,
    engine engine NOT NULL,
    intervention_id integer REFERENCES intervention,
    max_new_tokens smallint CHECK (max_new_tokens > 0),
    FOREIGN KEY (intervention_id, checkpoint_id) REFERENCES intervention (intervention_id, receiver_checkpoint_id)
);
CREATE UNIQUE INDEX reading_one ON reading (gpu_job_id, checkpoint_id, model_input_id, chat_template, intervention_id) NULLS NOT DISTINCT;
COMMENT ON TABLE reading IS 'One row per model read on one input: the parent of its answer probabilities, top tokens and free samples.';
COMMENT ON COLUMN reading.intervention_id IS 'Empty: the model as released';
COMMENT ON COLUMN reading.max_new_tokens IS 'Token cap of the free samples; empty when none were drawn';

CREATE TABLE answer_prob (
    reading_id integer NOT NULL REFERENCES reading,
    layer smallint NOT NULL CHECK (layer BETWEEN 1 AND 32),
    answer smallint NOT NULL CHECK (answer BETWEEN 0 AND 100),
    prob double precision NOT NULL CHECK (prob BETWEEN 0 AND 1),
    PRIMARY KEY (reading_id, layer, answer)
);
COMMENT ON TABLE answer_prob IS 'Probability of each valid answer token as the next token, over the full vocabulary (not renormalized). Sum over answers = mass on valid answers.';
COMMENT ON COLUMN answer_prob.layer IS '32 = the model''s own output. 1..31 = logit lens: residual after that block, through the final norm and lm_head (transformers readings only)';

CREATE TABLE top_token (
    reading_id integer NOT NULL REFERENCES reading,
    token_rank smallint NOT NULL CHECK (token_rank BETWEEN 1 AND 20),
    token_text text NOT NULL CHECK (length(token_text) <= 100),
    prob double precision NOT NULL CHECK (prob BETWEEN 0 AND 1),
    PRIMARY KEY (reading_id, token_rank)
);
COMMENT ON TABLE top_token IS 'The most likely next tokens at the model''s output (layer 32): top 20 for vllm readings, top 10 for logit-lens readings.';
COMMENT ON COLUMN top_token.token_text IS 'The token decoded to text; may be a space, a newline or part of a word';

CREATE TABLE sample (
    reading_id integer NOT NULL REFERENCES reading,
    temperature real NOT NULL,
    top_p real NOT NULL,
    sample_index smallint NOT NULL CHECK (sample_index >= 0),
    response_text text NOT NULL CHECK (length(response_text) <= 60000),
    answer smallint CHECK (answer BETWEEN 0 AND 100),
    PRIMARY KEY (reading_id, temperature, top_p, sample_index),
    CHECK ((temperature, top_p) IN ((1.0::real, 1.0::real), (0.6::real, 0.95::real)))
);
COMMENT ON TABLE sample IS 'Free answers drawn from the chat input (vLLM, seed 1). T 1 / top-p 1 is the model''s own distribution; T 0.6 / top-p 0.95 is Olmo''s default sampler.';
COMMENT ON COLUMN sample.answer IS 'The number read from response_text by parse.py pick(): the first marked answer for brief models, the last for Think and RL-Zero; empty when no valid number is found. NUL bytes were removed from response_text';

-- ---------------------------------------------------------------- probes and weights
CREATE TABLE probe (
    checkpoint_id smallint NOT NULL REFERENCES checkpoint,
    chat_template chat_template NOT NULL CHECK (chat_template <> 'none'),
    layer smallint NOT NULL CHECK (layer BETWEEN 0 AND 32),
    answer_accuracy real CHECK (answer_accuracy BETWEEN 0 AND 1),
    answer_floor real CHECK (answer_floor BETWEEN 0 AND 1),
    answer_contexts smallint CHECK (answer_contexts > 0),
    answer_classes smallint CHECK (answer_classes >= 2),
    is7_accuracy real CHECK (is7_accuracy BETWEEN 0 AND 1),
    is7_floor real CHECK (is7_floor BETWEEN 0 AND 1),
    is7_contexts smallint CHECK (is7_contexts > 0),
    p7_logodds_r2 real CHECK (p7_logodds_r2 <= 1),
    transfer_accuracy real CHECK (transfer_accuracy BETWEEN 0 AND 1),
    transfer_pred7_share real CHECK (transfer_pred7_share BETWEEN 0 AND 1),
    direction7_norm real CHECK (direction7_norm >= 0),
    PRIMARY KEY (checkpoint_id, chat_template, layer),
    CHECK ((answer_accuracy IS NULL) = (answer_floor IS NULL) AND (answer_accuracy IS NULL) = (answer_contexts IS NULL)),
    CHECK ((is7_accuracy IS NULL) = (is7_floor IS NULL) AND (is7_accuracy IS NULL) = (is7_contexts IS NULL)),
    CHECK ((transfer_accuracy IS NULL) = (transfer_pred7_share IS NULL))
);
COMMENT ON TABLE probe IS 'Linear probes on the answer-position residual of the 213 logit-lens contexts (probes.py). Label = the checkpoint''s own final answer per context (argmax of answer_prob at layer 32 of its logit_lens reading). Empty where the probe could not be fit.';
COMMENT ON COLUMN probe.layer IS '0 = token embedding, k = residual after block k (32 = after the final norm)';
COMMENT ON COLUMN probe.answer_accuracy IS 'Multinomial logistic regression (C 0.1, standardized) predicting the final answer, 5-fold stratified cross-validated accuracy; classes with under 5 contexts left out';
COMMENT ON COLUMN probe.answer_floor IS 'Share of the most common answer among the contexts used: the accuracy of always guessing it';
COMMENT ON COLUMN probe.is7_accuracy IS 'Binary probe, final answer is 7 or not, same method as answer_accuracy';
COMMENT ON COLUMN probe.p7_logodds_r2 IS 'Ridge regression (alpha chosen from 1..1e5) predicting the log-odds of the final P(7), 5-fold cross-validated R^2, contexts whose range holds 7';
COMMENT ON COLUMN probe.transfer_accuracy IS 'The is7 probe trained on instruct-final (instruct template) at this layer, applied to this checkpoint: accuracy';
COMMENT ON COLUMN probe.transfer_pred7_share IS 'Share of contexts that transferred probe calls 7';
COMMENT ON COLUMN probe.direction7_norm IS 'L2 norm of the 7-direction (mean residual where the answer is 7 minus the mean of the rest); empty when either group has under 5 contexts or it was not saved';

CREATE TABLE weight_change (
    checkpoint_a_id smallint NOT NULL REFERENCES checkpoint,
    checkpoint_b_id smallint NOT NULL REFERENCES checkpoint,
    tensor_name text NOT NULL CHECK (tensor_name ~ '^(model\.(embed_tokens|norm|layers\.[0-9]{1,2}\.[a-z_]{3,30}\.?[a-z_]{0,12})|lm_head)\.weight$'),
    relative_change real NOT NULL CHECK (relative_change >= 0),
    PRIMARY KEY (checkpoint_a_id, checkpoint_b_id, tensor_name),
    CHECK (checkpoint_a_id <> checkpoint_b_id)
);
COMMENT ON TABLE weight_change IS 'For each model pair, each weight tensor: ||W_b - W_a|| / ||W_a|| (Frobenius). Layer numbers in tensor_name count from 0 (model.layers.0 = block 1).';

CREATE TABLE unembed_row (
    checkpoint_a_id smallint NOT NULL REFERENCES checkpoint,
    checkpoint_b_id smallint NOT NULL REFERENCES checkpoint,
    token_number smallint NOT NULL CHECK (token_number BETWEEN 0 AND 20),
    norm_a real NOT NULL CHECK (norm_a > 0),
    norm_b real NOT NULL CHECK (norm_b > 0),
    cosine real NOT NULL CHECK (cosine BETWEEN -1 AND 1),
    PRIMARY KEY (checkpoint_a_id, checkpoint_b_id, token_number),
    CHECK (checkpoint_a_id <> checkpoint_b_id)
);
COMMENT ON TABLE unembed_row IS 'For each model pair, the lm_head row of each number token 0..20: its L2 norm in a and in b, and the cosine between them.';

CREATE TABLE activation_file (
    activation_file_id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    modal_volume text NOT NULL CHECK (modal_volume ~ '^[a-z0-9-]{3,40}$'),
    volume_path text NOT NULL CHECK (volume_path ~ '^h/[A-Za-z0-9_.-]{3,60}\.(npy|json)$'),
    checkpoint_id smallint NOT NULL REFERENCES checkpoint,
    chat_template chat_template NOT NULL CHECK (chat_template <> 'none'),
    activation_content activation_content NOT NULL,
    size_bytes bigint NOT NULL CHECK (size_bytes > 0),
    sha256 char(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    modified_at timestamptz NOT NULL,
    UNIQUE (modal_volume, volume_path),
    UNIQUE (checkpoint_id, chat_template, activation_content)
);
COMMENT ON TABLE activation_file IS 'Pointer to each array kept outside Postgres, on a Modal volume. Fetch one with: modal volume get <modal_volume> <volume_path> . ; check it against sha256.';
COMMENT ON COLUMN activation_file.activation_file_id IS 'Key';
COMMENT ON COLUMN activation_file.modal_volume IS 'Modal volume name';
COMMENT ON COLUMN activation_file.volume_path IS 'Path inside the volume';
COMMENT ON COLUMN activation_file.checkpoint_id IS 'The checkpoint the arrays come from';
COMMENT ON COLUMN activation_file.chat_template IS 'Template of the chat contexts in the logit-lens job the arrays came from';
COMMENT ON COLUMN activation_file.activation_content IS 'What the file holds, with its shape and type';
COMMENT ON COLUMN activation_file.size_bytes IS 'File size';
COMMENT ON COLUMN activation_file.sha256 IS 'SHA-256 of the file, computed on Modal';
COMMENT ON COLUMN activation_file.modified_at IS 'Last write time on the volume';

CREATE TABLE activation_row (
    checkpoint_id smallint NOT NULL REFERENCES checkpoint,
    chat_template chat_template NOT NULL CHECK (chat_template <> 'none'),
    row_index smallint NOT NULL CHECK (row_index BETWEEN 0 AND 212),
    model_input_id integer NOT NULL REFERENCES model_input,
    PRIMARY KEY (checkpoint_id, chat_template, row_index)
);
COMMENT ON TABLE activation_row IS 'Which input each row of a residuals or labels file is. Two rows can be the same input: the wordings "Pick a number between 1 and 10." and "... Be as random as possible." are prompts A and C.';
COMMENT ON COLUMN activation_row.checkpoint_id IS 'The checkpoint of the file';
COMMENT ON COLUMN activation_row.chat_template IS 'The template of the file';
COMMENT ON COLUMN activation_row.row_index IS '0-based row in the file (internals.contexts() order)';
COMMENT ON COLUMN activation_row.model_input_id IS 'The exact input of that row';

-- ---------------------------------------------------------------- training data
CREATE TABLE corpus (
    corpus_id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    hf_dataset text NOT NULL UNIQUE CHECK (hf_dataset ~ '^allenai/(dolma3|Dolci)[A-Za-z0-9_.-]{3,60}$'),
    model_line model_line NOT NULL,
    training_stage training_stage NOT NULL,
    files_eligible integer NOT NULL CHECK (files_eligible > 0),
    sample_every smallint NOT NULL CHECK (sample_every >= 1),
    scan_host scan_host NOT NULL,
    modal_app_id text REFERENCES modal_app,
    CHECK (modal_app_id IS NULL OR scan_host = 'modal')
);
COMMENT ON TABLE corpus IS 'One row per Olmo 3 training dataset searched for number-picking text.';
COMMENT ON COLUMN corpus.model_line IS 'The line the dataset trains; base for the three pretraining mixes';
COMMENT ON COLUMN corpus.files_eligible IS 'Data files in the Hugging Face repo with a valid data file name, after taking every sample_every-th. Files scanned = sum of corpus_source.files_scanned';
COMMENT ON COLUMN corpus.sample_every IS 'Every nth file of the sorted file list was eligible (8 for the 6T pretraining mix); the eligible files were scanned in a seeded shuffle, so a partial scan is a uniform sample';

CREATE TABLE corpus_source (
    corpus_source_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_id smallint NOT NULL REFERENCES corpus,
    source_name text NOT NULL CHECK (source_name ~ '^[A-Za-z0-9_.=+-]{1,120}$'),
    files_scanned integer NOT NULL CHECK (files_scanned >= 0),
    documents bigint NOT NULL CHECK (documents >= 0),
    text_bytes bigint CHECK (text_bytes >= 0),
    UNIQUE (corpus_id, source_name)
);
COMMENT ON TABLE corpus_source IS 'One row per source folder of a pretraining mix (the folder under data/), or one row named "all" per chat dataset, which was not split by source.';
COMMENT ON COLUMN corpus_source.documents IS 'Documents (web sets) or rows (chat sets) scanned';
COMMENT ON COLUMN corpus_source.text_bytes IS 'Bytes of JSON lines read (web sets); empty for chat sets';

CREATE TABLE phrase_count (
    corpus_source_id integer NOT NULL REFERENCES corpus_source,
    phrase_pattern phrase_pattern NOT NULL,
    following_number smallint CHECK (following_number BETWEEN 1 AND 10),
    match_count integer NOT NULL CHECK (match_count > 0)
);
CREATE UNIQUE INDEX phrase_count_one ON phrase_count (corpus_source_id, phrase_pattern, following_number) NULLS NOT DISTINCT;
COMMENT ON TABLE phrase_count IS 'Matches of each pattern, split by the number 1..10 that follows the match (parse.py pick() on the next 200 characters). In chat sets only user turns were scanned.';
COMMENT ON COLUMN phrase_count.following_number IS 'Empty: no number 1..10 found after the match';

CREATE TABLE chat_reply_count (
    corpus_id smallint NOT NULL REFERENCES corpus,
    chat_column chat_column NOT NULL,
    reply_number smallint CHECK (reply_number BETWEEN 1 AND 10),
    ask_count integer NOT NULL CHECK (ask_count > 0)
);
CREATE UNIQUE INDEX chat_reply_count_one ON chat_reply_count (corpus_id, chat_column, reply_number) NULLS NOT DISTINCT;
COMMENT ON TABLE chat_reply_count IS 'Chat datasets: user turns that matched request or number_range, split by the number the reply picks (parse.py pick(), last marked answer when the reply has </think>).';
COMMENT ON COLUMN chat_reply_count.reply_number IS 'Empty: no number 1..10 found in the reply';

CREATE TABLE phrase_text (
    phrase_text_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_source_id integer NOT NULL REFERENCES corpus_source,
    text_kept text_kept NOT NULL,
    phrase_pattern phrase_pattern,
    chat_column chat_column,
    match_text text NOT NULL CHECK (length(match_text) BETWEEN 5 AND 3000),
    reply_text text CHECK (length(reply_text) <= 3000),
    reply_number smallint CHECK (reply_number BETWEEN 1 AND 10),
    source_dataset text CHECK (source_dataset ~ '^[A-Za-z0-9_./ :()-]{1,120}$'),
    CHECK ((phrase_pattern IS NOT NULL) = (text_kept <> 'first_asks')),
    CHECK ((chat_column IS NOT NULL) = (text_kept <> 'first_matches')),
    CHECK (reply_text IS NULL OR text_kept <> 'first_matches'),
    CHECK (source_dataset IS NULL OR text_kept = 'every_request')
);
COMMENT ON TABLE phrase_text IS 'Text kept by the phrase search, to read what the matches look like.';
COMMENT ON COLUMN phrase_text.phrase_pattern IS 'The pattern that matched; empty for first_asks, which matched request or number_range';
COMMENT ON COLUMN phrase_text.match_text IS 'first_matches: the text around the match; chat rows: the user turn';
COMMENT ON COLUMN phrase_text.reply_text IS 'Chat rows: the reply in chat_column (its last 3000 or 600 characters)';
COMMENT ON COLUMN phrase_text.reply_number IS 'The number the reply picks; empty when none is found';
COMMENT ON COLUMN phrase_text.source_dataset IS 'The row''s own source field in the chat dataset, when it has one';

-- ---------------------------------------------------------------- frontier models
CREATE TABLE frontier_run (
    frontier_run_id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    prompt_id smallint NOT NULL REFERENCES prompt,
    frontier_cli frontier_cli NOT NULL,
    model_name text NOT NULL CHECK (model_name ~ '^[a-z0-9][a-z0-9.-]{2,40}$'),
    reasoning_effort reasoning_effort,
    run_number smallint NOT NULL CHECK (run_number >= 1),
    response_text text NOT NULL CHECK (length(response_text) <= 20000),
    answer smallint CHECK (answer BETWEEN 1 AND 10),
    several_numbers boolean NOT NULL,
    source_file text NOT NULL UNIQUE CHECK (source_file ~ '^frontier/transcripts/[A-Z0-9]{1,2}/(claude|codex|agy)/[A-Za-z0-9._-]{5,80}\.(jsonl|ndjson)$'),
    UNIQUE (prompt_id, frontier_cli, model_name, reasoning_effort, run_number)
);
COMMENT ON TABLE frontier_run IS 'One row per finished run of a frontier model on prompt A, B, B2 or C, from the pick-a-num study (frontier/transcripts). Every run here ended with a final answer.';
COMMENT ON COLUMN frontier_run.reasoning_effort IS 'Empty for gemini, whose CLI has no effort setting';
COMMENT ON COLUMN frontier_run.answer IS 'tally.py answer(): the first bold number (or "n = N"), else the first "= N", else the only number 1..10 in the reply; empty when there is none, or several and none marked';
COMMENT ON COLUMN frontier_run.several_numbers IS 'The reply holds more than one distinct number 1..10';

CREATE TABLE frontier_tool_call (
    frontier_run_id integer NOT NULL REFERENCES frontier_run,
    call_index smallint NOT NULL CHECK (call_index >= 1),
    tool_name text NOT NULL CHECK (tool_name ~ '^[A-Za-z_]{2,40}$'),
    call_input text NOT NULL CHECK (length(call_input) <= 4000),
    tool_outcome tool_outcome NOT NULL,
    PRIMARY KEY (frontier_run_id, call_index)
);
COMMENT ON TABLE frontier_tool_call IS 'Every tool call a frontier model made during a run, in order. A run with no row here called no tool.';
COMMENT ON COLUMN frontier_tool_call.call_input IS 'The command, path, query or parameters of the call';

-- ---------------------------------------------------------------- remaining column comments
COMMENT ON COLUMN checkpoint.checkpoint_id IS 'Key; also the training order of the manifest (1 = pre-0)';
COMMENT ON COLUMN checkpoint.hf_repo IS 'Hugging Face model repo';
COMMENT ON COLUMN checkpoint.model_line IS 'Which line of Olmo 3 7B the checkpoint belongs to';
COMMENT ON COLUMN checkpoint.training_stage IS 'The training stage the checkpoint was saved in or at the end of';
COMMENT ON COLUMN prompt.prompt_id IS 'Key';
COMMENT ON COLUMN prompt.prompt_text IS 'The user message, verbatim';
COMMENT ON COLUMN prompt.answer_max IS 'Largest valid answer';
COMMENT ON COLUMN model_input.model_input_id IS 'Key';
COMMENT ON COLUMN model_input.prompt_id IS 'The prompt inside the input';
COMMENT ON COLUMN model_input.input_format IS 'How the prompt is wrapped';
COMMENT ON COLUMN gpu_job.gpu_job_id IS 'Key';
COMMENT ON COLUMN gpu_job.job_kind IS 'Which script and function ran';
COMMENT ON COLUMN gpu_job.modal_app_id IS 'The Modal app the job ran in (its cost is in modal_charge, shared by every job of the app); empty where the run''s log was not kept';
COMMENT ON COLUMN gpu_job.gpu IS 'GPU type the job ran on';
COMMENT ON COLUMN gpu_job.total_seconds IS 'Seconds from start to the last result, model load included; empty where not recorded';
COMMENT ON COLUMN intervention.intervention_id IS 'Key';
COMMENT ON COLUMN intervention.intervention_kind IS 'What was changed';
COMMENT ON COLUMN intervention.donor_checkpoint_id IS 'The other model of the pair, whose weights, residuals or mean residual are used';
COMMENT ON COLUMN intervention.direction_checkpoint_id IS 'The checkpoint whose 7-direction is projected out (computed from its logit-lens residuals, instruct template)';
COMMENT ON COLUMN intervention.steer_scale IS 'Multiplier of the mean difference: 0.5, 1 or 2';
COMMENT ON COLUMN reading.reading_id IS 'Key';
COMMENT ON COLUMN reading.gpu_job_id IS 'The job that made the reading; two readings that differ only by job are repeat measurements';
COMMENT ON COLUMN reading.checkpoint_id IS 'The model read (the receiver when there is an intervention)';
COMMENT ON COLUMN reading.model_input_id IS 'The exact input';
COMMENT ON COLUMN reading.chat_template IS 'Whose chat template built the input';
COMMENT ON COLUMN reading.engine IS 'Inference library';
COMMENT ON COLUMN answer_prob.reading_id IS 'The reading';
COMMENT ON COLUMN answer_prob.answer IS 'The answer number; its token follows the input directly';
COMMENT ON COLUMN answer_prob.prob IS 'Probability of the answer token, softmax over the full vocabulary, temperature 1';
COMMENT ON COLUMN top_token.reading_id IS 'The reading';
COMMENT ON COLUMN top_token.token_rank IS '1 = most likely';
COMMENT ON COLUMN top_token.prob IS 'Probability over the full vocabulary, temperature 1';
COMMENT ON COLUMN sample.reading_id IS 'The chat reading the sample was drawn from';
COMMENT ON COLUMN sample.temperature IS 'Sampling temperature';
COMMENT ON COLUMN sample.top_p IS 'Nucleus sampling cutoff';
COMMENT ON COLUMN sample.sample_index IS '0-based index among the samples drawn with this sampler';
COMMENT ON COLUMN sample.response_text IS 'The generated reply, up to max_new_tokens of the reading';
COMMENT ON COLUMN probe.checkpoint_id IS 'The checkpoint whose residuals were probed';
COMMENT ON COLUMN probe.chat_template IS 'Template of the chat contexts in the logit-lens job the residuals came from';
COMMENT ON COLUMN probe.answer_contexts IS 'Contexts used by the answer probe';
COMMENT ON COLUMN probe.answer_classes IS 'Distinct answers among them';
COMMENT ON COLUMN probe.is7_floor IS 'Share of the larger class (7 or not 7)';
COMMENT ON COLUMN probe.is7_contexts IS 'Contexts used by the is7 probe';
COMMENT ON COLUMN weight_change.checkpoint_a_id IS 'First model of the pair';
COMMENT ON COLUMN weight_change.checkpoint_b_id IS 'Second model of the pair';
COMMENT ON COLUMN weight_change.tensor_name IS 'Parameter name in the Hugging Face state dict';
COMMENT ON COLUMN weight_change.relative_change IS '||W_b - W_a||_F / ||W_a||_F';
COMMENT ON COLUMN unembed_row.checkpoint_a_id IS 'First model of the pair';
COMMENT ON COLUMN unembed_row.checkpoint_b_id IS 'Second model of the pair';
COMMENT ON COLUMN unembed_row.token_number IS 'The number whose single token''s lm_head row is compared';
COMMENT ON COLUMN unembed_row.norm_a IS 'L2 norm of the row in a';
COMMENT ON COLUMN unembed_row.norm_b IS 'L2 norm of the row in b';
COMMENT ON COLUMN unembed_row.cosine IS 'Cosine similarity of the row in a and in b';
COMMENT ON COLUMN corpus.corpus_id IS 'Key';
COMMENT ON COLUMN corpus.hf_dataset IS 'Hugging Face dataset repo';
COMMENT ON COLUMN corpus.training_stage IS 'The stage the dataset is used in';
COMMENT ON COLUMN corpus.scan_host IS 'Where the scan ran';
COMMENT ON COLUMN corpus.modal_app_id IS 'The Modal app of the scan whose result is stored; empty for local scans and where the log was not kept';
COMMENT ON COLUMN corpus_source.corpus_source_id IS 'Key';
COMMENT ON COLUMN corpus_source.corpus_id IS 'The dataset';
COMMENT ON COLUMN corpus_source.source_name IS 'Folder name under data/ in the repo, or "all"';
COMMENT ON COLUMN corpus_source.files_scanned IS 'Files of this source scanned completely';
COMMENT ON COLUMN phrase_count.corpus_source_id IS 'Where the matches were found';
COMMENT ON COLUMN phrase_count.phrase_pattern IS 'Which pattern matched';
COMMENT ON COLUMN phrase_count.match_count IS 'Number of matches';
COMMENT ON COLUMN chat_reply_count.corpus_id IS 'The chat dataset';
COMMENT ON COLUMN chat_reply_count.chat_column IS 'Which reply column was read';
COMMENT ON COLUMN chat_reply_count.ask_count IS 'Number of user turns';
COMMENT ON COLUMN phrase_text.phrase_text_id IS 'Key';
COMMENT ON COLUMN phrase_text.corpus_source_id IS 'Where the text was found';
COMMENT ON COLUMN phrase_text.text_kept IS 'Why this text was kept';
COMMENT ON COLUMN phrase_text.chat_column IS 'Chat rows: the column the reply came from';
COMMENT ON COLUMN frontier_run.frontier_run_id IS 'Key';
COMMENT ON COLUMN frontier_run.prompt_id IS 'The prompt sent (A, B, B2 or C)';
COMMENT ON COLUMN frontier_run.frontier_cli IS 'The CLI that ran the model';
COMMENT ON COLUMN frontier_run.model_name IS 'Model name as passed to the CLI';
COMMENT ON COLUMN frontier_run.run_number IS 'Repeat number of this setup, from 1';
COMMENT ON COLUMN frontier_run.response_text IS 'The final reply, whitespace trimmed';
COMMENT ON COLUMN frontier_run.source_file IS 'The run''s transcript (not published)';
COMMENT ON COLUMN frontier_tool_call.frontier_run_id IS 'The run';
COMMENT ON COLUMN frontier_tool_call.call_index IS 'Order of the call in the run, from 1';
COMMENT ON COLUMN frontier_tool_call.tool_name IS 'Tool name as the CLI reports it (Bash, Read, command_execution, run_command, ...)';
COMMENT ON COLUMN frontier_tool_call.tool_outcome IS 'What the CLI did with the call';
