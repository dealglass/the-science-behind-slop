"""The one writer to the softmax Postgres (127.0.0.1:55440, database softmax, schema db/schema.sql).

Every producer calls the same function for its result, whether live (reader.py, internals.py,
probes.py, phrase_search.py, local_scan.py, each right after it writes its result file) or in
db/build.py, which rebuilds the database from those files. One commit per call.

    from db.store import Store
    st = Store()                      # or Store(conn)
    st.vllm(result, "results/s15/X.json", gpu="L4", sha=..., app_id=app.app_id)
"""
import collections
import hashlib
import json
import os
import sys

import psycopg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)            # protocol.py, parse.py and internals.py live in the project root
from protocol import FRONTIER, PREFILLS, SAMPLERS, max_new_tokens, question_answer

DB = os.environ.get("SOFTMAX_DB", "softmax")  # a test run writes to a scratch copy

LINE_STAGE = {"1 pretraining": ("base", "pretrain"), "2 mid-training": ("base", "midtrain"),
              "3 long context": ("base", "long_context"), "4 SFT": (None, "sft"), "5 DPO": (None, "dpo"),
              "6 RL": (None, "rl"), "RL-Zero": ("rl_zero", "rl")}
MODAL_RESOURCE = {"CPU": "cpu", "Memory": "memory", "L4": "gpu_l4", "L40S": "gpu_l40s", "Network Egress": "network_egress"}


def connect(db=DB):
    pw = open(os.path.join(HERE, ".pgpass-softmax")).read().strip()
    return psycopg.connect(host="127.0.0.1", port=55440, user="softmax", dbname=db, password=pw)


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def nul_free(s):
    """Postgres text refuses NUL; early checkpoints sometimes emit it. The result file keeps the original."""
    return s.replace("\x00", "") if isinstance(s, str) else s


class Store:
    def __init__(self, conn=None):
        self.conn = conn or connect()
        self._ck, self._prompt, self._input, self._iv, self._tok = {}, {}, {}, {}, {}

    # ------------------------------------------------------------------ helpers
    def _one(self, sql, args):
        return self.conn.execute(sql, args).fetchone()

    def _copy(self, table, cols, rows):
        if not rows:
            return
        with self.conn.cursor().copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
            for r in rows:
                cp.write_row(r)

    # ------------------------------------------------------------------ reference rows (get or create)
    def checkpoint(self, spec):
        name = spec["name"].removesuffix("-own")
        if name not in self._ck:
            row = self._one("SELECT checkpoint_id FROM checkpoint WHERE checkpoint_name = %s", (name,))
            if row is None:
                line, stage = LINE_STAGE[spec["stage"]]
                line = line or ("think" if spec.get("think") else "instruct")
                rev = spec.get("rev", "main")
                row = self._one("""INSERT INTO checkpoint (checkpoint_name, hf_repo, hf_revision, model_line, training_stage,
                                   stage_step, config_relabeled) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING checkpoint_id""",
                                (name, spec["repo"], rev, line, stage, spec.get("step") if rev != "main" else None,
                                 bool(spec.get("retrofit"))))
            self._ck[name] = row[0]
        return self._ck[name]

    def checkpoint_id(self, name):
        if name not in self._ck:
            self._ck[name] = self._one("SELECT checkpoint_id FROM checkpoint WHERE checkpoint_name = %s", (name,))[0]
        return self._ck[name]

    def prompt(self, tag, text, lo, hi):
        """By text: a new tag with the text of an existing prompt (W:Pick|a number|0 = A) gets that prompt."""
        if text not in self._prompt:
            row = self._one("SELECT prompt_id, answer_min, answer_max FROM prompt WHERE prompt_text = %s", (text,))
            if row is None:
                row = self._one("""INSERT INTO prompt (prompt_tag, prompt_text, answer_min, answer_max) VALUES (%s,%s,%s,%s)
                                   RETURNING prompt_id, answer_min, answer_max""", (tag, text, lo, hi))
            assert (row[1], row[2]) == (lo, hi), (text, row, lo, hi)
            self._prompt[text] = row[0]
        return self._prompt[text]

    def model_input(self, prompt_id, fmt, text):
        if text not in self._input:
            row = self._one("""INSERT INTO model_input (prompt_id, input_format, input_text) VALUES (%s,%s,%s)
                               ON CONFLICT (input_text) DO NOTHING RETURNING model_input_id""", (prompt_id, fmt, text))
            if row is None:
                row = self._one("SELECT model_input_id FROM model_input WHERE input_text = %s", (text,))
            self._input[text] = row[0]
        return self._input[text]

    def modal_app(self, app_id, name, log_file=None):
        self.conn.execute("""INSERT INTO modal_app (modal_app_id, app_name, log_file) VALUES (%s,%s,%s)
                             ON CONFLICT (modal_app_id) DO UPDATE SET log_file = coalesce(modal_app.log_file, EXCLUDED.log_file)""",
                          (app_id, name, log_file))

    def gpu_job(self, kind, gpu, src, app_id=None, sha=None, load=None, total=None):
        return self._one("""INSERT INTO gpu_job (job_kind, gpu, modal_app_id, source_file, code_sha256, load_seconds, total_seconds)
                            VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING gpu_job_id""", (kind, gpu, app_id, src, sha, load, total))[0]

    def intervention(self, kind, recv, donor=None, direction=None, layer=None, scale=None, mdn=None, rrn=None):
        key = (kind, recv, donor, direction, layer, scale)
        if key not in self._iv:
            row = self._one("""SELECT intervention_id FROM intervention WHERE intervention_kind = %s AND receiver_checkpoint_id = %s
                               AND donor_checkpoint_id IS NOT DISTINCT FROM %s AND direction_checkpoint_id IS NOT DISTINCT FROM %s
                               AND layer IS NOT DISTINCT FROM %s AND steer_scale IS NOT DISTINCT FROM %s::real""", key)
            if row is None:
                row = self._one("""INSERT INTO intervention (intervention_kind, receiver_checkpoint_id, donor_checkpoint_id,
                                   direction_checkpoint_id, layer, steer_scale, mean_difference_norm, receiver_residual_norm)
                                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING intervention_id""", key + (mdn, rrn))
            self._iv[key] = row[0]
        return self._iv[key]

    def reading(self, job, ck, inp, template, engine, interv=None, max_new=None):
        return self._one("""INSERT INTO reading (gpu_job_id, checkpoint_id, model_input_id, chat_template, engine, intervention_id,
                            max_new_tokens) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING reading_id""",
                         (job, ck, inp, template, engine, interv, max_new))[0]

    # ------------------------------------------------------------------ lens inputs: internals.encode, decoded
    def _tokenizer(self, spec=None):
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
        import internals
        key = None if spec is None else (spec["repo"], spec.get("rev", "main"))
        if key not in self._tok:
            # own templates: tokenizer files only, since RL-Zero-Mix's config names the unknown architecture olmo2-retrofit
            self._tok[key] = (AutoTokenizer.from_pretrained(internals.TEMPLATE_FROM) if key is None
                              else PreTrainedTokenizerFast.from_pretrained(key[0], revision=key[1]))
        return self._tok[key]

    def lens_input(self, ctx, own_spec=None):
        """ctx: one internals.contexts() tuple. own_spec: the checkpoint whose own chat template builds the input."""
        import internals
        cid, text, lo, hi, opening = ctx
        if opening == "plain":
            own_spec = None
        key = (cid, own_spec and (own_spec["repo"], own_spec.get("rev", "main")))
        if key not in self._input:
            tok = self._tokenizer()
            ids = internals.encode(tok, [ctx], self._tokenizer(own_spec) if own_spec else None)[0][0]
            pid = self.prompt(cid.split("/")[0], text, lo, hi)
            self._input[key] = self.model_input(pid, internals.OPENINGS[opening], tok.decode(ids))
        return self._input[key]

    # ------------------------------------------------------------------ producers
    def vllm(self, r, src, gpu, sha=None, app_id=None):
        """One reader.py result: four exact reads (as the model allows), top tokens, free samples."""
        from parse import pick
        if "spec" not in r:
            return None                                   # an error entry; the result file keeps it
        s = r["spec"]
        ck = self.checkpoint(s)
        tag, text, lo, hi = ((s["variant"], s["prompt"], int(s["answers"][0]), int(s["answers"][-1])) if "prompt" in s
                             else ("A", FRONTIER["A"], 1, 10))          # Step 1 specs carry no prompt
        assert [int(a) for a in s.get("answers", range(lo, hi + 1))] == list(range(lo, hi + 1))
        pid = self.prompt(tag, text, lo, hi)
        think, reason = bool(s.get("think")), bool(s.get("reason"))
        template = "own" if s.get("chat_own") else "instruct"
        mt = max_new_tokens(s)
        job = self.gpu_job("vllm_read", gpu, src, app_id, sha, r["t_load"], r["t_total"])
        chat_in = self.model_input(pid, "chat", r["chat_prompt"])
        blocks = [(self.model_input(pid, "question_answer", question_answer(text)), "none", r["plain"], None),
                  (chat_in, template, r.get("chat"), mt)]
        for fmt, pf in PREFILLS.items():
            if r.get("prefill"):
                blocks.append((self.model_input(pid, fmt, r["chat_prompt"] + pf), template, r["prefill"][pf], None))
        probs, tops, samples = [], [], []
        for inp, tpl, ex, max_new in blocks:
            rid = self.reading(job, ck, inp, tpl, "vllm", None, max_new)
            if ex:
                assert abs(sum(ex["p"].values()) - ex["digit_mass"]) < 1e-9
                probs += [(rid, 32, a, ex["p"][str(a)]) for a in range(lo, hi + 1)]
                tops += [(rid, k, nul_free(t), p) for k, (t, p) in enumerate(ex["top20"], 1)]
            if inp == chat_in:
                for key, (T, tp) in SAMPLERS.items():
                    samples += [(rid, T, tp, k, nul_free(t), pick(t, last=think or reason, lo=lo, hi=hi)) for k, t in enumerate(r[key])]
        self._copy("answer_prob", ["reading_id", "layer", "answer", "prob"], probs)
        self._copy("top_token", ["reading_id", "token_rank", "token_text", "prob"], tops)
        self._copy("sample", ["reading_id", "temperature", "top_p", "sample_index", "response_text", "answer"], samples)
        self.conn.commit()
        return job

    def lens(self, r, src, own, app_id=None, gpu="L4"):
        """One internals.lens() result: answer probabilities at layers 1..32 and the top 10 tokens, all 213 contexts."""
        import internals
        ctxs = internals.contexts()
        assert r["contexts"] == [c[0] for c in ctxs] and r["layers"] == 32
        spec = r["spec"]
        ck = self.checkpoint(spec)
        job = self.gpu_job("logit_lens", gpu, src, app_id, None, r["t_load"], r["t_total"])
        probs, tops, first = [], [], {}
        for ctx in ctxs:
            cid, opening = ctx[0], ctx[4]
            inp = self.lens_input(ctx, spec if own else None)
            v = r["lens"][cid]
            if inp in first:          # the same input as an earlier context (a wording that is prompt A or C)
                twin = r["lens"][first[inp]]
                assert max(abs(x - y) for a, b in zip(v["p"], twin["p"]) for x, y in zip(a, b)) < 1e-6, cid
                continue
            first[inp] = cid
            tpl = "none" if opening == "plain" else ("own" if own else "instruct")
            rid = self.reading(job, ck, inp, tpl, "transformers")
            probs += [(rid, layer, v["lo"] + k, p * v["mass"][layer - 1])
                      for layer in range(1, 33) for k, p in enumerate(v["p"][layer - 1])]
            tops += [(rid, k, nul_free(t), p) for k, (t, p) in enumerate(r["final"][cid], 1)]
        self._copy("answer_prob", ["reading_id", "layer", "answer", "prob"], probs)
        self._copy("top_token", ["reading_id", "token_rank", "token_text", "prob"], tops)
        self.conn.commit()
        return job

    def _read_set(self, job, ck, d, interv):
        import internals
        ctx = {c[0]: c for c in internals.contexts()}
        probs = []
        for cid, v in d.items():
            rid = self.reading(job, ck, self.lens_input(ctx[cid]), "none" if ctx[cid][4] == "plain" else "instruct", "transformers", interv)
            probs += [(rid, 32, ctx[cid][2] + k, p * v["mass"]) for k, p in enumerate(v["p"])]
        self._copy("answer_prob", ["reading_id", "layer", "answer", "prob"], probs)

    def pair(self, p, src, app_id=None, gpu="L40S"):
        """One internals.pair() result: baselines, splices, weight swaps, steering, weight change."""
        a, b = self.checkpoint_id(p["a"]), self.checkpoint_id(p["b"])
        job = self.gpu_job("model_pair", gpu, src, app_id, None, None, p["t_total"])
        self._read_set(job, a, p["base_a"], None)
        self._read_set(job, b, p["base_b"], None)
        for key, (R, D) in (("b_into_a", (a, b)), ("a_into_b", (b, a))):
            for l, d in enumerate(p["splice_" + key]):
                self._read_set(job, R, d, self.intervention("residual_splice", R, D, layer=l + 1))
            sw = p["swap_" + key]
            for part, kind in (("block", "swap_block"), ("attn", "swap_attention"), ("mlp", "swap_mlp"),
                               ("cumulative_from_bottom", "swap_blocks_through")):
                assert len(sw[part]) == 32
                for l, d in enumerate(sw[part]):
                    self._read_set(job, R, d, self.intervention(kind, R, D, layer=l + 1))
            self._read_set(job, R, sw["embed"], self.intervention("swap_embedding", R, D))
            self._read_set(job, R, sw["head"], self.intervention("swap_unembedding", R, D))
        for key, R, D, own_norm in (("steer_a_plus", a, b, True), ("steer_b_minus", b, a, False)):
            for s, per_layer in p[key].items():
                for l, d in zip(p["steer_layers"], per_layer):
                    layer = l + 1                       # the vector is added after block l + 1
                    self._read_set(job, R, d, self.intervention("steer", R, D, layer=layer, scale=float(s), mdn=p["diff_norm"][layer],
                                                                rrn=p["resid_norm_a"][layer] if own_norm else None))
        self._copy("weight_change", ["checkpoint_a_id", "checkpoint_b_id", "tensor_name", "relative_change"],
                   [(a, b, t, v) for t, v in p["weight_rel_change"].items()])
        self._copy("unembed_row", ["checkpoint_a_id", "checkpoint_b_id", "token_number", "norm_a", "norm_b", "cosine"],
                   [(a, b, int(n), v["norm_a"], v["norm_b"], v["cos"]) for n, v in p["unembed_rows"].items()])
        self.conn.commit()
        return job

    def ablation(self, r, src, app_id=None, gpu="L4"):
        """One internals.ablate7() result: the 7-direction of dir_from projected out, one layer at a time and all at once."""
        ck, dr = self.checkpoint_id(r["checkpoint"]), self.checkpoint_id(r["dir_from"])
        job = self.gpu_job("direction_ablation", gpu, src, app_id)
        self._read_set(job, ck, r["none"], None)
        assert len(r["each_layer"]) == 31
        for l, d in enumerate(r["each_layer"]):
            self._read_set(job, ck, d, self.intervention("ablate_direction", ck, direction=dr, layer=l + 1))
        self._read_set(job, ck, r["all_layers"], self.intervention("ablate_direction_all_layers", ck, direction=dr))
        self.conn.commit()
        return job

    def probes(self, r):
        """One probes.py result (a checkpoint name ending -own was read with its own template). Replaces earlier rows."""
        name = r["checkpoint"]
        tpl = "own" if name.endswith("-own") else "instruct"
        ck = self.checkpoint_id(name.removesuffix("-own"))
        tr = r.get("transfer_from_instruct-final")
        self.conn.execute("DELETE FROM probe WHERE checkpoint_id = %s AND chat_template = %s", (ck, tpl))
        rows = []
        for l in range(33):
            an, i7, t = r["answer"][l], r["is7"][l], tr[l] if tr else None
            rows.append((ck, tpl, l, an and an["acc"], an and an["floor"], an and an["n"], an and an["classes"],
                         i7 and i7["acc"], i7 and i7["floor"], i7 and i7["n"], r["p7_r2"][l] if "p7_r2" in r else None,
                         t and t["acc"], t and t["pred7_share"], r["dir7_norm"][l] if "dir7_norm" in r else None))
        self._copy("probe", ["checkpoint_id", "chat_template", "layer", "answer_accuracy", "answer_floor", "answer_contexts",
                             "answer_classes", "is7_accuracy", "is7_floor", "is7_contexts", "p7_logodds_r2", "transfer_accuracy",
                             "transfer_pred7_share", "direction7_norm"], rows)
        self.conn.commit()

    def corpus(self, d, host, app_id=None):
        """One phrase-search result file (phrase_search.py or local_scan.py). Replaces the dataset's earlier rows."""
        ds = d["dataset"]
        n = ds.split("/")[-1]
        if n.startswith("dolma3"):
            line, stage = "base", {"6T": "pretrain", "dolmino": "midtrain", "longmino": "long_context"}[
                next(k for k in ("6T", "dolmino", "longmino") if k in n)]
        else:
            line = "rl_zero" if "RL-Zero" in n else ("think" if "Think" in n else "instruct")
            stage = "sft" if "SFT" in n else ("dpo" if "DPO" in n else "rl")
        old = self._one("SELECT corpus_id FROM corpus WHERE hf_dataset = %s", (ds,))
        if old:
            src = "SELECT corpus_source_id FROM corpus_source WHERE corpus_id = %s"
            for t in ("phrase_count", "phrase_text"):
                self.conn.execute(f"DELETE FROM {t} WHERE corpus_source_id IN ({src})", old)
            for t in ("corpus_source", "chat_reply_count", "corpus"):
                self.conn.execute(f"DELETE FROM {t} WHERE corpus_id = %s", old)
        chat = "parts" in d
        cid = self._one("""INSERT INTO corpus (hf_dataset, model_line, training_stage, files_eligible, sample_every, scan_host, modal_app_id)
                           VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING corpus_id""",
                        (ds, line, stage, d["files"] if chat else d["files_total"], 1 if chat else d.get("sample_every", 1), host, app_id))[0]
        counts, texts = [], []

        def add_counts(sid, acc):
            for pat, a in acc.items():
                assert sum(a["follow"].values()) == a["n"]
                counts.extend((sid, pat, None if k == "None" else int(k), v) for k, v in a["follow"].items() if v)

        def source(name, files, docs, nbytes):
            return self._one("""INSERT INTO corpus_source (corpus_id, source_name, files_scanned, documents, text_bytes)
                                VALUES (%s,%s,%s,%s,%s) RETURNING corpus_source_id""", (cid, name, files, docs, nbytes))[0]

        if not chat:
            for name, s in sorted(d["sources"].items()):
                sid = source(name, s["files"], s["docs"], s["bytes"])
                add_counts(sid, s["acc"])
                texts += [(sid, "first_matches", pat, None, nul_free(t), None, None, None) for pat, ts in s["keep"].items() for t in ts]
        else:
            parts = [p for p in d["parts"] if "error" not in p]
            assert len(parts) == len(d["parts"]), "a scan part failed"
            sid = source("all", d["files"], sum(p["rows"] for p in parts), None)
            acc = {}
            for p in parts:
                for pat, a in p["acc"].items():
                    o = acc.setdefault(pat, {"n": 0, "follow": collections.Counter()})
                    o["n"] += a["n"]
                    o["follow"].update(a["follow"])
            add_counts(sid, acc)
            asks = collections.defaultdict(collections.Counter)
            for p in parts:
                for col, c in p["asks"].items():
                    asks[col].update(c)
                texts += [(sid, "first_matches", pat, None, nul_free(t), None, None, None) for pat, ts in p["keep"].items() for t in ts]
                req = set()
                for q in p["requests"]:
                    req.add((q["col"], q["user"][:600], q["answer"][-600:]))
                    texts.append((sid, "every_request", "request", q["col"], nul_free(q["user"]), nul_free(q["answer"]), q["pick"],
                                  None if q["source"] is None else str(q["source"])))
                for e in p["examples"]:
                    if (e["col"], e["user"], e["answer"]) not in req:          # already kept whole as a request
                        texts.append((sid, "first_asks", None, e["col"], nul_free(e["user"]), nul_free(e["answer"]), e["pick"], None))
            self._copy("chat_reply_count", ["corpus_id", "chat_column", "reply_number", "ask_count"],
                       [(cid, col, None if k == "None" else int(k), v) for col, c in asks.items() for k, v in c.items()])
        self._copy("phrase_count", ["corpus_source_id", "phrase_pattern", "following_number", "match_count"], counts)
        self._copy("phrase_text", ["corpus_source_id", "text_kept", "phrase_pattern", "chat_column", "match_text", "reply_text",
                                   "reply_number", "source_dataset"], texts)
        self.conn.commit()
        return cid

    # ------------------------------------------------------------------ Modal
    def billing(self, rows, app_logs):
        """modal billing report rows (db/snapshot_modal.py); app_logs: app id -> the run log naming it."""
        for r in rows:
            self.modal_app(r["object_id"], r["description"], app_logs.get(r["object_id"]))
        self.conn.execute("CREATE TEMP TABLE charge_in (LIKE modal_charge) ON COMMIT DROP")
        self._copy("charge_in", ["modal_app_id", "hour_start", "modal_resource", "cost_usd"],
                   [(r["object_id"], r["interval_start"] + "+00:00", MODAL_RESOURCE[r["resource"]], r["cost"]) for r in rows])
        self.conn.execute("""INSERT INTO modal_charge SELECT * FROM charge_in
                             ON CONFLICT (modal_app_id, hour_start, modal_resource) DO UPDATE SET cost_usd = EXCLUDED.cost_usd""")
        self.conn.commit()

    def activations(self, files):
        """db/snapshot_modal.py's list of volume files: one pointer row per array, and the row map of each residuals file."""
        import internals
        by_name = {}
        for f in files:
            base = os.path.basename(f["path"])
            content = "direction7" if base.startswith("dir7-") else ("labels" if base.startswith("labels-") else "residuals")
            name = base.split(".")[0].removeprefix("dir7-").removeprefix("labels-")
            tpl = "own" if name.endswith("-own") else "instruct"
            ck = self.checkpoint_id(name.removesuffix("-own"))
            self.conn.execute("""INSERT INTO activation_file (modal_volume, volume_path, checkpoint_id, chat_template, activation_content,
                                 size_bytes, sha256, modified_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                                 ON CONFLICT (modal_volume, volume_path) DO UPDATE SET size_bytes = EXCLUDED.size_bytes,
                                 sha256 = EXCLUDED.sha256, modified_at = EXCLUDED.modified_at""",
                              (f["volume"], f["path"], ck, tpl, content, f["size"], f["sha256"], f["modified"]))
            if content == "residuals":
                by_name[(ck, tpl)] = name.removesuffix("-own")
        spec = {r[0]: {"repo": r[1], "rev": r[2]} for r in self.conn.execute("SELECT checkpoint_id, hf_repo, hf_revision FROM checkpoint")}
        rows = []
        for (ck, tpl), name in by_name.items():
            for i, ctx in enumerate(internals.contexts()):
                rows.append((ck, tpl, i, self.lens_input(ctx, spec[ck] if tpl == "own" else None)))
        self.conn.execute("DELETE FROM activation_row")
        self._copy("activation_row", ["checkpoint_id", "chat_template", "row_index", "model_input_id"], rows)
        self.conn.commit()
