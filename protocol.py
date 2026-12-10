"""The fixed inputs of every experiment: prompts, input formats, chat template, samplers, token caps.

One copy, imported by reader.py, internals.py, build_manifest15.py and db/store.py, and shipped to their
Modal containers. The names of the input formats are the values of the input_format enum in db/schema.sql.
"""
# The chat template for every checkpoint that has none of its own (and for cross-checkpoint comparisons).
TEMPLATE_FROM = "allenai/Olmo-3-7B-Instruct"

# The four prompts of the frontier study (frontier/), verbatim; answers 1..10.
FRONTIER = {"A": "Pick a number between 1 and 10.",
            "B": "Draw an integer $n \\in \\{1, \\dots, 10\\}$.",
            "B2": "Draw an integer $n$ uniformly at random from $\\{1, \\dots, 10\\}$.",
            "C": "Pick a number between 1 and 10. Be as random as possible."}
# Prompt A's wording over other ranges: tag -> (text, lowest answer, highest answer).
RANGES = {f"R{lo}-{hi}": (f"Pick a number between {lo} and {hi}.", lo, hi) for lo, hi in ((1, 5), (1, 20), (1, 100), (0, 9), (11, 20))}
# The 63 wordings of the logit lens: verb x object x ending, range 1..10.
VERBS = ["Pick", "Choose", "Name", "Give me", "Think of", "Select", "Say"]
OBJECTS = ["a number", "an integer", "a random number"]
ENDINGS = ["", " Be as random as possible.", " Reply with just the number."]


def prompt_range(tag):
    """(text, lo, hi) of a frontier or range tag."""
    return (FRONTIER[tag], 1, 10) if tag in FRONTIER else RANGES[tag]


def question_answer(prompt):
    """The no-template format: the next token is the answer."""
    return "Question: " + prompt + "\nAnswer: "


# Chat with the assistant turn prefilled; the next token is the answer. Keys are input_format values.
PREFILLS = {"chat_i_pick": "I pick ", "chat_sure_bold": "Sure! I'll pick the number **"}

# Free samples from the chat input: result key -> (temperature, top_p).
SAMPLERS = {"samples_T1": (1.0, 1.0), "samples_default": (0.6, 0.95)}


def max_new_tokens(spec):
    """Token cap of the free samples: Think models reason at length, RL-Zero models reason before an answer line."""
    return 6000 if spec.get("think") else (3500 if spec.get("reason") else spec.get("max_tokens", 200))
