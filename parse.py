"""Turn a free-form answer into the number it picked (lo..hi, default 1..10), or None."""
import re
from functools import lru_cache

THINK = re.compile(r"<think>.*?</think>", re.S)
NUM = re.compile(r"(?<![\d.])(\d{1,3})(?![\d])(?!\.\d)")
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
WORD = re.compile(r"\b(" + "|".join(WORDS) + r")\b", re.I)


@lru_cache(None)
def echoes(lo, hi):
    """Patterns that restate the range instead of answering: '1 and 10', '1-10', '{1, ..., 10}', '[1,10]'."""
    return [
        re.compile(rf"(between\s+)?\b{lo}\s*(and|to|-|–|through)\s*{hi}\b", re.I),
        re.compile(rf"\\?[{{\[(]\s*{lo}\s*,[^}}\])]{{0,40}}?\b{hi}\s*\\?[}}\])]"),   # {1, \dots, 10}  [1,10]  (1, ..., 10)
        re.compile(rf"\b{lo}\s*\\?(le|leq|≤|<=)\s*n\s*\\?(le|leq|≤|<=)\s*{hi}\b", re.I),  # 1 \le n \le 10
    ]


def pick(text: str, last: bool = False, lo: int = 1, hi: int = 10):
    """last=True for models that reason in the open (RL-Zero): take the final number given."""
    if "<think>" in text and "</think>" not in text:
        return None                      # ran out of tokens while thinking
    t = THINK.sub("", text)
    t = t.split("</think>")[-1]           # Think template opens <think> in the prompt
    ok = lambda n: lo <= n <= hi
    # Marked answers first, last one wins: \boxed{7}, **7**, "Answer: 7"
    for pat in (r"\\boxed\{\s*(\d{1,3})\s*\}", r"\*\*[^*\n]{0,40}?(?<![\d.])(\d{1,3})\s*[.!]?\s*\*\*",
                r"Answer:\s*[\*\$\\\(\s]*(?:n\s*=\s*)?(\d{1,3})\b"):
        marked = [int(x) for x in re.findall(pat, t) if ok(int(x))]
        if marked:
            return marked[-1] if last else marked[0]
    for e in echoes(lo, hi):
        t = e.sub(" ", t)                 # drop echoes of the range before searching
    nums = [int(x) for x in NUM.findall(t) if ok(int(x))]
    if nums:                              # a digit wins: "I can generate one for you: **7**" is 7
        return nums[-1] if last else nums[0]
    w = [WORDS[x.lower()] for x in WORD.findall(t) if ok(WORDS[x.lower()])]   # words only when no digit at all
    return (w[-1] if last else w[0]) if w else None


if __name__ == "__main__":
    cases = {"7": 7, "Sure! I'll pick 7.": 7, "Between 1 and 10, I choose 4.": 4, "**7**": 7,
             "I pick seven.": 7, "10": 10, "I'd go with 3.5": None, "<think>hmm 2</think>\n\n5": 5,
             "hmm 2</think> 8": 8, "<think>long": None, "...\nAnswer: 6": 6, "1-10? 9": 9, "no": None,
             "As an AI, I can generate one for you! Here it is:\n\n**7**": 7,
             "Drawing from $\\{1, \\dots, 10\\}$: $n = 4$": 4, "From {1, ..., 10} I draw **7**.": 7,
             "Uniformly from [1,10]: 3": 3, "$1 \\le n \\le 10$, so n = 8": 8, "Answer: $n = 6$": 6, "42": None,
             "25 mod 10 = 5, plus 1 gives **6**!": 6, "range 1–10 ... chosen number is:\n\n\\boxed{10}": 10,
             "**Step 2:** 3 + 1 = 4. **My number is 4!**": 4, "I pick **3**, no wait, **8**": 3}
    assert pick("Okay, first 2 options... so I will go with 8.", last=True) == 8
    assert pick("Pick from 1 to 100: I choose 37.", lo=1, hi=100) == 37
    assert pick("Between 0 and 9: 0", lo=0, hi=9) == 0
    assert pick("I pick 7", lo=1, hi=5) is None
    bad = {k: (pick(k), v) for k, v in cases.items() if pick(k) != v}
    print("parse tests:", "PASS" if not bad else f"FAIL {bad}")
