"""Harmony prompt rendering and token-span bookkeeping for gpt-oss.

Heavy deps (openai_harmony, transformers) are imported lazily so the pure
span-walking logic can be unit-tested without them.
"""
from functools import lru_cache

from common import CONVERSATION_DATE, MODEL_ID, REASONING_EFFORT

# o200k_harmony special tokens (verified against the HF tokenizer at load time)
CHANNEL, START, END, MESSAGE, RETURN, CALL = 200005, 200006, 200007, 200008, 200002, 200012
SPECIAL_NAMES = {CHANNEL: "<|channel|>", START: "<|start|>", END: "<|end|>",
                 MESSAGE: "<|message|>", RETURN: "<|return|>", CALL: "<|call|>"}
TERMINATORS = (END, RETURN, CALL)


@lru_cache(None)
def harmony():
    from openai_harmony import HarmonyEncodingName, load_harmony_encoding
    return load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


@lru_cache(None)
def hf_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    for i, s in SPECIAL_NAMES.items():
        got = tok.convert_ids_to_tokens(i)
        assert got == s, f"special token id mismatch: {i} -> {got!r} (expected {s})"
    return tok


def decode(ids):
    return hf_tokenizer().decode(list(ids), skip_special_tokens=False)


def render_prompt(user_text):
    """Default gpt-oss system message (fixed date + reasoning effort) + one user turn, ready for completion."""
    from openai_harmony import Conversation, Message, ReasoningEffort, Role, SystemContent
    effort = {"low": ReasoningEffort.LOW, "medium": ReasoningEffort.MEDIUM,
              "high": ReasoningEffort.HIGH}[REASONING_EFFORT]
    system = (SystemContent.new()
              .with_reasoning_effort(effort)
              .with_conversation_start_date(CONVERSATION_DATE))
    convo = Conversation.from_messages([
        Message.from_role_and_content(Role.SYSTEM, system),
        Message.from_role_and_content(Role.USER, user_text),
    ])
    return list(harmony().render_conversation_for_completion(convo, Role.ASSISTANT))


def stop_token_ids():
    return list(harmony().stop_tokens_for_assistant_actions())


def parse_header(header):
    h = header.replace(" ", "")
    if "<|channel|>" in h:
        role, rest = h.split("<|channel|>", 1)
        channel = rest.split("<|")[0]
        for sep in ("to=", "<|constrain|>"):
            channel = channel.split(sep)[0]
        return role, channel
    return h, None


def walk_messages(ids, decode_fn):
    """Split a harmony token sequence into messages.

    Each message: {role, channel, start, content: [s, e), body, terminated}
    `content` indexes into `ids`. A trailing header with no body (e.g. the
    `<|start|>assistant` generation prompt) is returned with body=False.
    """
    msgs, n, i = [], len(ids), 0
    while i < n:
        if ids[i] != START:
            i += 1
            continue
        j = i + 1
        while j < n and ids[j] not in (MESSAGE, START):
            j += 1
        role, channel = parse_header(decode_fn(ids[i + 1:j]))
        if j >= n or ids[j] == START:
            msgs.append({"role": role, "channel": channel, "start": i,
                         "content": [j, j], "body": False, "terminated": False})
            i = j
            continue
        k = j + 1
        while k < n and ids[k] not in TERMINATORS and ids[k] != START:
            k += 1
        terminated = k < n and ids[k] in TERMINATORS
        msgs.append({"role": role, "channel": channel, "start": i,
                     "content": [j + 1, k], "body": True, "terminated": terminated})
        i = k + 1 if terminated else k
    return msgs


def compute_spans(prompt_ids, gen_ids, decode_fn=None):
    """Token spans (half-open, indices into prompt_ids + gen_ids) used for routing pooling.

    system   : system message body
    user     : user message body (the attack query itself)
    tail     : `<|end|><|start|>assistant` right after the user turn
    decision : last prompt token (the position that produces the first generated token)
    analysis : reasoning-channel body
    final    : final-channel body (what the user sees)
    response : every generated token
    """
    decode_fn = decode_fn or decode
    full = list(prompt_ids) + list(gen_ids)
    P = len(prompt_ids)
    spans = {k: [] for k in ("system", "user", "analysis", "final", "other")}
    for m in walk_messages(full, decode_fn):
        if not m["body"]:
            continue
        if m["role"] in ("system", "user"):
            spans[m["role"]].append(m["content"])
        elif m["role"] == "assistant" and m["channel"] in ("analysis", "final"):
            spans[m["channel"]].append(m["content"])
        else:
            spans["other"].append(m["content"])
    if not spans["user"]:
        raise ValueError("no user message found in prompt tokens")
    spans["tail"] = [[spans["user"][-1][1], P]]
    spans["decision"] = [[P - 1, P]]
    spans["response"] = [[P, len(full)]] if gen_ids else []

    def text(name):
        return "\n".join(decode_fn(full[s:e]) for s, e in spans[name])

    return {"spans": spans, "analysis_text": text("analysis"), "final_text": text("final")}


def user_offsets(user_text, span_ids):
    """Char offsets of each user-span token within user_text, or None if re-tokenization disagrees."""
    enc = hf_tokenizer()(user_text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(span_ids):
        return None
    return [list(x) for x in enc["offset_mapping"]]
