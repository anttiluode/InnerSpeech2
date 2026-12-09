"""Loading a causal LM, finding its parts, building prompts. (load / parts / readout_vectors copied from
anttiluode/OffsetResolvedJspaceLens, ol/model_io.py.)

Residual-stream convention used everywhere in this repo (the same as the offset lens):
    h_l = the INPUT of decoder block l = the output of block l-1;  h_0 = the token embeddings.
The lens slice at depth k is d h_L / d h_l with l = sl["layers"][k], and a push "at layer l" adds to h_l.
"""
import torch


def load(model_id, device="cuda", dtype="bfloat16"):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dt = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": dt} if major >= 5 else {"torch_dtype": dt}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def parts(model):
    """base model, decoder layers, input embedding, final norm, output head."""
    base = model.model
    return base, base.layers, model.get_input_embeddings(), base.norm, model.get_output_embeddings()


def out_tensor(o):
    return o[0] if isinstance(o, tuple) else o


def replace_out(o, new):
    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new


def readout_vectors(model, token_ids):
    """u_t: rows of the unembedding with the final RMSNorm gain folded in (readout directions on the pre-norm
    last-block output h_L)."""
    _, _, _, norm, head = parts(model)
    W = head.weight[token_ids].float()
    g = norm.weight.float()
    return (W * g.to(W.device)[None, :])


def n_layers(model):
    return len(parts(model)[1])


def set_attn(model, impl):
    try:
        model.set_attn_implementation(impl)
    except Exception:
        model.config._attn_implementation = impl


# ------------------------------------------------------------------------------------------- prompts
def enc(tok, s):
    return list(tok.encode(s, add_special_tokens=False)) if s else []


def chat_frame(tok):
    """(pre, post): the chat template around a user message, ending with the assistant's turn opened (thinking
    off where the template has that switch). None if the tokenizer has no chat template (base models): then a
    plain 'Instruction: ... Response:' frame is used."""
    tpl = getattr(tok, "chat_template", None)
    if not tpl or not hasattr(tok, "apply_chat_template"):
        return None
    msgs = [{"role": "user", "content": "@@USER@@"}]
    try:
        s = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    pre, post = s.split("@@USER@@")
    return pre, post


def build(tok, user_segments, assistant_text="", frame="auto"):
    """Token ids for a user message given as a list of text segments, then the opened assistant turn, then a
    forced assistant text. Each segment is tokenised on its own, so the position of every segment is exact
    (segment boundaries never merge into one token). Returns (ids, starts) with starts[i] = position of the
    first token of user segment i, starts[-1] = position where the assistant text begins."""
    fr = chat_frame(tok) if frame == "auto" else frame
    pre, post = fr if fr else ("Instruction: ", "\nResponse: ")
    ids = enc(tok, pre)
    starts = []
    for s in user_segments:
        starts.append(len(ids))
        ids += enc(tok, s)
    ids += enc(tok, post)
    starts.append(len(ids))
    ids += enc(tok, assistant_text)
    return ids, starts


def single_token(tok, s):
    t = enc(tok, s)
    return t[0] if len(t) == 1 else None


def variants(tok, w):
    """Single-token spellings of a word as a next token: ' w', 'w', ' W', 'W' (those that are one token)."""
    out = []
    for s in (" " + w, w, " " + w.capitalize(), w.capitalize()):
        t = single_token(tok, s)
        if t is not None and t not in out:
            out.append(t)
    return out


def first_token(tok, s):
    t = enc(tok, s)
    return t[0] if t else None
