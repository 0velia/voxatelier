"""Build golden test data for vs-text from the Python reference implementation.

Usage: python make_text_golden.py <VoiceStudio repo> <upstream OmniVoice repo> <tokenizer.json> <out.json>
Needs: pip install "tokenizers<0.23"
"""
import ast, json, random, re, sys, runpy, unicodedata, difflib, logging
from typing import Optional, Union
from tokenizers import Tokenizer

vs, up, tok_path, out = sys.argv[1:5]

def load_funcs(path, names, glb):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, (ast.FunctionDef, ast.Assign)) and
            (getattr(n, "name", None) in names or
             (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))))]
    mod = ast.Module(body=keep, type_ignores=[])
    exec(compile(mod, path, "exec"), glb)
    return glb

vd = runpy.run_path(f"{vs}/omnivoice/utils/voice_design.py")
text_mod = runpy.run_path(f"{vs}/omnivoice/utils/text.py")
dur_mod = runpy.run_path(f"{vs}/omnivoice/utils/duration.py")
est = dur_mod["RuleDurationEstimator"]()

import types
lang_map = types.ModuleType("omnivoice.utils.lang_map")
lang_map.__dict__.update(runpy.run_path(f"{vs}/omnivoice/utils/lang_map.py"))
sys.modules["omnivoice"] = types.ModuleType("omnivoice")
sys.modules["omnivoice.utils"] = types.ModuleType("omnivoice.utils")
sys.modules["omnivoice.utils.lang_map"] = lang_map

glb = {"re": re, "difflib": difflib, "Optional": Optional, "Union": Union, "logger": logging.getLogger("x")}
glb.update({k: v for k, v in vd.items() if k.startswith("_INSTRUCT") or k == "_ZH_RE"})
load_funcs(f"{vs}/omnivoice/models/omnivoice.py",
           {"_base_language_candidates", "_resolve_language", "_resolve_instruct"}, glb)
up_glb = {"re": re, "Optional": Optional}
load_funcs(f"{up}/omnivoice/models/omnivoice.py", {"_combine_text", "_NONVERBAL_PATTERN"}, up_glb)
combine = up_glb["_combine_text"]
NONVERBAL = up_glb["_NONVERBAL_PATTERN"]

tok = Tokenizer.from_file(tok_path)
def enc(s): return tok.encode(s, add_special_tokens=False).ids
def enc_nonverbal(text):
    parts, last = [], 0
    for m in NONVERBAL.finditer(text):
        if m.start() > last:
            ids = enc(text[last:m.start()])
            if ids: parts.append(ids)
        ids = enc(m.group())
        if ids: parts.append(ids)
        last = m.end()
    if last < len(text):
        ids = enc(text[last:])
        if ids: parts.append(ids)
    return [i for p in parts for i in p] if parts else enc(text)

ln = ("Matahari mulai tenggelam ketika Haruto-kun berdiri di depan gerbang sekolah. "
      "\u201cOnii-chan, kamu lama sekali!\u201d teriak Yui sambil cemberut. \u2026Aku hanya bisa tersenyum. "
      "Harga roti itu Rp12.500, tapi uangku cuma 3,5 ribu. [sigh] Hari ini benar-benar sial! "
      "Dr. Tanaka bilang ujian dimulai jam 07.30 tepat\u2014jangan terlambat, ya?")
corpus = [
    "", " ", "Halo, apa kabar?  Ini   tes 123.\nBaris baru", ln,
    "Hello world! It's a test, isn't it? We'll see... OK?!", "I'M HERE, YOU'RE THERE, THEY'VE GONE",
    "你好，世界！今天天气很好。", "こんにちは、世界。カタカナとひらがな。", "안녕하세요 세계", "مَرْحَبًا بِالْعَالَم",
    "नमस्ते दुनिया", "Chào thế giới", "Cha\u0300o the\u0302\u0301 gio\u031b\u0301i", "Emoji 🌍🎉 test 👍🏽",
    "tab\tsep\t\tline\r\nnew  \n\n  end   ", "  leading and trailing  ", "a\u00a0b\u2003c\u3000d", "1234567890 3.14159 1,000,000",
    "email@example.com https://example.com/path?x=1&y=2", "[laughter] haha [sigh] [surprise-wa] oke [unknown-tag]",
    "<|text_start|>inside<|text_end|> <|endoftext|>", "\u2018quoted\u2019 \u201cdouble\u201d \u00abguillemets\u00bb", "（括号）与(paren)",
    "ﬁ ligature and Ｆｕｌｌｗｉｄｔｈ ＡＢＣ", "\u200bzero\u200bwidth\u200djoiner", "Ελληνικά Русский Ⴀ ქართული",
]
rng = random.Random(1234)
pool = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + list(" \t\n\r.,;:!?'\"()[]{}-_/\\@#$%^&*+=<>|~`") +
        list("éèüñçßøåœæÀÉÎÕÜ") + list("你好世界中文汉字") + list("ひらがなカタカナ") + list("한국어") + list("ру́сский") +
        list("…—–“”‘’«»。，！？") + ["\u00a0", "\u3000", "\u200b", "\u0301", "🌍", "🎉", "'s", "'ll", "  ", "\n\n"])
for _ in range(600):
    corpus.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 40))))

tokens = [{"text": s, "ids": enc(s)} for s in corpus]

combine_cases = []
for s in corpus[:40] + [("  ref teks  ", " target "), ("你好 ", "world 世界 ok")]:
    if isinstance(s, tuple): ref, t = s
    else: ref, t = None, s
    full = combine(t, ref)
    combine_cases.append({"text": t, "ref": ref, "combined": full,
                          "wrapped_ids": enc_nonverbal(f"<|text_start|>{full}<|text_end|>")})

langs = ["Indonesian", "indonesian", "id", "ID", "English", "en", "pt-BR", "es_MX", "Portuguese (Brazil)",
         "Arabic", "ar", "tl", "Tagalog", "zh-Hans", "Chinese (Simplified)", "Javanese", "jw", "Sundanese",
         "None", "none", "", "Klingon", "Japanese", "ja", "Korean", "Malay", "Minangkabau", "Balinese", "x-y-z"]
lang_cases = [{"input": l, "resolved": glb["_resolve_language"](l)} for l in langs]

instructs = ["female, young adult, low pitch", " Female ,Young Adult，low pitch ", "male, indian accent",
             "女，青年", "female, 四川话", "male, female", "femal", "whisper", "", "   ", "elderly, very high pitch",
             "teenager,japanese accent", "male, [object Object], child", "高音调, male"]
instruct_cases = []
for s in instructs:
    for zh in (False, True):
        try: r = {"ok": glb["_resolve_instruct"](s, use_zh=zh)}
        except ValueError: r = {"err": True}
        instruct_cases.append({"input": s, "use_zh": zh, **r})

dur_cases = []
for s in corpus[:30] + [corpus[i] for i in range(40, 140)]:
    dur_cases.append({"text": s, "weight": est.calculate_total_weight(s),
                      "est_default": est.estimate_duration(s, "Nice to meet you.", 25),
                      "est_ref": est.estimate_duration(s, "Halo semuanya, apa kabar hari ini?", 87)})

chunk_texts = [ln, ln * 3, "Mr. Smith went to Washington. He said: \"Hello!\" Then left... Really?! Yes.",
               "你好。我很好！你呢？我也很好，谢谢。", "One.Two.Three", "Halo semuanya. Ini kalimat kedua! Dan ketiga? Ya.",
               "Dr. Rina membayar 3,5 juta. Selesai.", "\"Pergi!\" katanya.", "a. b. c. d. e. f.", "wait...what", "Nilai 3.5 dan site.com, e.g. ini."]
chunk_cases = []
for t in chunk_texts:
    for cl in (5, 10, 20, 40, 80, 200):
        for mn in (None, 3):
            chunk_cases.append({"text": t, "chunk_len": cl, "min": mn,
                                "chunks": text_mod["chunk_text_punctuation"](t, cl, mn)})
punct_cases = [{"text": t, "out": text_mod["add_punctuation"](t)} for t in ["halo", "halo.", "你好", "", "  x  ", "end\u2026", "q?"]]
pause_cases = [{"text": t, "segments": text_mod["parse_pause_markers"](t)} for t in
               ["a b", "Satu.[pause 1.5s] Dua [PAUSE][pause 200ms]tiga", "[pause 20s]x", "[pause]", "x[pause 2.5]y",
                "[ pause  0.0005 s ]z", "[pausex]", "no markers [here]"]]

json.dump({"tokens": tokens, "combine": combine_cases, "langs": lang_cases, "instructs": instruct_cases,
           "durations": dur_cases, "chunks": chunk_cases, "punct": punct_cases, "pauses": pause_cases},
          open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("tokens", len(tokens), "combine", len(combine_cases), "chunks", len(chunk_cases), "durations", len(dur_cases))
