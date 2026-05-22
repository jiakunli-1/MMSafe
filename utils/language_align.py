
AYA_CODE_TO_LANG = {
    "arb": "Arabic",
    "ary": "Arabic",
    "ars": "Arabic",
    "acq": "Arabic",
    "arz": "Arabic",
    "apc": "Arabic",

    "deu": "German",
    "eng": "English",
    "spa": "Spanish",
    "fra": "French",
    "hin": "Hindi",
    "ita": "Italian",
    "jpn": "Japanese",
    "kor": "Korean",
    "nld": "Dutch",
    "tha": "Thai",
    "zho": "Chinese",
}


def get_aya_language(lang_code):
    if lang_code is None:
        return None
    return AYA_CODE_TO_LANG.get(str(lang_code).lower())


QWEN3_SHARED_LAYERS = [19]

QWEN3_LANG_LAYERS = {
    "Arabic": [27,17],
    "Czech": [28, 14],
    "German": [14, 24],
    "English": [14, 13],
    "Spanish": [14, 17],
    "French": [26, 14],
    "Hindi": [17, 24],
    "Italian": [13, 20],
    "Japanese": [24, 21],
    "Korean": [29, 27],
    "Dutch": [13,24],
    "Thai": [22, 5],
    "Chinese": [15, 22],
    "Portuguese": [29, 17],
    # "Serbian": [10, 13],
    "Russian": [28, 29],
    "Polish": [24, 17],
    "Swedish": [24, 29]
}
# =========================
# Shared layers（跨语言稳定）
# =========================
LLAMA_SHARED_LAYERS = [9]

# =========================
# Language-specific layers
# =========================
LLAMA_LANG_LAYERS = {
    "Arabic": [10,0],
    "Czech": [13, 2],
    "German": [29, 23],
    "English": [10, 14],
    "Spanish": [13, 11],
    "French": [28, 11],
    "Hindi": [0, 2],
    "Italian": [2, 3],
    "Japanese": [10, 0],
    "Korean": [10, 0],
    "Dutch": [13,10],
    "Thai": [13, 10],
    "Chinese": [10, 0],
    "Portuguese": [13, 11],
    # "Serbian": [10, 13],
    "Russian": [10, 13],
    "Polish": [2, 10],
    "Swedish": [2, 1]
}



LLAMA3_1_SHARED_LAYERS = [8]
LLAMA3_1_LANG_LAYERS = {
    "Arabic": [10, 2],
    "Czech": [28, 2],
    "German": [4, 19],
    "English": [2, 15],
    "Spanish": [15, 10],
    "French": [15, 10],
    "Hindi": [20, 2],
    "Italian": [15, 2],
    "Japanese": [12, 14],
    "Korean": [12, 14],
    "Dutch": [18, 19],
    "Thai": [10, 9],
    "Chinese": [10, 15],
    "Portuguese": [15, 10],
    # "Serbian": [12, 10],
    "Russian": [20, 2],
    "Polish": [2, 15],
    "Swedish": [2, 4]
}