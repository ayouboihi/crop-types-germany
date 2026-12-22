CLASSES = ["winter wheat", "winter barley", "rye and triticale", "rapeseed", "maize", "sugar beet", "potatoes", "spring cereals", "legumes", "grass and clover", "other crops"]
_C = {0: (115, 114, 112), 1: (131,), 2: (121, 156), 3: (311,), 4: (411, 171), 5: (603,), 6: (601, 602), 7: (116, 122, 132, 143),
      8: (210, 211, 213, 220, 230, 240), 9: (422, 423, 424, 433, 434, 451, 452, 453, 454, 459)}
CODE = {c: k for k, v in _C.items() for c in v}
_skip = set(range(1, 100)) | {480, 492, 573, 592, 560, 583, 591, 995, 918, 983, 838, 825}   # strips, fallow, heath, orchards, forest: not crops of the year


def cls(code):
    return CODE.get(code, -1 if code in _skip or code >= 800 or code == 0 else 10)
