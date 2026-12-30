# 放到文件顶部（在 @hydra.main 之前注册）
import re
from omegaconf import OmegaConf

def _expand_braces(pattern: str):
    """Expand brace patterns like "{,a,b} x {,y}" -> list of concrete strings."""
    patt = re.compile(r'\{([^}]*)\}')
    res = [pattern]
    while True:
        new_res = []
        changed = False
        for s in res:
            m = patt.search(s)
            if not m:
                new_res.append(s)
            else:
                changed = True
                opts = m.group(1).split(',')
                for o in opts:
                    new_res.append(s[:m.start()] + o + s[m.end():])
        res = new_res
        if not changed:
            break
    # clean extra spaces introduced by empty options
    return [" ".join(s.split()) for s in res]

# resolver accepts either (pattern,) or (root, pattern)
OmegaConf.register_new_resolver("combinations", lambda *args: _expand_braces(args[-1]))

