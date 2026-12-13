"""KCX terminal cover. Geometry follows Polysom's eye, glint and four steps."""
from functools import lru_cache

from lucid_machines import __version__

_COPPER = "#ef956d"
_PAPER = "#f6e8d2"
_SIGNAL = "#80d6bd"
_LABEL = "#a4adb9"
_INK = "#14161c"


@lru_cache(maxsize=5)
def _eye(gaze):
    # Two square pixels per terminal cell. Only five frames, no render timer.
    def pixel(x, y):
        d = abs(x)
        color = _INK
        if d <= 19 and abs(abs(y) - 9.4 * (1 - (d / 19) ** 1.72)) < 1.12:
            color = _PAPER
        if ((d == 0 and y <= -11) or (-12 <= y <= -10 and d == 10 - (y + 13) // 2)
                or (-9 <= y <= -7 and d == 9 - y)):
            color = _COPPER
        if x*x / 72 + y*y / 85 <= 1:
            color = _COPPER
        if (x - gaze)**2 + (y + 1)**2 < 14:
            color = _INK
        if (x - gaze - 3)**2 + (y + 4)**2 < 2:
            color = _PAPER
        if ((y == 4 and d <= 1) or (y == 6 and abs(x-1) <= 2)
                or (y == 8 and d <= 3) or (y == 10 and abs(x+4) <= 4)):
            color = _INK
        return color

    rows = []
    for y in range(-13, 11, 2):
        row = []
        for x in range(-20, 21):
            top, bottom = pixel(x, y), pixel(x, y+1)
            style = f"{top} bg:{bottom}"
            char = " " if top == bottom else "\u2580"
            if row and row[-1][0] == style:
                row[-1] = (style, row[-1][1] + char)
            else:
                row.append((style, char))
        rows.append(row)
    return rows


def cover(width, height, folder, target, cursor):
    """Return prompt-toolkit fragments; collapse to a small strip on short screens."""
    from prompt_toolkit.utils import get_cwidth

    def fit(value, limit):
        value = "".join(c for c in value if c.isprintable())[-limit:]
        if get_cwidth(value) >= limit:
            while value and get_cwidth(value) > limit - 3:
                value = value[1:]
            value = "..." + value
        return value

    width = min(114, max(16, width - 2))
    wide = width >= 74 and height >= 22
    left = 45 if wide else 2
    size = width - left - 1
    out = []
    panel = f"bg:{_INK} "
    title = [(panel + "bold " + _PAPER, "KCX"), (panel + _COPPER, "   /   LUCID MACHINES")]
    if size >= 34:
        title.append((panel + _LABEL, "   " + __version__))
    lines = {
        1: title, 3: [(panel + _LABEL, "WORKSPACE")],
        4: [(panel + _PAPER, fit(folder, size))],
        6: [(panel + _LABEL, "MODEL")],
        7: [(panel + _SIGNAL, fit(target or "No local checkpoint", size))],
    }
    actions = ("/sessions", "/studio") if target else ("/open <folder>", "/scan")
    lines[9] = [(f"bold {_INK} bg:{_COPPER}", f" {actions[0]} "),
                (panel, "  "), (f"bold {_INK} bg:{_SIGNAL}", f" {actions[1]} ")]
    if wide:
        gaze = max(-2, min(2, round(4 * cursor / width - 2))) if cursor else 0
        for i, row in enumerate(_eye(gaze)):
            out.append((panel, "  "))
            out.extend(row)
            out.append((panel, "  "))
            right = lines.get(i, [])
            out.extend(right)
            out.append((panel, " " * (width - left - sum(get_cwidth(s) for _, s in right))))
            out.append(("", "\n"))
    else:
        for text, color in [("KCX  /  Lucid Machines", _COPPER), (folder, _PAPER),
                            (target or "No checkpoint  /open", _SIGNAL)]:
            out.append((panel + color, "  " + fit(text, size) + "\n"))
    hints = "/  commands     /model  select     /resume  continue     /exit  quit"
    if width < len(hints) + 2:
        hints = "/ commands   /exit quit" if width > 25 else "/ commands"
    out.append((_LABEL, "  " + hints + "\n\n"))
    return out
