"""Interior surfaces and framed openings for an open architectural section."""
from random import Random


def panel(w, width, height, depth):
    w.box('Panel', (0, depth/2, height/2), (width, depth, height), 'white')


def floor(w, width, length, plank=.092):
    rng = Random(13)
    x = -width/2
    w.box('Underlay', (0, 0, -.04), (width, length, .044), 'trim')
    while x < width/2-.002:
        span = min(plank, width/2-x)
        y = -length/2
        while y < length/2-.002:
            size = min(rng.uniform(.36, 1.45) if y == -length/2 else rng.uniform(1.05, 2.15), length/2-y)
            w.box('Oak plank', (x+span/2, y+size/2, -.01), (span-.0006, size-.0006, .02),
                  f'board{rng.randrange(6)}', .0007)
            y += size
        x += span


def wall(w, width, height, opening=None, trim_scale=1., patch=None, jamb=None):
    b = w.box

    def section(x, z, length, rise):
        if length > .001 and rise > .001:
            depth = .116 * trim_scale
            b('Painted wall', (x, depth/2, z+rise/2), (length, depth, rise), 'wall', 0)
            if z == 0:
                s = trim_scale
                b('Skirting', (x, -.009*s, .052*s), (length, .019*s, .104*s), 'white')
                b('Cap', (x, -.009*s, .104*s), (length, .02*s, .014*s), 'white', .004*s)

    if patch:
        from sampled import sampled
        face = sampled(w, patch['vertices'], patch['faces'], patch['colors'], atlas=patch['atlas'])
        face.name = 'Exposed wall surface'
        face['geometry_origin'] = patch['origin']
        face['component'] = 'wall_patch'
        face['held_frame'] = patch['held_frame']
        face['visible_fraction'] = patch['covered'] / patch['total']
    if not opening:
        section(0, 0, width, height)
        return
    cx, span, low, high = opening
    left, right = cx-span/2, cx+span/2
    if not (-width/2 <= left < right <= width/2 and 0 <= low < high <= height):
        raise ValueError('Opening extends outside its wall')
    section((left-width/2)/2, 0, left+width/2, height)
    section((right+width/2)/2, 0, width/2-right, height)
    section(cx, 0, span, low)
    section(cx, high, span, height-high)
    if jamb:
        for side in (-1, 1):
            b('Jamb', (cx+side*(span+jamb)/2, -jamb/4, high/2), (jamb, jamb/2, high), 'wood')
        b('Header', (cx, -jamb/4, high+jamb/2), (span+2*jamb, jamb/2, jamb), 'wood')


def casing(w, span, low, high, window=False):
    b = w.box
    color = 'white' if window else 'wood'
    for s in [-1, 1]:
        b('Jamb', (s*(span/2+.033), -.012, (low+high)/2), (.075, .031, high-low), color)
        b('Reveal', (s*(span/2-.013), .057, (low+high)/2), (.026, .126, high-low), color)
    b('Header', (0, -.012, high+.037), (span+.14, .033, .075), color)
    if window:
        b('Sill', (0, .018, low-.035), (span+.14, .177, .071), color, .006)
        b('Glazing • outdoor light only', (0, .112, (low+high)/2), (span, .012, high-low), 'sky')
        if span > 1.5:
            for x in [-span/6, span/6]:
                b('Mullion', (x, .056, (low+high)/2), (.045, .066, high-low), 'white')
            b('Sash', (-span/3, .056, (low+high)/2), (span/3, .056, .038), 'white')
        for i in range(10):
            b('Timber blind', (0, .037, high-.014*i), (span-.047, .042, .012), 'trim').rotation_euler.x = .55


def slab(w, size, finish):
    w.box('Lintel', (0, 0, 0), size, finish, 0 if finish == 'ceiling' else .005)


def downlight(w):
    w.lathe('Flush bezel', (0, 0, 0), [(.062, -.011), (.074, -.007), (.074, 0)], 'white')
    w.lathe('Diffuser', (0, 0, 0), [(.058, -.012), (.058, -.009)], 'light')
