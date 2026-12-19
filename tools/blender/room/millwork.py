"""Parametric casework in front-local space, opening towards negative Y."""
from math import pi, sin, cos
from random import Random

from appliances import bar


def panel(w, x, y, z, width, height, face='inset', border=.05):
    b = w.box
    b('Inset panel', (x, y+.006, z), (width-.012, .018, height-.01), face)
    for sign in [-1, 1]:
        b('Stile', (x+sign*(width-border)/2, y, z), (border, .025, height), 'wood')
        b('Rail', (x, y, z+sign*(height-border)/2), (width-2*border, .025, border), 'wood')


def doors(w, x, y, z, width, h, count, upper=False):
    for i in range(count):
        cx = x+width*((i+.5)/count-.5)
        panel(w, cx, y, z, width/count-.004, h-.005)
        dx = (width/count/2-.038) * (1 if i % 2 == 0 else -1)
        w.pull((cx+dx, y-.011, z+(h/2-.14)*(-1 if upper else 1)), vertical=True)


def base(w, width, depth, drawers, x=0, y=0, height=.89):
    b = w.box
    b('Toe kick', (x, y+depth/2+.033, .061), (width-.025, depth-.07, .122), 'trim')
    b('Carcass', (x, y+depth/2+.016, (height+.106)/2), (width, depth-.032, height-.106), 'trim')
    b('Shallow drawer', (x, y, height-.073), (width-.005, .026, .14), 'wood')
    for s in [-1, 1] if width > .68 else [0]:
        w.pull((x+s*width*.26, y-.012, height-.073))
    h = height-.252
    if drawers:
        for i in range(2):
            z = .106+h*(i+.5)/2
            panel(w, x, y, z, width-.005, h/2-.005, border=.039)
            for s in [-1, 1]:
                w.pull((x+s*width*.26, y-.007, z+.023))
    else:
        doors(w, x, y, .106+h/2, width, h, 2)


def cornice(w, x, y, z, width, depth):
    for i, d in enumerate([.006, .014, .02, .031]):
        w.box('Crown moulding', (x, y+depth/2-d/2, z+i*.012),
              (width+2*d, depth+d, .013), 'trim' if i == 1 else 'wood')


def backsplash(w, x, width, y=.645, extra=0):
    rng = Random(21)
    b = w.box
    mid = x + extra/2
    span = width + abs(extra)
    b('Grout', (mid, y+.009, 1.16), (span, .018, .51), 'tile0')
    for row in range(8):
        start = mid-span/2
        while start < mid+span/2-.001:
            step = .071 if row % 2 and start == mid-span/2 else .142
            length = min(step, mid+span/2-start)
            if length > .003:
                b('Staggered tile', (start+length/2, y-.004, .94+.061*row),
                  (length-.002, .009, .059), f'tile{rng.randrange(5)}', .0015)
            start += length
    for s in [-1, 1]:
        px = x+s*width*.31
        b('Power outlet', (px, y-.013, 1.103), (.073, .012, .109), 'black')
        for z in [1.08, 1.126]:
            b('Socket', (px, y-.021, z), (.04, .005, .037), 'rubber')


def display_cabinet(w, width, height, depth, side, x=0, y=0, z=0):
    """A counter-standing case with a shallow drawer and divided glass door."""
    b = w.box
    b('Display case', (x, y+depth/2+.011, z+height/2), (width, depth-.022, height), 'wood')
    panel(w, x, y, z+.12, width-.005, .224)
    w.pull((x, y-.005, z+.12))
    center = z+height/2+.12
    panel(w, x, y, center, width-.005, height-.25, 'glass')
    for sign in [-1, 1]:
        b('Muntin', (x+sign*(width-.1)*.27, y-.01, center), (.012, .014, height-.345), 'wood')
    for fraction in [-.44, -.13, .2, .45]:
        b('Glazing bar', (x, y-.01, center+fraction*(height-.35)), (width-.094, .014, .012), 'wood')
    pull = (width/2-.04) * (1 if side == 'left' else -1)
    w.pull((x+pull, y-.015, z+.39), .135, True)
    cornice(w, x, y-.019, z+height, width, depth+.013)


def bank(w, width, side):
    b = w.box
    sign = -1 if side == 'left' else 1
    half = width/2
    for i in [-1, 1]:
        base(w, half, .64, i != sign, x=i*half/2)
    b('Granite top', (0, .304, .904), (width, .676, .03), 'stone', .005)
    backsplash(w, 0, width, extra=-sign*.39)
    pier = .43
    cx = sign*(width-pier)/2
    display_cabinet(w, pier, 1.325, .39, side, cx, .251, .9185)
    span, mid = width-pier, -sign*pier/2
    b('Upper case', (mid, .493, 1.758), (span, .315, .835), 'trim')
    doors(w, mid, .32, 1.758, span, .823, 3, True)
    cornice(w, mid, .309, 2.172, span, .319)
    b('Light rail', (mid, .34, 1.333), (span, .04, .045), 'wood')
    b('LED diffuser', (mid, .436, 1.335), (span-.06, .048, .012), 'light')


def bridge(w, width, height, depth, doors_count=None):
    if doors_count is None:
        doors_count = max(1, min(6, int(width/.4+.5)))
    w.box('Wall box', (0, depth/2+.01, height/2), (width, depth-.02, height), 'trim')
    doors(w, 0, 0, height/2, width, height, doors_count, True)
    cornice(w, 0, -.015, height, width, depth)


def sideboard(w, width):
    for i in [-1, 1]:
        base(w, width/2, .634, i == -1, x=i*width/4)
    w.box('Granite top', (0, .306, .905), (width+.025, .68, .033), 'stone', .006)
    bridge_z = 1.345
    w.box('Upper case', (0, .476, bridge_z+.431), (width, .34, .862), 'trim')
    doors(w, 0, .295, bridge_z+.431, width, .86, 4, True)
    cornice(w, 0, .282, bridge_z+.862, width, .356)
    backsplash(w, 0, width)


def pendant(w, drop):
    w.lathe('Canopy', (0, 0, 0), [(.055, -.019), (.061, -.01), (.061, 0)], 'black')
    w.lathe('Suspension', (0, 0, 0), [(.004, -.01-drop), (.004, -.01)], 'black')
    w.lathe('Socket cap', (0, 0, -drop), [(.034, -.02), (.031, .006), (.014, .027)], 'steel')
    w.lathe('Opal shade', (0, 0, -drop), [(.096, -.118), (.096, -.107), (.084, -.07),
            (.065, -.042), (.042, -.025), (.029, -.018)], 'light')


def island(w):
    # Local X runs along the working side. The sink faces the refrigerator.
    b = w.box
    b('Plinth', (0, .607, .064), (1.96, 1.125, .128), 'trim')
    b('Island case', (0, .61, .391), (1.988, 1.17, .571), 'wood')
    b('Back rail', (0, .87, .77), (1.988, .65, .195), 'wood')
    b('Front rail', (0, .05, .77), (1.988, .05, .195), 'wood')
    for x in [-.747, .747]:
        b('End blocking', (x, .31, .77), (.48, .47, .195), 'wood')
    doors(w, -.102, .017, .489, .964, .75, 2)
    panel(w, -.79, .017, .489, .406, .75)
    w.pull((-.635, .005, .74), vertical=True)
    b('Dishwasher', (.688, .004, .488), (.605, .047, .757), 'steel', .006)
    b('Dishwasher panel', (.688, -.022, .822), (.6, .01, .058), 'black')
    bar(w, .688, -.019, .764, .51)
    for s in [-1, 1]:
        for y in [.315, .89]:
            b('End panel', (s*.999, y, .488), (.024, .564, .738), 'inset')
            for z in [.159, .817]:
                b('End rail', (s*1.012, y, z), (.024, .564, .068), 'wood')
            for offset in [-.25, .25]:
                b('End stile', (s*1.012, y+offset, .49), (.024, .064, .62), 'wood')
    for i in range(4):
        panel(w, -.75+.5*i, 1.194, .49, .495, .746)
    # Continuous stone around an open double basin.
    for x, y, width, d in [(-.765, .606, .535, 1.324), (.679, .606, .707, 1.324),
                           (-.086, .022, .823, .156), (-.086, .894, .823, .748)]:
        b('Granite slab', (x, y, .89), (width, d, .044), 'stone', .003)
    for x in [-.292, .12]:
        b('Basin bottom', (x, .31, .69), (.406, .428, .018), 'steel', .007)
        for side in [-1, 1]:
            b('Sink rim', (x+.201*side, .31, .907), (.013, .438, .017), 'chrome', .005)
            b('Sink rim', (x, .31+.213*side, .907), (.407, .012, .017), 'chrome', .005)
            b('Basin edge', (x+.198*side, .31, .8), (.01, .428, .219), 'steel')
            b('Basin edge', (x, .31+.209*side, .8), (.398, .01, .219), 'steel')
        w.ring('Drain', (x, .365, .7), .041, .005, 'black')
    w.lathe('Mixer', (-.09, .604, .911), [(.044, 0), (.044, .014), (.023, .02), (.023, .136)], 'chrome')
    w.tube('Gooseneck', [(-.09, .604, 1.035), (-.09, .604, 1.161)] +
           [(-.09, .463+.141*cos(i*pi/24), 1.161+.141*sin(i*pi/24)) for i in range(1, 25)], .014)
    w.lathe('Sprayer', (-.09, .322, 1.16), [(.024, -.06), (.02, -.012), (.014, .009)], 'chrome')
    w.tube('Mixer lever', [(-.09, .604, .99), (-.016, .604, .99), (.023, .604, 1.065)], .01)
    b('Lowered worktop case', (1.335, .637, .375), (.627, 1.094, .727), 'wood')
    b('Maple preparation surface', (1.342, .634, .738), (.667, 1.17, .039), 'maple', .005)
    for x in [1.066, 1.599]:
        b('Return stile', (x, .082, .394), (.069, .034, .67), 'trim')


def counter(w, width, height=.915, depth=.66, end=None, extension=0):
    """A continuous run of base units, including a worktop and backsplash."""
    count = max(1, round(width / .72))
    for index in range(count):
        outside = index == (0 if end == 'left' else count-1)
        drawers = not outside if end else index % 2 == 0
        base(w, width/count, depth-.025, drawers, x=((index+.5)/count-.5)*width, height=height-.025)
    w.box('Stone worktop', (0, depth/2-.03, height-.013), (width, depth+.02, .03), 'stone', .005)
    backsplash(w, 0, width, y=depth-.015, extra=extension)
