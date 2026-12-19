"""Catalog components. Origin is centered on the front at the lowest elevation."""
from math import cos, pi, sin


def clock(w, y, z, x=0):
    w.box('Clock recess', (x, y, z), (.089, .004, .028), 'glass')
    for i, segments in enumerate(['bc', 'abdeg', 'abcdg', 'abcdef']):
        for segment in segments:
            dx, dz, horizontal = {
                'a': (0, 1, True), 'b': (1, .5, False), 'c': (1, -.5, False),
                'd': (0, -1, True), 'e': (-1, -.5, False), 'f': (-1, .5, False),
                'g': (0, 0, True),
            }[segment]
            w.box('Clock segment', (x+(i-1.5)*.014+dx*.004, y-.0025, z+dz*.008),
                  (.007 if horizontal else .0012, .0008, .0012 if horizontal else .007), 'led', 0)
    for dz in [-.003, .003]:
        w.box('Separator', (x, y-.0025, z+dz), (.0015, .001, .0015), 'led', 0)


def bar(w, x, y, z, length, radius=.013):
    for sign in [-1, 1]:
        w.box('Standoff', (x+sign*length*.45, y-.023, z), (.025, .049, radius*1.6), 'steel', .006)
    w.tube('Bar handle', [(x-length/2, y-.046, z), (x+length/2, y-.046, z)], radius, 'steel')


def range_cooker(w):
    b = w.box
    b('Chassis', (0, .35, .45), (.747, .605, .876), 'black', .009)
    b('Plinth', (0, .085, .027), (.715, .105, .052), 'rubber')
    b('Warming drawer', (0, .019, .108), (.751, .065, .166), 'steel', .007)
    b('Recessed grip', (0, -.014, .172), (.65, .006, .018), 'ring')
    b('Door gasket', (0, .027, .473), (.75, .064, .55), 'rubber', .008)
    b('Black enamel surround', (0, -.008, .472), (.681, .016, .535), 'black', .008)
    b('Insulated oven window', (0, -.017, .487), (.556, .009, .333), 'glass', .004)
    for i in range(10):
        b('Glass frit', (0, -.022, .338+i*.003), (.554, .001, .001), 'black', 0)
    for s in [-1, 1]:
        b('Door stile', (s*.351, -.006, .471), (.048, .032, .541), 'steel', .005)
    bar(w, 0, -.019, .716, .657, .017)
    b('Trim above vent', (0, 0, .764), (.751, .068, .013), 'steel')
    for i in range(15):
        b('Cooling vent', ((i-7)*.043, -.029, .782), (.036, .006, .01), 'rubber')
    b('Control bezel', (0, .031, .844), (.76, .12, .122), 'steel', .008)
    b('Control panel', (0, -.029, .844), (.671, .01, .096), 'black', .004)
    clock(w, -.035, .845, -.019)
    for x in [-.276, -.195, .137, .209, .281]:
        w.lathe('Knob', (x, -.035, .845),
                [(.033, 0), (.033, .006), (.029, .008), (.028, .028), (.024, .031)], 'chrome', True)
        w.lathe('Dial', (x, -.066, .845), [(.023, 0), (.023, .003)], 'black', True)
        b('Index', (x, -.07, .86), (.002, .002, .013), 'white', .0005)
        for i in range(-5, 6):
            a = i*.48
            b('Gradation', (x+.037*sin(a), -.035, .845+.037*cos(a)), (.0017, .001, .0017), 'ring', 0)
    b('Brushed rim', (0, .308, .903), (.762, .658, .019), 'steel', .006)
    b('Ceramic cooktop', (0, .325, .912), (.733, .589, .006), 'black')
    for x, y, r in [(-.182, .18, .133), (.176, .18, .11), (-.183, .459, .092),
                    (.178, .459, .119), (0, .497, .048)]:
        w.ring('Radiant element', (x, y, .915), r, .0012)
        if r > .11:
            w.ring('Inner zone', (x, y, .915), .075, .001)
    b('Backguard', (0, .635, .922), (.754, .031, .037), 'steel', .005)


def microwave(w):
    b = w.box
    b('Vent housing', (0, .218, .195), (.746, .345, .377), 'black', .007)
    b('Stainless surround', (0, .025, .196), (.748, .056, .389), 'steel', .008)
    b('Door reveal', (-.048, -.005, .192), (.638, .012, .36), 'rubber')
    b('Door', (-.05, -.014, .193), (.629, .016, .356), 'steel', .006)
    b('Ceramic border', (-.05, -.024, .18), (.607, .01, .253), 'black', .005)
    b('Mesh-backed window', (-.073, -.03, .18), (.491, .006, .19), 'glass')
    b('Touch controls', (.32, -.008, .18), (.083, .013, .26), 'black')
    for row in range(5):
        for col in range(3):
            b('Keypad', (.32+.021*(col-1), -.015, .116+.022*row), (.016, .002, .012), 'ring', .0007)
    for dz in [.064, .296]:
        b('Handle mount', (.22, -.04, dz), (.033, .043, .03), 'steel', .006)
    w.tube('Door pull', [(.22, -.055-.022*sin(i*pi/20), .062+.238*i/20) for i in range(21)], .013, 'black')
    b('Display', (.32, -.016, .264), (.07, .004, .031), 'glass')
    for i in range(11):
        b('Intake slot', (0, .21+i*.01, .005), (.51, .005, .004), 'ring', 0)
    for s in [-1, 1]:
        b('Task lamp', (s*.242, .1, .004), (.12, .052, .006), 'light')


def refrigerator(w):
    b = w.box
    b('Insulated enclosure', (0, .387, .89), (.895, .65, 1.736), 'ring', .017)
    b('Toe grille', (0, .058, .047), (.862, .068, .076), 'rubber', .004)
    b('Freezer drawer', (0, .031, .311), (.892, .097, .491), 'steel', .012)
    bar(w, 0, -.016, .493, .788, .018)
    for s in [-1, 1]:
        x = .225*s
        b('Upper hinge', (x*1.62, .08, 1.76), (.104, .168, .03), 'ring', .005)
        b('Refrigerator door', (x, .03, 1.162), (.442, .098, 1.188), 'steel', .013)
        for z in [.74, 1.604]:
            b('Handle foot', (.061*s, -.036, z), (.035, .052, .045), 'chrome', .01)
        w.tube('Curved pull', [(.061*s, -.053-.051*sin(i*pi/28), .73+.884*i/28)
                               for i in range(29)], .019, 'steel')
    b('Maker plate', (.356, -.02, 1.618), (.083, .004, .022), 'chrome')
