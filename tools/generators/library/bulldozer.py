"""Tracked loader with a cab, lift frame and toothed bucket. Lengths are in toy brick studs."""
from math import cos, pi, radians, sin

import numpy as np

from shapes import Model, band, beam, box, hoop, plate, rod

YELLOW, BLACK, GREY, RED = (.90, .68, .06), (.07, .07, .08), (.58, .58, .57), (.75, .08, .06)

PARAMETERS = {
    'wheel_base': (10.5, 8., 13.), 'track_radius': (2.6, 1.9, 3.2), 'track_sag': (.4, -.5, 1.5),
    'track_width': (2.8, 1.6, 4.), 'track_center': (4.8, 3.6, 6.2), 'belt': (.5, .3, .8),
    'body_rear': (-7.3, -9.5, -5.), 'body_half': (3.6, 2.8, 4.8), 'deck': (6.2, 4.8, 8.), 'beam_z': (2.7, 1.6, 4.),
    'box_rear': (-5.5, -8., -2.5), 'box_length': (4., 2., 8.), 'box_half': (4.8, 4., 6.), 'box_top': (7.4, 5.5, 8.8),
    'hood_front': (8.5, 5., 11.), 'hood_half': (2., 1.2, 3.2), 'hood_top': (8.2, 6.5, 9.8),
    'roof': (13.4, 11., 15.5), 'roof_rear': (-7.6, -9.5, -5.), 'roof_length': (6.5, 4., 8.5), 'roof_half': (2.8, 2., 4.2),
    'rear_foot': (-7., -9., -4.5), 'front_foot': (-.5, -3., 3.), 'rear_half': (2.4, 1.5, 4.), 'front_half': (2.6, 1.5, 4.),
    'pillar_depth': (1.1, .6, 1.8), 'beacon': (1.1, .4, 2.), 'beacon_x': (-4.4, -6.5, -1.5),
    'arm_top_x': (4.5, 1.5, 7.), 'arm_top': (10., 8., 12.), 'arm_foot_x': (9.8, 7., 12.), 'arm_foot': (2.5, .5, 4.5),
    'arm_half': (3.6, 2.6, 5.), 'arm_depth': (1.2, .6, 2.),
    'pipe_x': (1.3, -1., 3.5), 'pipe_y': (0., -2., 2.), 'pipe_top': (10.6, 9., 12.),
    'hoop_radius': (1.8, 1.3, 2.6), 'hoop_y': (2.6, 1.8, 4.), 'hoop_z': (4.7, 3., 6.), 'hoop_gap': (1., .3, 2.),
    'ram_gap': (1., .3, 2.), 'cab_ram_low': (9., 7., 11.), 'cab_ram_high': (11.6, 9.5, 13.),
    'lift_ram_x': (-1.5, -5., 2.), 'lift_ram_z': (7.2, 5., 9.), 'lift_ram_end': (.45, .15, .8),
    'bucket_x': (11., 8.5, 13.5), 'bucket_z': (.6, 0., 2.5), 'bucket_half': (5.6, 4.5, 7.),
    'bevel': (1.6, .4, 3.), 'bevel_angle': (115., 80., 160.),
    'bucket_back': (4.8, 3., 7.), 'bucket_back_angle': (60., 35., 90.),
    'bucket_floor': (4.8, 3., 6.5), 'bucket_floor_angle': (-8., -35., 15.), 'tooth': (1.8, .8, 3.),
}


def outline(p, inset):
    """Belt around two equal wheels, sagging between them along its upper run."""
    half, r = p['wheel_base'] / 2, p['track_radius']
    arc = np.linspace(-pi / 2, pi / 2, 12)
    front = [(half + (r - inset) * cos(t), r + (r - inset) * sin(t)) for t in arc]
    upper = [(half * (1 - 2 * s), 2 * r - inset - p['track_sag'] * sin(pi * s)) for s in np.linspace(.1, .9, 9)]
    return front + upper + [(-half - (r - inset) * cos(t), r + (r - inset) * sin(t)) for t in arc[::-1]]


def toward(point, degrees, length):
    return point + length * np.array([cos(radians(degrees)), sin(radians(degrees))])


def bucket(p, model):
    """Side profile: lip, floor, lower bevel and back. Returns the middle of the back."""
    half, thick = p['bucket_half'], .35
    heel = np.array([p['bucket_x'], p['bucket_z']])
    lip = toward(heel, p['bucket_floor_angle'], p['bucket_floor'])
    knee = toward(heel, p['bevel_angle'], p['bevel'])
    top = toward(knee, p['bucket_back_angle'], p['bucket_back'])
    middle = (heel + lip + knee + top) / 4

    def sheet(a, b):
        normal = np.array([a[1] - b[1], b[0] - a[0]])
        normal *= np.sign(normal @ (middle - a)) * thick / np.linalg.norm(normal)
        return plate([a, b, b + normal, a + normal], -half, half)

    model.add('Bucket', YELLOW, sheet(heel, lip), sheet(heel, knee), sheet(knee, top),
              *(plate([heel, lip, top, knee], *sorted((s * half, s * (half - .5)))) for s in (-1, 1)))
    root, tip = toward(lip, p['bucket_floor_angle'], -.6), toward(lip, p['bucket_floor_angle'], p['tooth'])
    model.add('Bucket teeth', YELLOW, *(
        plate([root + [0, .1], tip + [0, .1], tip + [0, .5], root + [0, .5]], y * half - .5, y * half + .5)
        for y in (-.89, -.55, -.25, .25, .55, .89)))
    return knee, (knee + top) / 2 - [.3, 0]


def build(p):
    m = Model()
    sides = (('left', 1), ('right', -1))
    half, r = p['wheel_base'] / 2, p['track_radius']
    inner, body, deck = p['track_center'] - p['track_width'] / 2, p['body_half'], p['deck']

    def mirrored(x0, x1, y0, y1, z0, z1):
        return [box((x0, min(s * y0, s * y1), z0), (x1, max(s * y0, s * y1), z1)) for _, s in sides]

    for name, s in sides:
        y, w = s * p['track_center'], p['track_width'] / 2
        m.add(f'Track {name}', BLACK, band(outline(p, 0), outline(p, p['belt']), y - w, y + w))
        m.add(f'Wheels {name}', GREY, *(
            rod((x, y - w * .8, r), (x, y + w * .8, r), r - p['belt'], sides=20) for x in (-half, half)))
        m.add(f'Track beam {name}', YELLOW, box((-half, y - w * .6, p['beam_z'] - .5), (half, y + w * .6, p['beam_z'] + .5)))

    nose = p['hood_front']
    m.add('Chassis', YELLOW,
          box((p['body_rear'], -body, r), (p['front_foot'] + .5, body, deck)),
          box((p['front_foot'], -p['hood_half'], r), (nose - 1, p['hood_half'], deck)),
          box((-half, -inner, r * .7), (half, inner, r * 1.3)))
    m.add('Side boxes', YELLOW, *mirrored(
        p['box_rear'], p['box_rear'] + p['box_length'], body, p['box_half'], deck - 1.2, p['box_top']))
    m.add('Hood', YELLOW, box((p['front_foot'], -p['hood_half'], deck), (nose, p['hood_half'], p['hood_top'])))
    m.add('Grille', BLACK, box((nose - 1, -p['hood_half'] * .7, r * 1.6), (nose - .2, p['hood_half'] * .7, deck)))
    m.add('Headlights', GREY, *mirrored(nose - .8, nose, p['hood_half'], p['hood_half'] + .6, deck, p['hood_top'] - .4))

    roof, rear, front = p['roof'], p['roof_rear'], p['roof_rear'] + p['roof_length']
    d = p['pillar_depth']
    m.add('Cab roof', YELLOW, box((rear, -p['roof_half'], roof - .9), (front, p['roof_half'], roof)))
    for name, foot, top, wide in (('Rear', p['rear_foot'], rear + d / 2, p['rear_half']),
                                  ('Front', p['front_foot'], front - d / 2, p['front_half'])):
        m.add(f'{name} pillars', YELLOW, *(
            beam((foot, s * wide, deck - .3), (top, s * wide, roof - .3), 1., d) for _, s in sides))
    m.add('Beacon', RED, rod((p['beacon_x'], 0, roof), (p['beacon_x'], 0, roof + p['beacon']), .5))
    m.add('Exhaust', BLACK, rod((p['pipe_x'], p['pipe_y'], deck), (p['pipe_x'], p['pipe_y'], p['pipe_top']), .35))

    arm = p['arm_half']
    top, foot = np.array([p['arm_top_x'], p['arm_top']]), np.array([p['arm_foot_x'], p['arm_foot']])
    knee, back = bucket(p, m)
    m.add('Lift frame', YELLOW,
          *(beam((a[0], s * arm, a[1]), (b[0], s * arm, b[1]), 1., p['arm_depth'])
            for _, s in sides for a, b in ((top, foot), (foot, knee))),
          box((top[0] - .5, -arm - .5, top[1] - .6), (top[0] + .5, arm + .5, top[1] + .5)))

    for name, s in sides:
        bars, joints = [], []
        y = s * (p['front_half'] + p['ram_gap'])
        end = top + (foot - top) * p['lift_ram_end']
        for a, b in (((p['rear_foot'] + .3, y, p['cab_ram_low']), (front - .2, y, p['cab_ram_high'])),
                     ((p['lift_ram_x'], s * (arm + p['ram_gap']), p['lift_ram_z']), (end[0], s * (arm + p['ram_gap']), end[1]))):
            step = np.subtract(b, a) * .18
            bars.append(rod(a, b, .3))
            joints += [rod(a, a + step, .55), rod(b, b - step, .55)]
        m.add(f'Rams {name}', BLACK, *bars)
        m.add(f'Ram joints {name}', GREY, *joints)

    m.add('Bucket linkage', GREY,
          rod((nose + .4, -arm, deck - 1.2), (nose + .4, arm, deck - 1.2), .45),
          *(rod((nose, s * 1.6, deck - 1), (back[0], s * 1.6, back[1]), .35) for _, s in sides))
    x = p['body_rear'] - p['hoop_gap']
    m.add('Rear hoops', GREY, *(
        solid for y in (p['hoop_y'], -p['hoop_y']) for solid in (
            hoop((x, y, p['hoop_z']), (1, 0, 0), p['hoop_radius'], .24),
            rod((x - .3, y, p['hoop_z']), (p['body_rear'] + .2, y, p['hoop_z']), .35),
            beam((x, y - p['hoop_radius'], p['hoop_z']), (x, y + p['hoop_radius'], p['hoop_z']), .3, .5))))
    return m
