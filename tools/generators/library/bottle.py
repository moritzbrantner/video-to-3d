"""Upright bottle or jar with a shoulder and a screw cap. The body half-width is one unit."""
from shapes import Model, lathe

PARAMETERS = {
    'depth': (1., .5, 1.), 'body': (2.2, .8, 6.), 'shoulder': (.15, .02, 1.5), 'neck': (.9, .2, 1.),
    'cap': (.95, .25, 1.15), 'cap_height': (.9, .2, 2.),
}


def build(p):
    m = Model()

    def turned(profile):
        vertices, faces = lathe(profile)
        return vertices * [1, p['depth'], 1], faces

    top = p['body'] + p['shoulder']
    m.add('Bottle', (.80, .80, .84), turned([(.92, 0), (1, .08), (1, p['body']), (p['neck'], top), (p['neck'], top + .1)]))
    m.add('Cap', (.85, .22, .15), turned([(p['cap'], top), (p['cap'], top + p['cap_height'])]))
    return m
