"""Single-photo input must be opt-in. These tests need no private photographs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image, ImageDraw

from labguardian.files import read_json, sha256
from labguardian.geometry import BoardImages, to_display
from labguardian.initial_contacts import merge_contacts
from labguardian.physical import BANDS, PROFILE, node_map, prepare, register, validate_grid
from labguardian.tool_loop import execute_tool_loop
from experiments.physical_rc.prepare import CONFIG


def synthetic_grid():
    image = Image.new('RGB', (1320, 480), 'white')
    draw = ImageDraw.Draw(image)
    bands = []
    for rows, y in zip(BANDS, [40, 120, 260, 420]):
        anchors = []
        for k, row in enumerate(rows):
            main = len(row) == 1
            for i in range(63 if main else 50):
                x = 40 + 20 * i if main else 80 + 20 * (i + i // 5)
                cy = y + 20*k
                draw.rectangle((x-3, cy-3, x+3, cy+3), fill='black')
                if k in (0, len(rows)-1) and i in ((0,31,62) if main else (0,24,49)):
                    anchors.append([x,cy])
        bands.append(anchors)
    return image, bands


class PhysicalPhotoTests(TestCase):
    def test_board_schema(self):
        nodes = node_map()
        self.assertEqual((len(nodes), len(set(nodes.values()))), (830,134))
        self.assertEqual(nodes['a0'], nodes['e0'])
        self.assertNotEqual(nodes['e0'], nodes['f0'])
        self.assertEqual(nodes['bot+13'], 'TRACK_RP_SEG1')
        self.assertNotEqual(nodes['bot+24'], nodes['bot+25'])
        self.assertNotEqual(nodes['bot-13'], nodes['bot+13'])

    def test_registration_and_opt_in(self):
        image, bands = synthetic_grid()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'label.jpg'
            image.save(source, quality=98)
            public = root / 'public'
            spec = dict(sha256=sha256(source), bands=bands)
            prepare(source, spec, public)
            with self.assertRaises(ValueError):
                BoardImages(public, root / 'invalid')
            with self.assertRaises(ValueError):
                execute_tool_loop(public, root / 'active', None, dict(read_json(CONFIG), mode='active'))
            board = BoardImages(public, root / 'display', input_profile=PROFILE)
            self.assertEqual(list(board.views), ['v01'])
            frame = board.originals()[0].frame
            self.assertEqual(board.locate(frame, to_display(frame, [40,120]))['hole'], 'a0')
            with self.assertRaises(ValueError):
                validate_grid(board.holes[:-1], *image.size)
            with (public / 'obs_01_raw.png').open('ab') as f:
                f.write(b'bad')
            with self.assertRaises(ValueError):
                BoardImages(public, root / 'corrupt', input_profile=PROFILE)

    def test_no_supported_grid(self):
        image, bands = synthetic_grid()
        with self.assertRaises(ValueError):
            register(Image.new('RGB', image.size, 'white'), bands)

    def test_floating_requires_explicit_support(self):
        opening = {'scene':{'instances':[{'id':'R1','pins':[{'label':'p1'},{'label':'p2'}]}]}}
        reply = {'contacts':{'R1':{'p1':'open','p2':'unknown'}}}
        self.assertTrue(merge_contacts(opening, reply, node_map())[1])
        result, errors, _ = merge_contacts(opening, reply, node_map(), allow_open=True)
        self.assertFalse(errors)
        pins = result['scene']['instances'][0]['pins']
        self.assertEqual([pin['connection_state'] for pin in pins], ['open','unknown'])
