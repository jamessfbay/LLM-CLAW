import hashlib
import unittest

from tools.decision_receipt import verify


class Checks(unittest.TestCase):
    def test_pinned(self):
        body = b'{"production_authorized":false,"x":2}'
        pin = hashlib.sha256(body).hexdigest()
        raw = b'{"receipt":"' + pin.encode() + b'","body":' + body + b'}'
        self.assertEqual(verify(raw, pin)["x"], 2)
        for broken in (raw.replace(b'2}', b'3}'), raw.replace(b'2}', b'1,"x":2}'),
                       raw.replace(b'2}', b'1e999}'), raw + b'{}', b'\xff', b'[]'):
            with self.assertRaises(ValueError):
                verify(broken, pin)
        with self.assertRaises(ValueError):
            verify(raw, "0" * 64)

    def test_cannot_self_authorize(self):
        body = b'{"production_authorized":true}'
        pin = hashlib.sha256(body).hexdigest()
        with self.assertRaises(ValueError):
            verify(b'{"receipt":"' + pin.encode() + b'","body":' + body + b'}', pin)
