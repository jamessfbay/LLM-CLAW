import hashlib
import json
import unittest

from tools.outcome_receipt import verify


def outcome(**changes):
    return {
        "case": "one", "source": "ab" * 32, "observed_at": 10, "settled_at": 12,
        "production_authorized": False, "extra": [{"score": 1}],
        **changes,
    }


def envelope(body):
    data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    pin = hashlib.sha256(data).hexdigest()
    return json.dumps({"body": body, "receipt": pin}).encode(), pin


class OutcomeReceiptTests(unittest.TestCase):
    def test_returns_complete_body_from_pinned_bytes(self):
        body = outcome(settled_at=10, label="caf\u00e9")
        raw, pin = envelope(body)
        result = verify(raw, pin)
        self.assertEqual(result, body)
        result["extra"][0]["score"] = 2
        self.assertEqual(verify(raw, pin), body)

    def test_cannot_rewrite_or_repin_outcome(self):
        raw, pin = envelope(outcome())
        for changes in ({"source": "b" * 64}, {"settled_at": 11}, {"extra": [{"score": 0}]}):
            changed, new_pin = envelope(outcome(**changes))
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    verify(changed, pin)
                with self.assertRaises(ValueError):
                    verify(changed.replace(new_pin.encode(), pin.encode()), pin)
        with self.assertRaises(ValueError):
            verify(raw.replace(pin.encode(), b"0" * 64), pin)

    def test_invalid_json_or_envelope(self):
        raw, pin = envelope(outcome())
        for bad in (
            raw.replace(b'"body":', b'"body": {}, "body":'),
            raw.replace(b'"case":', b'"case": "two", "case":'),
            raw.replace(b'"score":', br'"sc\u006fre": 0, "score":'),
            raw.replace(b'"score": 1', b'"score": NaN'),
            raw.replace(b'"score": 1', b'"score": 1e999'),
            raw[:-1] + b', "unsigned": true}', raw + b'{}', b'\xff', b'[]', raw.decode(),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(bad, pin)

    def test_even_correctly_pinned_bodies_must_be_valid(self):
        invalid = {
            "case": ("", " ", " one", "\ud800", None, 1),
            "extra": ({"": 1}, [{" ": 1}], {"\ud800": 1}),
            "source": ("a" * 63, "a" * 65, "g" * 64, None, []),
            "observed_at": (True, 0, -1, 10.0, "10", 13),
            "settled_at": (False, 0, -1, 12.0, "12", 9),
            "production_authorized": (True, 0, "false", None),
        }
        for key, values in invalid.items():
            body = outcome()
            if key != "extra":
                del body[key]
                with self.subTest(missing=key), self.assertRaises(ValueError):
                    verify(*envelope(body))
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    verify(*envelope(outcome(**{key: value})))
