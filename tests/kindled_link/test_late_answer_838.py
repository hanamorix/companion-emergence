"""#838 B113: a link whose database was put back while an opening of ours was on its way. Real ticks, a relay in memory."""
from collections import defaultdict
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from secrets import token_bytes
from unittest.mock import Mock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from brain.kindled_link import protocol, session
from brain.kindled_link.gate import GateDecision
from brain.kindled_link.identity import KindledIdentity
from brain.kindled_link.store import KindledLinkStore
from brain.kindled_link.tick import run_kindled_link_tick


class _Side:
    """One kindled. Every look at the time is ten minutes after the last one, of any side."""

    time, boxes = datetime(2026, 12, 1, tzinfo=UTC), defaultdict(list)

    def __init__(self, folder, name):
        self.folder, self.name, self.sent = folder / name, name, []
        self.key, self.db = KindledIdentity(Ed25519PrivateKey.generate()), KindledLinkStore(":memory:")
        self.id, self.box = self.key.key_id, self.db.get_or_create_local_mailbox()

    def now(self):
        _Side.time += timedelta(minutes=10)
        return _Side.time

    def knows(self, other, state="paired", box=None):
        self.db.upsert_peer(peer_id=other.id, identity_pub_hex=other.key.public_bytes.hex(), fingerprint=other.id,
                            consent_state=state, relay_url="r", relay_mailbox=box or other.box, now=self.now())  # fmt: skip

    def push(self, envelope):
        self.sent.append(envelope)
        self.boxes[envelope["relay_mailbox"]].append(envelope)

    def tick(self, *served):
        items = [{"id": "1", "envelope": e} for e in [*served, *self.boxes.pop(self.box, [])]]
        run_kindled_link_tick(
            self.folder, store=self.db, identity=self.key, relay_client=Mock(push=self.push, fetch=lambda: items),
            provider=Mock(complete=lambda prompt: "hello"), config=Mock(kindled_link_enabled=True), now=self.now(),
            throttle=Mock(should_yield=lambda: False, background_slot=lambda: nullcontext(True)),
            gate=Mock(review=lambda *a, **k: GateDecision(action="send")))  # fmt: skip

    def rows(self, sql):
        return [tuple(row) for row in self.db._conn.execute(sql)]

    def links(self):
        return self.rows("SELECT session_id, state FROM sessions") + self.rows("SELECT session_id FROM session_keys")

    def read(self):
        return len(self.rows("SELECT 1 FROM transcript WHERE direction = 'inbound'"))

    def signed(self, to, session_id, nonce=None, point=None, days_ago=0, **fields):
        """A message, or with ``nonce`` an opening."""
        envelope = protocol.build_session_open(
            sender=self.key, recipient_key_id=to.id, relay_mailbox="", session_id=session_id, sender_mailbox=self.box,
            ephemeral_pub=point or protocol.generate_ephemeral().public_key().public_bytes_raw(), ttl=timedelta(days=7),
            bootstrap_nonce=nonce or b"", now=self.now() - timedelta(days=days_ago)) | fields  # fmt: skip
        if nonce is None:
            del envelope["session_open"]
        return envelope | {"signature": protocol.sign_envelope(envelope, self.key)}


@pytest.fixture
def sides(tmp_path):
    a, b, c = (_Side(tmp_path, name) for name in "abc")
    a.knows(b)
    b.knows(a)
    yield a, b, c
    for side in (a, b, c):
        side.db.close()


@pytest.mark.parametrize("case", ["late answer", "peer on 0.0.42", "both repaired", "opening of an older version"])
def test_both_sides_read_each_other_again_after_a_repair(sides, monkeypatch, case):
    a, b, _ = sides
    if random := {"peer on 0.0.42": b, "opening of an older version": a}.get(case):
        made = session._opening_nonce
        monkeypatch.setattr(session, "_opening_nonce", lambda key, i: token_bytes(16) if key is random.key else made(key, i))
    for side in (a, b) * 3:
        side.tick()
    a.db.end_session(b.id, a.db.get_active_session(b.id)["session_id"], now=a.now(), cooldown_until=a.now())
    a.tick()
    old = a.sent[-1]["session_id"]
    for one, other in [(a, b), (b, a)][: 2 if case == "both repaired" else 1]:
        one.db.hold_links(one.now())
        one.db.set_consent(other.id, "paired", one.now())
        other.tick()
    for side in (a, b) * 3:
        side.tick()
    before = a.read(), b.read()
    for side in (a, b) * 2:
        side.tick()
    assert a.read() >= before[0] + 2 and b.read() >= before[1] + 2
    assert (a.db.get_session_key(b.id, old) is None) == (case != "opening of an older version")
    numbers = [(e["session_id"], e["sender_key_id"], e["sequence"]) for e in a.sent + b.sent if "ciphertext" in e]
    assert len(set(numbers)) == len(numbers), "a number was used twice under one key"


def test_only_an_unusable_envelope_of_the_paired_peer_renews_the_session_and_once(sides):
    a, b, c = sides
    a.db.hold_links(a.now())
    a.knows(b)
    a.knows(c, box=b.box)  # a third kindled that gives b's mailbox as its own
    for side in (a, b) * 2:
        side.tick()
    to_c = next(e for e in a.sent if e["recipient_key_id"] == c.id)
    a.knows(c, "pending_remote")  # from here on a half-made link
    a.db.create_session(c.id, "ks_c", a.now())
    links, read, good = a.links(), a.read(), a.db.get_active_session(b.id)["session_id"]
    a.tick(
        next(e for e in b.sent if "session_open" in e), b.sent[-2],  # the answer that made the session, and a read message, again
        b.signed(a, to_c["session_id"], bytes.fromhex(to_c["session_open"]["bootstrap_nonce"])),
        c.signed(b, to_c["session_id"], b"n"), b.signed(c, "ks_1", b"n"), b.signed(c, "ks_1"),  # addressed to another
        b.signed(a, "ks_1", days_ago=14), b.signed(a, "ks_1") | {"signature": "00" * 64}, c.signed(a, "ks_1"),
        b.signed(a, "ks_1", b"n", created_at="soon"), b.signed(a, "ks_1", b"n", point=bytes(32)), {"sender_key_id": [b.id]},
    )  # fmt: skip
    assert a.links() == links and a.read() == read + 1, "b's new message, the last of the poll, was read"

    forgotten = b.signed(a, "ks_2", session._opening_nonce(a.key, "ks_2"))
    for unusable in (forgotten, b.signed(a, "ks_3"), b.signed(a, "ks_4", b"n", days_ago=1)):
        a.tick(unusable, unusable)
        b.tick()
        a.tick(unusable)
        assert a.db.get_session(b.id, good)["state"] == "ended"
        good = a.db.get_active_session(b.id)["session_id"]
    b.tick(a.signed(b, "ks_5", session._opening_nonce(b.key, "ks_5")), a.signed(b, "ks_6"))
    assert b.db.get_session_key(a.id, "ks_5") is None, "refused on a database that was never repaired too"
    assert b.db.get_active_session(a.id)["session_id"] == good, "but nothing is ended there"

    links = a.links()
    for state in ("paused", "blocked"):
        a.db.set_consent(b.id, state, a.now())
        a.tick(b.signed(a, f"ks_{state}"))
        assert a.links() == links
