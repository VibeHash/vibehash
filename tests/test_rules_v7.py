"""Rules that came with block version 7: a transfer's recipient is an address some key can make.

Before version 7 the ledger credited any transfer recipient that starts vibe1, capitals and all, and no key's address_of
makes anything but vibe1 and 36 hex digits in small letters, so coins sent to another spelling (a checksummed address,
say) could never be spent. Nodes refused such transfers by relay policy only, so a leader could still put one in a
block. From version 7 that block is invalid. Blocks of older versions keep their meaning, coins at such recipients
included.
"""
from __future__ import annotations

import unittest

from vibehash import crypto, ledger
from vibehash.crypto import KeyPair
from vibehash.ledger import SYSTEM, Chain, InvalidBlock, Tx
from vibehash.tasks import SYN_PER_VIBE

V = SYN_PER_VIBE
LEAD, PAYER, PAYEE = (KeyPair.generate(b"rules v7 " + n) for n in (b"lead", b"payer", b"payee"))
# Spellings no key's address_of makes, each of which the ledger credited before version 7.
UNSPENDABLE = (crypto.checksummed(PAYEE.address), "vibe1" + PAYEE.address[5:].upper(), PAYEE.address + "0",
               PAYEE.address[:-1], "vibe1", "vibe1" + "x" * 36)


def _chain() -> Chain:
    return Chain({PAYER.address: 100 * V}, {LEAD.address: 10 * V}, chain_id="rules-v7")


def _transfer(c: Chain, to: str, amount: int = V) -> Tx:
    return Tx.signed(PAYER, "transfer", to, amount, c.next_nonce(PAYER.address), "", c.chain_id)


def _block(c: Chain, txs, version: int):
    """A block holding `txs` whatever the rules say, as a leader that skips its own checks would make it."""
    parent = c.tip
    block = ledger.Block(parent.height + 1, parent.hash, parent.timestamp + 1, None, list(txs), c.chain_id,
                         version=version)
    block.sign(LEAD)
    return block


class VersionTests(unittest.TestCase):
    def test_block_version_7_brings_the_rule(self):
        self.assertEqual((ledger.VERSION, ledger.CANONICAL_VERSION), (7, 7))
        for to in UNSPENDABLE:
            self.assertTrue(to.startswith("vibe1"), "each would have passed the old rule")
            self.assertFalse(crypto.is_canonical_address(to))


class CanonicalRecipientTests(unittest.TestCase):
    def test_a_version_7_block_with_a_transfer_to_no_key_is_invalid(self):
        for to in UNSPENDABLE:
            with self.subTest(to=to):
                c = _chain()
                with self.assertRaisesRegex(InvalidBlock, "recipient"):
                    c.append(_block(c, [_transfer(c, to)], 7))
                self.assertEqual((c.tip.height, c.state.balance(PAYER.address)), (0, 100 * V), "nothing changed")

    def test_a_leader_building_version_7_drops_it(self):
        """build_block keeps only txs that apply, so the honest leader's block simply leaves the transfer out."""
        c = _chain()
        good = _transfer(c, PAYEE.address)
        bad = Tx.signed(PAYER, "transfer", UNSPENDABLE[0], V, 1, "", c.chain_id)
        block, dropped = c.build_block(None, [good, bad], 1)
        self.assertEqual((block.version, dropped), (7, [bad]))
        block.sign(LEAD)
        c.append(block)
        self.assertEqual(c.state.balance(PAYEE.address), V)

    def test_transfers_to_canonical_addresses_and_older_blocks_are_as_before(self):
        """A version 6 block that holds such a transfer still applies, so chains made before keep their history, and
        the coins stay where they were sent. The chain may then move on to version 7."""
        c = _chain()
        lost = UNSPENDABLE[0]
        c.append(_block(c, [_transfer(c, lost)], 6))
        self.assertEqual(c.state.balance(lost), V)
        c.append(_block(c, [_transfer(c, PAYEE.address, 2 * V)], 7))
        self.assertEqual((c.state.balance(PAYEE.address), c.state.balance(PAYER.address)), (2 * V, 97 * V))
        self.assertTrue(c.validate())
        with self.assertRaisesRegex(InvalidBlock, "version 6 after 7"):
            c.append(_block(c, [], 6))

    def test_the_mempool_refuses_it_at_every_version(self):
        c = _chain()
        for to in (*UNSPENDABLE, SYSTEM):
            with self.subTest(to=to), self.assertRaisesRegex(InvalidBlock, "recipient"):
                c.check_tx(_transfer(c, to), [])


if __name__ == "__main__":
    unittest.main()
