import unittest

from opendbc.car.honda import hondacan


class TestHondaChecksum(unittest.TestCase):
  def test_extended_addresses(self):
    # 8 minus the sum of every nibble of the address and the data, except the checksum's own, plus 10 on the long 29-bit
    # addresses and plus 3 on the two short ones. The expected values here were worked out by hand
    zeros = bytearray(8)
    for address, checksum in [(0x6CD5558, 12), (0x6CD5559, 11), (0xF31AA52, 4), (0xF31AA5C, 10), (0x1A45AA4E, 8),
                              (0x33DA, 14), (0x33DB, 13), (0x1DF, 11)]:
      self.assertEqual(checksum, hondacan.honda_checksum(address, None, zeros), hex(address))
    self.assertEqual(4, hondacan.honda_checksum(0x6CD5558, None, bytearray.fromhex("123456789ABCDEF0")))
    self.assertEqual(4, hondacan.honda_checksum(0x6CD5558, None, bytearray.fromhex("123456789ABCDEFF")))  # its own nibble doesn't count


if __name__ == "__main__":
  unittest.main()
