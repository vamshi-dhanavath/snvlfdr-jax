import sys
import os
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

# Mock pysam before importing io
sys.modules['pysam'] = MagicMock()

from snvlfdr import io as snv_io

class TestBAMLoading(unittest.TestCase):
    def setUp(self):
        # Reset mock
        sys.modules['pysam'].reset_mock()
        
    @patch('snvlfdr.io.pysam')
    def test_load_bam(self, mock_pysam):
        # Setup mock BAM file and pileup
        mock_bam = MagicMock()
        mock_pysam.AlignmentFile.return_value.__enter__.return_value = mock_bam
        
        # Create a mock pileup column
        mock_column = MagicMock()
        mock_column.reference_name = 'chr1'
        mock_column.reference_pos = 100
        
        # Create mock reads
        # Read 1: Ref (A), Qual 30
        read1 = MagicMock()
        read1.alignment.query_sequence = "A"
        read1.query_position = 0
        read1.alignment.query_qualities = [30]
        read1.is_del = False
        read1.is_refskip = False
        
        # Read 2: Ref (A), Qual 40
        read2 = MagicMock()
        read2.alignment.query_sequence = "A"
        read2.query_position = 0
        read2.alignment.query_qualities = [40]
        read2.is_del = False
        read2.is_refskip = False
        
        # Read 3: Alt (T), Qual 20
        read3 = MagicMock()
        read3.alignment.query_sequence = "T"
        read3.query_position = 0
        read3.alignment.query_qualities = [20]
        read3.is_del = False
        read3.is_refskip = False
        
        mock_column.pileups = [read1, read2, read3]
        
        # Set pileup iterator
        mock_bam.pileup.return_value = [mock_column]
        
        # Run load_bam
        # We need to inject the mock pysam into io module if it wasn't picked up by patch
        # But since we patched it in the test method, it should work if io uses 'import pysam'
        # However, io.py does 'try: import pysam'.
        # We forced sys.modules['pysam'] so it should be available.
        
        # We need to ensure snv_io.pysam is our mock
        snv_io.pysam = mock_pysam
        
        data = snv_io.load_bam("dummy.bam")
        
        # Verify results
        # Ref: A (2 counts), Alt: T (1 count)
        # Quality: Mean of (30, 40, 20) = 30
        
        self.assertEqual(data['ref_counts'][0], 2)
        self.assertEqual(data['alt_counts'][0], 1)
        self.assertEqual(data['total_counts'][0], 3)
        self.assertAlmostEqual(data['df']['QUALITY'][0], 30.0)
        self.assertEqual(data['df']['CHR'][0], 'chr1')
        self.assertEqual(data['df']['POS'][0], 100)
        
        print("BAM loading test passed!")

if __name__ == '__main__':
    unittest.main()
