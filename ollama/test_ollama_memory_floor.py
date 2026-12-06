import unittest
from unittest.mock import patch

from . import config
from .ollama_client import OllamaClient


class MemoryFloorTests(unittest.TestCase):
    def setUp(self):
        self.client = OllamaClient()
        self.addCleanup(self.client._http.close)

    def test_only_the_configured_model_gets_the_floor(self):
        sizes = [{'name': name, 'size': 1296 * 1024**2} for name in ('qwen3:1.7b', 'other:latest')]
        with patch.object(config, 'OLLAMA_MEMORY_FLOOR_MB_MODELS', {'qwen3:1.7b': 4096}), \
                patch.object(self.client, 'list_models', return_value=sizes):
            self.assertEqual(self.client.memory_estimate_mb('qwen3:1.7b'), 4096)
            self.assertEqual(self.client.memory_estimate_mb('other'), 1296)
            sizes[0]['size'] = 5000 * 1024**2
            self.assertEqual(self.client.memory_estimate_mb('qwen3:1.7b'), 5000)

    def test_lookup_failure_preserves_the_measured_floor(self):
        with patch.object(config, 'OLLAMA_MEMORY_FLOOR_MB_MODELS', {'mini:latest': 8192}), \
                patch.object(self.client, 'list_models', side_effect=OSError):
            self.assertEqual(self.client.memory_estimate_mb('mini'), 8192)
