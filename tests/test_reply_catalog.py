import tempfile
import unittest
from pathlib import Path

from tools.prepare_models import ROOT, read_catalog
from translatephone.models import (
    DEFAULT_ASR_MODEL, DEFAULT_REPLY_MODEL, DEFAULT_TRANSLATION_MODEL,
    installed_asr_models, installed_reply_models, installed_translation_models,
)


class ReplyCatalogTests(unittest.TestCase):
    def test_fresh_install_provides_every_default_and_full_install_provides_all_choices(self):
        defaults, groups = read_catalog()
        with tempfile.TemporaryDirectory() as directory:
            def mark_files(selected):
                for group in selected:
                    for asset in groups[group]:
                        path = Path(directory) / asset.path.relative_to(ROOT)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()

            mark_files(defaults)
            self.assertIn(DEFAULT_ASR_MODEL, installed_asr_models(directory))
            self.assertIn(DEFAULT_TRANSLATION_MODEL, installed_translation_models(directory))
            self.assertIn(DEFAULT_REPLY_MODEL, installed_reply_models(directory))
            mark_files(groups)
            self.assertEqual(len(installed_asr_models(directory)), 4)
            self.assertEqual(len(installed_translation_models(directory)), 4)
            self.assertEqual(len(installed_reply_models(directory)), 5)

    def test_specialist_weights_are_selectable_only_after_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "models"
            folder.mkdir()
            (folder / "gpt-oss-20b-MXFP4.gguf").touch()
            (folder / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf.part").touch()
            self.assertEqual(installed_reply_models(directory), ["gpt-oss-20b"])
            (folder / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf.part").rename(
                folder / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"
            )
            self.assertCountEqual(installed_reply_models(directory), ["gpt-oss-20b", "Qwen3-VL-8B-Instruct"])
