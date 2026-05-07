import unittest
from pathlib import Path
from unittest.mock import patch

import main


class MainTests(unittest.TestCase):
    def test_save_story_to_file_uses_explicit_path(self) -> None:
        story = "The Moonlit Meadow\nOnce upon a time."
        scratch_dir = Path("test_output")
        target_path = scratch_dir / "saved_story.txt"

        if target_path.exists():
            target_path.unlink()
        scratch_dir.mkdir(exist_ok=True)

        self.addCleanup(lambda: target_path.unlink() if target_path.exists() else None)
        self.addCleanup(lambda: scratch_dir.rmdir() if scratch_dir.exists() and not any(scratch_dir.iterdir()) else None)

        saved_path = main.save_story_to_file(story, str(target_path))

        self.assertEqual(saved_path, target_path)
        self.assertTrue(target_path.exists())
        self.assertEqual(target_path.read_text(encoding="utf-8"), story + "\n")

    def test_interactive_feedback_loop_returns_story_on_keyboard_interrupt(self) -> None:
        story = "A calm bedtime story."

        with patch("builtins.input", side_effect=KeyboardInterrupt):
            updated_story = main.interactive_feedback_loop(story)

        self.assertEqual(updated_story, story)


if __name__ == "__main__":
    unittest.main()
