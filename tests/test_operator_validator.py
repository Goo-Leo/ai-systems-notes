import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat

from scripts.validate_operator_notebooks import (
    build_execution_command,
    prepare_execution_environment,
    validate_notebook,
)


class OperatorValidatorTests(unittest.TestCase):
    def test_execution_command_isolates_one_topic_in_a_subprocess(self):
        command = build_execution_command("loss-functions", timeout=123)

        self.assertIn("--execute-in-process", command)
        self.assertIn("loss-functions", command)
        self.assertIn("123", command)

    def test_execution_environment_uses_repository_artifacts(self):
        environment = prepare_execution_environment()

        self.assertIn(".artifacts", environment["IPYTHONDIR"])
        self.assertIn(".artifacts", environment["JUPYTER_RUNTIME_DIR"])
        self.assertTrue(Path(environment["IPYTHONDIR"]).exists())
        self.assertTrue(Path(environment["JUPYTER_RUNTIME_DIR"]).exists())

    def test_validator_cli_can_start_from_file_path(self):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "scripts" / "validate_operator_notebooks.py"),
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_valid_notebook_passes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "image.png").write_bytes(b"png")
            notebook = nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_markdown_cell("# Title\n![image](image.png)"),
                    nbformat.v4.new_code_cell("print('ok')"),
                ]
            )
            path = root / "valid.ipynb"
            nbformat.write(notebook, path)

            self.assertEqual(validate_notebook(path), [])

    def test_missing_link_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            notebook = nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_markdown_cell("# Title\n![image](missing.png)"),
                    nbformat.v4.new_code_cell("1 + 1"),
                ]
            )
            path = root / "missing.ipynb"
            nbformat.write(notebook, path)

            errors = validate_notebook(path)
            self.assertTrue(any("missing.png" in error for error in errors))

    def test_markdown_only_notebook_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "markdown.ipynb"
            nbformat.write(
                nbformat.v4.new_notebook(
                    cells=[nbformat.v4.new_markdown_cell("# Title")]
                ),
                path,
            )

            errors = validate_notebook(path, check_links=False)
            self.assertTrue(any("code cell" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
