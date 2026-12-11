"""Unit tests for src.openrouter_classifier."""

import base64
from unittest.mock import MagicMock, patch

import pytest

from src import openrouter_classifier as oc


class TestCleanPrediction:
    def test_returns_empty_for_none(self):
        assert oc.clean_prediction(None) == ""

    def test_returns_empty_for_empty_string(self):
        assert oc.clean_prediction("") == ""

    def test_extracts_exact_class(self):
        assert oc.clean_prediction("invoice") == "invoice"

    def test_is_case_insensitive(self):
        assert oc.clean_prediction("INVOICE") == "invoice"

    def test_strips_whitespace(self):
        assert oc.clean_prediction("  letter  ") == "letter"

    def test_extracts_class_embedded_in_sentence(self):
        assert oc.clean_prediction("This document is a resume.") == "resume"

    def test_returns_cleaned_text_when_no_class_matches(self):
        assert oc.clean_prediction("Totally Unknown") == "totally unknown"

    def test_matches_first_valid_class_in_order(self):
        # "budget" precedes "invoice" in VALID_CLASSES ordering.
        text = "could be budget or invoice"
        assert oc.clean_prediction(text) == "budget"

    def test_all_valid_classes_round_trip(self):
        for cls in oc.VALID_CLASSES:
            assert oc.clean_prediction(cls) == cls


class TestExtractRunnerUp:
    def test_returns_empty_for_none_or_blank(self):
        assert oc.extract_runner_up(None) == ""
        assert oc.extract_runner_up("") == ""

    def test_extracts_label_after_runner_up_marker(self):
        text = (
            "<scratchpad>\nquestionnaire: yes ...\n"
            "Runner-up: form, ruled out because the page is a printed survey instrument "
            "(check 4), which precedes the generic form check.\n</scratchpad>"
        )
        assert oc.extract_runner_up(text) == "form"

    def test_first_positional_class_wins(self):
        # "budget" appears before "invoice" positionally; VALID_CLASSES order
        # (budget, invoice, ...) agrees, but a later-in-string class must not win.
        text = "Runner-up: budget, though it also resembled an invoice."
        assert oc.extract_runner_up(text) == "budget"

    def test_no_marker_returns_empty(self):
        assert oc.extract_runner_up("just a scratchpad with no runner-up line") == ""

    def test_marker_without_valid_class_returns_empty(self):
        assert oc.extract_runner_up("Runner-up: none — everything else ruled out") == ""

    def test_accepts_runner_up_variants(self):
        assert oc.extract_runner_up("runner up: letter, ruled out by the salutation") == "letter"
        assert oc.extract_runner_up("Runner-up: letter") == "letter"

    def test_ignores_reason_text_mentions_before_marker(self):
        text = "form looked plausible here. Runner-up: letter, ruled out by the salutation."
        assert oc.extract_runner_up(text) == "letter"


class TestExtractConfidence:
    def test_returns_none_for_none_or_blank(self):
        assert oc.extract_confidence(None) is None
        assert oc.extract_confidence("") is None

    def test_parses_tagged_value(self):
        text = "<scratchpad>...\n</scratchpad>\n<label>invoice</label>\n<confidence>87</confidence>"
        assert oc.extract_confidence(text) == pytest.approx(0.87)

    def test_tag_case_insensitive(self):
        assert oc.extract_confidence("<CONFIDENCE>50</CONFIDENCE>") == pytest.approx(0.5)

    def test_clamps_out_of_range(self):
        assert oc.extract_confidence("<confidence>250</confidence>") == pytest.approx(1.0)
        assert oc.extract_confidence("<confidence>-5</confidence>") is None

    def test_bare_integer_line_fallback(self):
        text = "some reasoning\n<label>budget</label>\n33"
        assert oc.extract_confidence(text) == pytest.approx(0.33)

    def test_no_confidence_returns_none(self):
        assert oc.extract_confidence("<label>invoice</label> no numbers here") is None


class TestEncodeImage:
    def test_encodes_file_contents_to_base64(self, tmp_path):
        raw = b"\x89PNG fake bytes"
        img = tmp_path / "img.png"
        img.write_bytes(raw)
        encoded = oc.encode_image_base64(img)
        assert base64.b64decode(encoded) == raw

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            oc.encode_image_base64(tmp_path / "missing.png")


def _mock_response(status=200, json_body=None, raise_http=False):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_body or {}
    if raise_http:
        import requests

        resp.raise_for_status.side_effect = requests.exceptions.HTTPError("boom")
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestClassifyImage:
    @patch("src.openrouter_classifier.requests.post")
    @patch("src.openrouter_classifier.encode_image_base64", return_value="ZmFrZQ==")
    def test_success_path_builds_payload_and_parses(self, _enc, mock_post, tmp_path):
        body = {
            "choices": [{"message": {"content": "Invoice"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
        mock_post.return_value = _mock_response(json_body=body)

        result = oc.classify_image("key-123", tmp_path / "x.png", model="test/model")

        assert result["status"] == "success"
        assert result["classification"] == "invoice"
        assert result["raw_response"] == "Invoice"
        assert result["model"] == "test/model"
        assert result["usage"] == body["usage"]

        # Verify request construction.
        _, kwargs = mock_post.call_args
        assert kwargs["headers"]["Authorization"] == "Bearer key-123"
        payload = kwargs["json"]
        assert payload["model"] == "test/model"
        content = payload["messages"][0]["content"]
        assert content[0]["text"] == oc.CLASSIFICATION_PROMPT
        assert content[1]["image_url"]["url"] == "data:image/png;base64,ZmFrZQ=="

    @patch("src.openrouter_classifier.requests.post")
    @patch("src.openrouter_classifier.encode_image_base64", return_value="ZmFrZQ==")
    def test_empty_response_sets_status(self, _enc, mock_post, tmp_path):
        body = {"choices": [{"message": {"content": ""}}], "usage": {}}
        mock_post.return_value = _mock_response(json_body=body)

        result = oc.classify_image("k", tmp_path / "x.png")
        assert result["status"] == "empty_response"
        assert result["classification"] == ""

    @patch("src.openrouter_classifier.requests.post")
    @patch("src.openrouter_classifier.encode_image_base64", return_value="ZmFrZQ==")
    def test_malformed_choices_default_to_empty(self, _enc, mock_post, tmp_path):
        mock_post.return_value = _mock_response(json_body={"choices": []})
        result = oc.classify_image("k", tmp_path / "x.png")
        assert result["status"] == "empty_response"
        assert result["classification"] == ""
        assert result["usage"] == {}

    @patch("src.openrouter_classifier.requests.post")
    @patch("src.openrouter_classifier.encode_image_base64", return_value="ZmFrZQ==")
    def test_http_error_is_raised(self, _enc, mock_post, tmp_path):
        import requests

        resp = _mock_response(status=401, json_body={"error": "unauthorized"}, raise_http=True)
        mock_post.return_value = resp
        with pytest.raises(requests.exceptions.HTTPError):
            oc.classify_image("bad", tmp_path / "x.png")


class TestMain:
    """The command-line entry point used by the README quick start."""

    @staticmethod
    def _page(path, mode="RGB", size=(300, 200), fmt=None):
        from PIL import Image

        Image.new(mode, size, "red" if mode == "RGB" else 128).save(path, format=fmt)
        return path

    def test_classifies_the_image_given_on_the_command_line(self, tmp_path, monkeypatch, capsys):
        image = self._page(tmp_path / "page.png")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        fake = {"status": "success", "classification": "invoice"}
        with patch.object(oc, "classify_image", return_value=fake) as classify:
            assert oc.main([str(image), "--model", "some/model"]) == 0
        assert classify.call_args.args[0] == "test-key"
        assert classify.call_args.kwargs == {"model": "some/model"}
        assert '"classification": "invoice"' in capsys.readouterr().out

    @pytest.mark.parametrize("name,fmt", [("page.jpg", "JPEG"), ("page.tif", "TIFF"), ("page.png", "PNG")])
    def test_sends_the_normalised_grayscale_1024_png(self, tmp_path, monkeypatch, name, fmt):
        from PIL import Image

        image = self._page(tmp_path / name, fmt=fmt)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        seen = {}

        def fake_classify(api_key, path, model):
            with Image.open(path) as sent:
                seen.update(format=sent.format, mode=sent.mode, size=sent.size,
                            corner=sent.getpixel((0, 0)))
            return {"status": "success"}

        with patch.object(oc, "classify_image", side_effect=fake_classify):
            oc.main([str(image)])
        # Same normalisation as the dataset slices: grayscale, 1024x1024, white padding.
        assert seen == {"format": "PNG", "mode": "L", "size": (1024, 1024), "corner": 255}

    def test_reads_the_key_through_the_dotenv_loader(self, tmp_path, monkeypatch):
        dotenv = pytest.importorskip("dotenv")
        image = self._page(tmp_path / "page.png")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        def fake_load_dotenv(*args, **kwargs):
            monkeypatch.setenv("OPENROUTER_API_KEY", "from-dotenv")
            return True

        monkeypatch.setattr(dotenv, "load_dotenv", fake_load_dotenv)
        with patch.object(oc, "classify_image", return_value={"status": "success"}) as classify:
            oc.main([str(image)])
        assert classify.call_args.args[0] == "from-dotenv"

    def test_missing_image_exits_with_a_usage_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        with patch.object(oc, "classify_image") as classify, pytest.raises(SystemExit) as exc:
            oc.main([str(tmp_path / "missing.png")])
        assert exc.value.code == 2
        classify.assert_not_called()

    def test_unreadable_image_exits_with_a_usage_error(self, tmp_path, monkeypatch):
        bad = tmp_path / "page.png"
        bad.write_bytes(b"not an image")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        with patch.object(oc, "classify_image") as classify, pytest.raises(SystemExit) as exc:
            oc.main([str(bad)])
        assert exc.value.code == 2
        classify.assert_not_called()

    def test_missing_key_exits_before_any_request(self, tmp_path, monkeypatch):
        image = self._page(tmp_path / "page.png")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        # A developer's real .env at the repository root must not refill the key.
        with patch("src.env_utils.load_dotenv_if_available"), \
                patch.object(oc, "classify_image") as classify, pytest.raises(SystemExit) as exc:
            oc.main([str(image)])
        assert exc.value.code == 1
        classify.assert_not_called()

    def test_runs_as_a_module_from_the_repository_root(self):
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        done = subprocess.run(
            [sys.executable, "-m", "src.openrouter_classifier", "--help"],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr
        assert "image" in done.stdout

    def test_runs_as_a_script_from_another_directory(self, tmp_path):
        import subprocess
        import sys
        from pathlib import Path

        script = Path(__file__).resolve().parents[1] / "src" / "openrouter_classifier.py"
        done = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr
        assert "image" in done.stdout
