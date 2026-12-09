"""Inventory behavior, including bounded truncation recovery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from dap.annotations.instance_segmentation import inventory


@pytest.fixture
def frame_dir(tmp_path: Path) -> Path:
    """A directory holding one small source frame."""
    directory = tmp_path / 'frames'
    directory.mkdir()
    Image.new('RGB', (8, 8)).save(directory / 'frame.jpg')
    return directory


@pytest.mark.parametrize("text", [
    '{"objects":["hose"]}\n{"objects":["connector"]}',
    '{"objects":["hose"]} explanation', '{"objects":["hose"',
    '{"objects":[null]}',
])
def test_strict_parser_rejects_invalid_response(text: str) -> None:
    """Only the explicit recovery path may salvage malformed JSON."""
    with pytest.raises(ValueError):
        inventory.parse_inventory_text(text)


@pytest.mark.parametrize('limit', [None, 4, 14])
def test_inventory_filters_deduplicates_and_caps(limit: int | None) -> None:
    """Match upstream spelling normalization, hardware removal and ordered cap."""
    names = ['robot arm', '夹爪', ' A cup ', 'cups', 'CUP', 'the_power-strip',
             'power strip', *[f'category {index}' for index in range(25)]]
    result = inventory.parse_inventory_text(json.dumps({'objects': names}), **({} if limit is None else {'max_objects': limit}))
    assert result['objects'] == ['A cup', 'the_power-strip',
                                 *[f'category {index}' for index in range((limit or 10) - 2)]]
    assert inventory.parse_inventory_text('{"objects":[]}') == {'objects': []}


def test_cli_defaults_to_ten_categories(tmp_path: Path, frame_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The omitted CLI budget reaches both the model prompt and output parser."""
    output = tmp_path / 'inventory.json'
    names = [f'category {index}' for index in range(14)]
    generate = Mock(return_value=json.dumps({'objects': names}))
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    inventory.main(['--frames_dir', str(frame_dir), '--out_json', str(output)],
                   model_factory=lambda path: (object(), object()))
    assert json.loads(output.read_text()) == {'objects': names[:10]}
    assert 'Return at most 10 object categories' in generate.call_args.args[4]
    assert json.loads(output.with_suffix('.responses.json').read_text())['max_objects'] == 10


@pytest.mark.parametrize('text, expected', [
    ('{"objects":["spring","basket","unfin', ['spring', 'basket']),
    ('{"objects":["cup","cup","a \\"quoted\\" part","unfin',
     ['cup', 'a "quoted" part']),
])
def test_salvage_preserves_complete_strings(text: str, expected: list[str]) -> None:
    """Retain complete independent names and discard the cut final name."""
    assert inventory.repair_inventory_text(text) == {'objects': expected}


@pytest.mark.parametrize('text', ['no inventory', '{"objects":["unfinished'])
def test_unsalvageable_inventory_fails(text: str) -> None:
    """No complete names must remain a failure rather than an empty success."""
    with pytest.raises(ValueError):
        inventory.repair_inventory_text(text)


@pytest.mark.parametrize('responses, budgets, expected, is_salvaged', [
    (['{"objects":["hose"]}'], [256], ['hose'], False),
    (['{"objects":["unfin', '{"objects":["cup"]}'], [256, 2048], ['cup'], False),
    (['{"objects":["unfin', '{"objects":["cups","cup","robot arm","basket","unfin'],
     [256, 2048], ['cups', 'basket'], True),
])
def test_main_recovers_and_records_responses(
    tmp_path: Path, frame_dir: Path, monkeypatch: pytest.MonkeyPatch, responses: list[str],
    budgets: list[int], expected: list[str], is_salvaged: bool,
) -> None:
    """Use exactly one larger retry, then pass salvaged names through filtering."""
    output = tmp_path / 'inventory.json'
    generate = Mock(side_effect=responses)
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    inventory.main(['--frames_dir', str(frame_dir), '--out_json', str(output)],
                   model_factory=lambda path: (object(), object()))
    assert json.loads(output.read_text()) == {'objects': expected}
    assert [call.args[-1] for call in generate.call_args_list] == budgets
    assert all(not call.kwargs for call in generate.call_args_list)
    diagnostics = json.loads(output.with_suffix('.responses.json').read_text())
    assert diagnostics['images'] == ['frame.jpg']
    assert len(diagnostics['responses']) == len(responses)
    assert diagnostics['responses'][-1].get('salvaged', False) is is_salvaged


def test_main_fails_after_two_unsalvageable_responses(
    tmp_path: Path, frame_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Record both failed attempts without publishing an inventory."""
    output = tmp_path / 'inventory.json'
    generate = Mock(return_value='{"objects":["unfinished')
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    with pytest.raises(ValueError, match='invalid after 2 generations'):
        inventory.main(['--frames_dir', str(frame_dir), '--out_json', str(output)],
                       model_factory=lambda path: (object(), object()))
    assert generate.call_count == 2
    assert not output.exists()
    assert len(json.loads(output.with_suffix('.responses.json').read_text())['responses']) == 2


def test_generation_uses_upstream_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain original images and decoding without corrective prompt additions."""
    import sys
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    torch = Mock()
    torch.no_grad.side_effect = nullcontext
    monkeypatch.setitem(sys.modules, 'torch', torch)
    tokens = Mock()
    tokens.to.return_value = tokens
    tokens.shape = (1, 5)
    generated = MagicMock()
    generated.shape = (1, 12)
    generated.__getitem__.return_value.item.return_value = 151645
    model = Mock()
    model.generate.return_value.__getitem__ = Mock(return_value=generated)
    processor = Mock(return_value={'input_ids': tokens})
    processor.batch_decode.return_value = ['{"objects":["hose"]}']
    image = Image.new('RGB', (8, 8))
    inventory.generate_vlm_text(processor, model, [image], ['frame.jpg'], 'Evidence only', 2048)
    messages = processor.apply_chat_template.call_args.args[0]
    assert messages == [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Input image 1: frame.jpg'},
        {'type': 'image', 'image': image}, {'type': 'text', 'text': 'Evidence only'},
    ]}]
    options = model.generate.call_args.kwargs
    assert options == {'input_ids': tokens, 'max_new_tokens': 2048, 'do_sample': False,
                       'repetition_penalty': 1.06, 'no_repeat_ngram_size': 0}


@pytest.mark.parametrize('custom', [False, True])
def test_inventory_prompt_comes_from_a_file_or_the_builtin_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom: bool,
) -> None:
    """A supplied prompt file replaces the base prompt; diagnostics identify it by checksum."""
    frame = tmp_path / 'frame.jpg'
    Image.new('RGB', (224, 168)).save(frame)
    output = tmp_path / 'inventory.json'
    generate = Mock(return_value='{"objects":["ball","panel"]}')
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    arguments = ['--frames_dir', str(tmp_path), '--out_json', str(output)]
    base = inventory.DEFAULT_PROMPT
    if custom:
        prompt = tmp_path / 'prompt.txt'
        prompt.write_text('Only visible objects.')
        arguments.extend(['--prompt_file', str(prompt)])
        base = 'Only visible objects.'
    inventory.main(arguments, model_factory=lambda path: (object(), object()))
    assert generate.call_args.args[4] == base + (
        '\nReturn at most 10 object categories. If more are visible, prioritize '
        'the manipulated objects, then other clearly task-relevant props.'
    )
    assert [image.size for image in generate.call_args.args[2]] == [(224, 168)]
    assert generate.call_count == 1
    assert json.loads(output.read_text()) == {'objects': ['ball', 'panel']}
    diagnostics = json.loads(output.with_suffix('.responses.json').read_text())
    assert diagnostics['inventory_prompt_sha256'] == hashlib.sha256(base.encode()).hexdigest()


def test_prompt_arguments_select_a_file_only_for_a_configured_prompt(tmp_path: Path) -> None:
    """Node code passes its configured prompt through a scratch file, never inline."""
    assert inventory.prompt_arguments(None, tmp_path / 'unused.txt') == []
    assert not (tmp_path / 'unused.txt').exists()
    assert inventory.prompt_arguments('Only visible objects.', tmp_path / 'prompt.txt') == [
        '--prompt_file', str(tmp_path / 'prompt.txt')]
    assert (tmp_path / 'prompt.txt').read_text() == 'Only visible objects.'


def test_inventory_limit_applies_after_filtering_and_deduplication() -> None:
    """Hardware and duplicate names do not consume the four-category budget."""
    names = ['robot arm', 'ball', 'balls', 'panel', 'block', 'ring', 'cylinder']
    result = inventory.parse_inventory_text(json.dumps({'objects': names}), max_objects=4)
    assert result['objects'] == ['ball', 'panel', 'block', 'ring']


@pytest.mark.parametrize('is_salvaged', [False, True])
def test_main_enforces_configured_category_limit(
    tmp_path: Path, frame_dir: Path, monkeypatch: pytest.MonkeyPatch, is_salvaged: bool,
) -> None:
    """Both valid JSON and truncated-response recovery obey the configured cap."""
    output = tmp_path / 'inventory.json'
    response = '{"objects":["ball","panel","block","ring","cylinder"]}'
    if is_salvaged:
        response = response[:-2] + ',"unfinished'
    generate = Mock(return_value=response)
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    inventory.main(['--frames_dir', str(frame_dir), '--out_json', str(output),
                    '--max_objects', '4'], model_factory=lambda path: (object(), object()))
    assert json.loads(output.read_text()) == {'objects': ['ball', 'panel', 'block', 'ring']}
    assert all('Return at most 4 object categories' in call.args[4] for call in generate.call_args_list)
    assert generate.call_count == (2 if is_salvaged else 1)
    assert json.loads(output.with_suffix('.responses.json').read_text())['max_objects'] == 4


@pytest.mark.parametrize('limit', ['0', '-1', '15', 'four'])
def test_invalid_category_limit_fails_before_loading(tmp_path: Path, limit: str) -> None:
    """Invalid external limits cannot trigger model loading."""
    factory = Mock()
    with pytest.raises(SystemExit):
        inventory.main(['--frames_dir', str(tmp_path), '--out_json', str(tmp_path / 'out.json'),
                        '--max_objects', limit], model_factory=factory)
    factory.assert_not_called()
