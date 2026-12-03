"""An unfinished request comes back after compaction as work in progress, once (task 1808).

Run with the seat's Hermes on the path, as the other Hermes-facing tests here are:
the carrier, end marker, replay header and the loop's user-turn repair are Hermes's own.
No model, no network: the summary carrier is built the way stock compaction builds it.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.context_compressor import (ContextCompressor, SUMMARY_PREFIX, _INFLIGHT_TASK_REPLAY_HEADER,
                                      _SUMMARY_END_MARKER)
from agent.conversation_compression import _ensure_compressed_has_user_turn

from ollama.hermes_queue_context import CONTINUE_NOTE, keep_request_in_progress

BRIEF = 'You are hermes-samcloud on thread 2613. Build the sc-publish helper and open a PR.'


def call(n):
    return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c%d' % n, 'type': 'function',
            'function': {'name': 'terminal', 'arguments': '{"command": "sed -n %d,%dp main.py"}' % (n, n + 9)}}]}


def result(n):
    return {'role': 'tool', 'tool_call_id': 'c%d' % n, 'content': 'line %d' % n}


def carrier(summary='## Active State\nstep 2 of 5'):
    return {'role': 'user', 'content': '%s\n%s\n\n%s' % (SUMMARY_PREFIX, summary, _SUMMARY_END_MARKER)}


def turn(*numbers):
    return [m for n in numbers for m in (call(n), result(n))]


def mentions(messages, text):
    return sum(str(m.get('content')).count(text) for m in messages)


def test_carrier_fixture_is_what_stock_hermes_recognises():
    assert ContextCompressor._is_context_summary_message(carrier())


def test_stock_loop_hands_back_the_bare_brief_as_the_newest_order():
    """The fault itself: without the engine's step the loop re-inserts the brief, unmarked."""
    original = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': BRIEF}, *turn(1, 2, 3)]
    compressed = [{'role': 'system', 'content': 'sys'}, carrier(), *turn(3)]
    assert _ensure_compressed_has_user_turn(original, compressed) in ('inserted', 'merged')
    restated = [m for m in compressed if BRIEF in str(m.get('content'))]
    assert restated and _INFLIGHT_TASK_REPLAY_HEADER not in str(restated[-1]['content'])


def test_unfinished_request_rides_the_carrier_as_work_in_progress():
    original = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': BRIEF}, *turn(1, 2, 3)]
    compressed = keep_request_in_progress([{'role': 'system', 'content': 'sys'}, carrier(), *turn(3)], original)
    handoff = compressed[1]['content']
    after = handoff.rpartition(_SUMMARY_END_MARKER)[2].strip()
    assert after == '%s\n%s\n\n%s' % (_INFLIGHT_TASK_REPLAY_HEADER, CONTINUE_NOTE, BRIEF)
    assert ContextCompressor._has_merged_inflight_replay(compressed[1])
    # The loop now sees the request as present and adds no bare copy.
    assert _ensure_compressed_has_user_turn(original, compressed) == 'already_present'
    assert mentions(compressed, BRIEF) == 1


def test_second_compaction_carries_it_again_without_stacking():
    original = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': BRIEF}, *turn(1, 2, 3)]
    first = keep_request_in_progress([{'role': 'system', 'content': 'sys'}, carrier(), *turn(3)], original)
    later = first + turn(4, 5, 6)
    second = keep_request_in_progress(
        [{'role': 'system', 'content': 'sys'}, carrier('## Active State\nstep 3 of 5'), *turn(6)], later)
    assert ContextCompressor._has_merged_inflight_replay(second[1])
    assert _ensure_compressed_has_user_turn(later, second) == 'already_present'
    assert mentions(second, BRIEF) == 1
    assert mentions(second, CONTINUE_NOTE) == 1


def test_answered_request_is_not_revived():
    original = [{'role': 'user', 'content': BRIEF}, *turn(1, 2),
                {'role': 'assistant', 'content': 'Done: PR opened.'}]
    compressed = [carrier()]
    assert keep_request_in_progress(compressed, original)[0]['content'] == carrier()['content']


def test_request_never_started_is_left_to_stock():
    original = [{'role': 'user', 'content': BRIEF}]
    compressed = [carrier()]
    assert keep_request_in_progress(compressed, original)[0]['content'] == carrier()['content']


def test_new_message_after_the_summary_wins():
    newer = {'role': 'user', 'content': 'Stop and post what you have.'}
    original = [{'role': 'user', 'content': BRIEF}, *turn(1, 2), newer, *turn(3)]
    compressed = [carrier(), newer, *turn(3)]
    kept = keep_request_in_progress(compressed, original)
    assert kept[0]['content'] == carrier()['content'] and mentions(kept, BRIEF) == 0


def test_stock_replay_row_gets_the_note_once():
    replay = {'role': 'user', 'content': '%s\n%s' % (_INFLIGHT_TASK_REPLAY_HEADER, BRIEF)}
    original = [{'role': 'user', 'content': BRIEF}, *turn(1, 2)]
    compressed = [carrier(), *turn(2), replay]
    keep_request_in_progress(compressed, original)
    keep_request_in_progress(compressed, original)
    assert replay['content'] == '%s\n%s\n\n%s' % (_INFLIGHT_TASK_REPLAY_HEADER, CONTINUE_NOTE, BRIEF)
