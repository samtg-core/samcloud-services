"""Stock compressor with an explicitly owned queued-summary scope (opt-in).

No summary algorithm, session commit, threshold derivation or stop-fence rewrite.
The current Qwen profile's ordinary compression configuration is projected onto
the stock constructor; constructor-only host overrides require separate parity
qualification before activation. No live profile is changed by this module.
"""
from copy import deepcopy
import logging

from agent.context_compressor import ContextCompressor

from .hermes_queue_provider import host_for_home


def configured_options():
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly()
    compression = cfg.get('compression', {})
    model = cfg.get('model', {})
    model = model if isinstance(model, dict) else {'default': model}
    rename = {'threshold': 'threshold_percent', 'target_ratio': 'summary_target_ratio',
              'threshold_tokens': 'threshold_tokens_cap'}
    same = ('protect_first_n', 'protect_last_n', 'abort_on_summary_failure',
            'model_thresholds', 'proactive_prune_tokens', 'proactive_prune_min_result_chars',
            'proactive_prune_min_reclaim_tokens', 'min_tail_user_messages', 'tail_mode')
    options = {rename.get(key, key): deepcopy(compression[key])
               for key in (*rename, *same) if key in compression}
    options.update(model=model.get('default', ''), provider=model.get('provider', ''),
        base_url=model.get('base_url', ''), config_context_length=model.get('context_length'),
        custom_providers=deepcopy(cfg.get('custom_providers')))
    if model.get('max_tokens') is not None:
        options['max_tokens'] = model['max_tokens']
    return options


class QueuedContextCompressor(ContextCompressor):
    def __init__(self, **options):
        from hermes_constants import get_hermes_home
        self._queue_home = get_hermes_home().resolve()
        options = options or configured_options()
        self._queue_constructor_options = deepcopy(options)
        super().__init__(**options)

    @property
    def name(self):
        return 'samcloud-queue-context'

    def clone_for_agent(self):
        # Never deepcopy a bound native SessionDB or any mutable session state.
        return type(self)(**deepcopy(self._queue_constructor_options))

    def compress(self, messages, current_tokens=None, focus_topic=None, **kwargs):
        host = host_for_home(self._queue_home)
        # Relay is bound by the native turn facade, not an observer hook worker.
        # Revalidate it at submission so copied contexts cannot revive a closed turn.
        owner_provider = None
        if self.provider == 'samcloud-queue-stint':
            from agent.relay_runtime import active_turn
            turn = active_turn(self._session_id)
            if turn is not None and turn.lease.profile_key == host.scope:
                turn_id, session_id = turn.turn_id, self._session_id
                def owner_provider():
                    current = active_turn(session_id)
                    if (current is turn and not current.closed and not current.lease.released
                            and self._session_id == session_id and self.provider == 'samcloud-queue-stint'):
                        return turn_id, self.model
                    return None
        with host.compression_scope(self._session_id, messages, persist_unstored=True,
                                    owner_provider=owner_provider) as source:
            self.last_queue_source_id = getattr(source, 'operation', None)
            if self.last_queue_source_id:
                logging.getLogger(__name__).info('Queued compaction source: %s', self.last_queue_source_id)
            compressed = super().compress(messages, current_tokens=current_tokens,
                focus_topic=focus_topic, **kwargs)
        return keep_request_in_progress(compressed, messages)


# Said after the summary, ahead of the restated request. Stock Hermes hands an unfinished
# request back after compaction as the latest user message, and its summary prefix calls
# that message "the single source of truth for what to do right now". A local model then
# starts the request over each time: on 3 Dec hermes-samcloud reloaded its skill and
# re-read the same files in 57 of 63 compaction windows and finished nothing (task 1808).
CONTINUE_NOTE = (
    "The summary above is your own progress on this request. Continue from the next "
    "unfinished step in '## Active State' and the task list; what '## Completed Actions' "
    "lists is done. Do not start over or re-read files only to re-establish context: read "
    "a file again only for a part the next step needs that the summary does not record. "
    "The request, as it was first given:"
)


def _in_progress_request(original):
    """The newest human request in ``original`` if work on it has started and not finished."""
    from agent.context_compressor import ContextCompressor, _restated_request_text
    from agent.conversation_compression import _is_real_user_message
    for index in range(len(original) - 1, -1, -1):
        request = original[index]
        if ContextCompressor._has_merged_inflight_replay(request):
            # A request an earlier compaction already carried: it rides that summary carrier.
            request = {'role': 'user', 'content': _restated_request_text(request.get('content'))}
        elif not _is_real_user_message(request):
            continue
        after = original[index + 1:]
        started = any(isinstance(m, dict) and m.get('role') == 'assistant' and m.get('tool_calls')
                      for m in after)
        last = after[-1] if after else None
        answered = (isinstance(last, dict) and last.get('role') == 'assistant'
                    and not last.get('tool_calls') and str(last.get('content') or '').strip())
        return request if started and not answered else None
    return None


def keep_request_in_progress(compressed, original):
    """Hand an unfinished request back after compaction as work in progress, not a new order.

    Stock assembly leaves two ways for the request to come back. ``_reappend_inflight_user_task``
    restates it under ``_INFLIGHT_TASK_REPLAY_HEADER``; otherwise the conversation loop's
    ``_ensure_compressed_has_user_turn`` inserts a bare copy of it as the newest message. On
    hermes-samcloud the bare copy is what came back, compaction after compaction. Here the
    request rides the summary carrier after its end marker, under the stock header and
    ``CONTINUE_NOTE``. That is the stock merged-replay layout, so the loop sees the request as
    present and inserts nothing. A request that already follows the summary is left as it is.
    """
    from agent.context_compressor import (
        ContextCompressor, _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER,
        _content_text_for_contains)
    from agent.conversation_compression import _is_real_user_message
    carrier_index = next((i for i in range(len(compressed) - 1, -1, -1)
                          if ContextCompressor._is_context_summary_message(compressed[i])), -1)
    if carrier_index < 0:
        return compressed
    carrier = compressed[carrier_index]
    replay = next((m for m in compressed[carrier_index:]
                   if m is carrier and ContextCompressor._has_merged_inflight_replay(m)
                   or m is not carrier and isinstance(m, dict) and m.get('role') == 'user'
                   and isinstance(m.get('content'), str)
                   and m['content'].lstrip().startswith(_INFLIGHT_TASK_REPLAY_HEADER)), None)
    if replay is not None:
        _add_note(replay, _INFLIGHT_TASK_REPLAY_HEADER)
        return compressed
    if any(_is_real_user_message(m) for m in compressed[carrier_index + 1:]):
        return compressed
    request = _in_progress_request(original)
    if (request is None or carrier.get('role') != 'user' or not isinstance(carrier.get('content'), str)
            or not isinstance(request.get('content'), str)):
        return compressed
    text = carrier['content']
    head, marker, rest = text.rpartition(_SUMMARY_END_MARKER)
    if not marker or rest.strip():
        return compressed
    asked = _content_text_for_contains(request['content']).strip()
    if asked.startswith(CONTINUE_NOTE):
        asked = asked[len(CONTINUE_NOTE):].strip()
    if not asked:
        return compressed
    carrier['content'] = '%s\n\n%s\n%s\n\n%s' % (text.rstrip(), _INFLIGHT_TASK_REPLAY_HEADER,
                                               CONTINUE_NOTE, asked)
    carrier.pop('api_content', None)
    logging.getLogger(__name__).info('Compaction handed the unfinished request back as work in progress')
    return compressed


def _add_note(message, header):
    """Put ``CONTINUE_NOTE`` right after the last replay header, once."""
    text = message.get('content')
    if not isinstance(text, str) or header not in text:
        return
    before, _, after = text.rpartition(header)
    after = after.lstrip('\n')
    if after.startswith(CONTINUE_NOTE):
        return
    message['content'] = '%s%s\n%s\n\n%s' % (before, header, CONTINUE_NOTE, after)
    message.pop('api_content', None)
