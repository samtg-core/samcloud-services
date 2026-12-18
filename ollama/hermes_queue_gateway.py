"""Run the Hermes stdio gateway with a queue receipt for terminal foreground failures.

Hermes 0.21.6 routes a nonretryable local provider refusal around finalize_turn,
so its post_llm_call and on_session_end hooks do not see that failure. The
turn facade supplies a unique pending turn ID before entering the conversation
loop. Observe the loop's actual return, inside that owning facade.
"""
from functools import wraps
import logging
import sqlite3


def observe_turn(run, record):
    @wraps(run)
    def observed(agent, *args, **kwargs):
        session = getattr(agent, 'session_id', None)
        turn = getattr(agent, '_relay_pending_turn_id', None)
        result = run(agent, *args, **kwargs)
        # A failed turn and a partial one (Hermes' truncation refusal, ticket 1271)
        # both return around finalize_turn, so neither reaches the post-LLM hook.
        if (isinstance(result, dict) and (result.get('failed') is True or result.get('partial') is True)
                and isinstance(session, str) and session and isinstance(turn, str) and turn
                and getattr(agent, '_current_turn_id', None) == turn
                and not getattr(agent, '_persist_disabled', False)
                and getattr(agent, 'provider', None) == 'samcloud-queue-stint'):
            # Each record opens a fresh identity store. Terminal rows are unique
            # per turn and call, including when a prior commit lost its reply.
            for attempt in range(2):
                try:
                    record(session, turn)
                    break
                except Exception as exc:
                    if attempt == 0 and isinstance(exc, sqlite3.OperationalError):
                        logging.getLogger(__name__).warning('Retrying queue terminal receipt after SQLite error')
                        continue
                    logging.getLogger(__name__).error('Queue terminal receipt failed (%s)', type(exc).__name__)
                    break
        return result
    return observed


def main():
    # Run the stock entry module's import-path bootstrap before loading the loop.
    from tui_gateway.entry import main as gateway_main
    from agent import conversation_loop
    from hermes_constants import get_hermes_home
    from .hermes_queue_provider import host_for_home

    def record(session, turn):
        host_for_home(get_hermes_home()).confirm_terminal_turn(session, turn)

    conversation_loop.run_conversation = observe_turn(conversation_loop.run_conversation, record)
    gateway_main()


if __name__ == '__main__':
    main()
