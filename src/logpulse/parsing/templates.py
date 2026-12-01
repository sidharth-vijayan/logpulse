"""Drain3 template mining behind a small typed API.

Drain (He et al., ICWS 2017) groups messages into templates with a fixed-depth parse tree:
a message is routed by its token count, then by its first few tokens, and joins the most
similar template in that leaf if the similarity clears ``sim_th`` (else it starts a new
one). Tokens that differ inside a template become ``<*>``. The masking rules from
config.yaml first turn known variables (IPs, block ids, numbers, ...) into named
placeholders such as ``<IP>``, which makes templates both cleaner and more stable.
"""

from __future__ import annotations

from drain3 import TemplateMiner as Drain3Miner
from drain3.masking import MaskingInstruction
from drain3.memory_buffer_persistence import MemoryBufferPersistence
from drain3.template_miner_config import TemplateMinerConfig

from logpulse.config import ParsingConfig
from logpulse.schema import LogEvent


class TemplateMiner:
    """Assigns Drain3 template ids to events; its state exports to bytes and back."""

    def __init__(self, config: ParsingConfig, state: bytes | None = None) -> None:
        drain = TemplateMinerConfig()
        drain.drain_sim_th = config.drain.sim_th
        drain.drain_depth = config.drain.depth
        drain.drain_max_children = config.drain.max_children
        drain.drain_max_clusters = config.drain.max_clusters
        drain.masking_instructions = [MaskingInstruction(r.pattern, r.mask) for r in config.masking]
        persistence = None
        if state is not None:
            persistence = MemoryBufferPersistence()
            persistence.state = state
        self._miner = Drain3Miner(persistence, drain)  # loads `state` when given
        # Detached on purpose: with a handler attached, Drain3 re-serialises its whole state
        # every time a template is created or changes.
        self._miner.persistence_handler = None

    def add(self, event: LogEvent, *, with_params: bool = False) -> LogEvent:
        """Learn from ``event`` and fill in its template fields (in place; returned too).

        Only the first line counts, so a stack trace doesn't split one log statement into
        many templates. Parameter extraction is opt-in because it costs an extra regex match.
        """
        # Stripped: with trailing whitespace Drain3's ^...$ parameter regex can't match and
        # backtracks exponentially in the number of tokens.
        first_line = event.message.partition("\n")[0].strip()
        result = self._miner.add_log_message(first_line)
        event.template_id = int(result["cluster_id"])
        event.template = str(result["template_mined"])
        if with_params:
            found = self._miner.extract_parameters(event.template, first_line, exact_matching=False)
            event.params = [str(p.value) for p in found or ()]
        return event

    def templates(self) -> dict[int, tuple[str, int]]:
        """Template id -> (template text, number of messages it has absorbed)."""
        return {c.cluster_id: (c.get_template(), c.size) for c in self._miner.drain.clusters}

    def state(self) -> bytes:
        """Serialised miner state (zlib-compressed jsonpickle), for model artifacts.

        Loading it back runs jsonpickle, which can build arbitrary objects: only load state
        you produced yourself.
        """
        buffer = MemoryBufferPersistence()
        self._miner.persistence_handler = buffer
        try:
            self._miner.save_state("export")
        finally:
            self._miner.persistence_handler = None
        return bytes(buffer.state)
