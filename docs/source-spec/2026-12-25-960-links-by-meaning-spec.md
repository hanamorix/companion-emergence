# Links by meaning (#960)

**Problem.** Links between memories fade, and almost nothing made new ones: `add_memory` links by keyword, `search_memories` adds a little, the consolidation gate linked only corrections and continuations, and passive recall makes none on purpose. In time a persona has no links left, and everything that reads them goes quiet. The other half of #960, links fading twice in one tick, is #983.

**Decision (owner, 2026-12-25): new memories and dreams.** A new memory is linked to the few most similar ones when it is saved. A dream about a memory without links brings in memories with a similar meaning and links those. Both are bounded. Passive recall still makes no links.

## Behaviour

- **At the gate** (`consolidation._dispatch`, promote branch): once the row and its vector are stored, the new memory is linked to the 3 memories most like it. A link that exists keeps its weight, so a correction stays at 5.
- **In a dream** (`DreamEngine.run_cycle`): only when links bring no neighbour. The 3 memories most like the seed stand in the prompt as neighbours, and are linked to it once the dream is dreamed. A dry run, a denied slot or a failed call links nothing.
- **Which memories:** active, not fading, with a vector, of any type except two. `grief_event`: the dream prompt for a loss says not to weave it together with other experiences. `kindled_peer`: what a peer said must be shown as a peer's words, and a dream would not. Neither gets links this way. They are read again just before linking, because a memory can fade or go while the dream's model call runs.
- **Numbers** (`dev_constants.ALIKE_LINK_*`): 3 links of weight 0.5, the weight `add_memory` starts at, which fades in about 50 days unless a dream strengthens it. A memory with 10 links or more is no longer chosen, so one memory cannot become a neighbour of everything.
- **No similarity floor.** What a cosine value means depends on the embedding model; a floor would be tied to one model. Only the order is used, so a memory unlike all others is still linked to its nearest three.
- **When it fails:** a missing vector, an embedding model not built yet or a storage error means no links by meaning. The memory is saved, and the dream dreamed and logged, all the same.

## Wiring

- **Reads:** the vectors already stored (`embedding_matrix.stacked`), memory state and type, the number of links a memory has. No model call and no new embedding.
- **Feeds** (all readers of `hebbian_edges`, unchanged):
  - dreams: more neighbours, whose feelings go into the dream memory as any neighbour's do;
  - forgetting: links count towards salience, so a linked memory fades later;
  - recall: links add to ranking;
  - recall resonance (`initiate/resonance.py`): compares a memory's links with their own running mean, so a new link to a memory not touched for 7 days can now propose a reach-out. The existing limits hold (once a day per memory, the shared gates, the editorial review);
  - narrative arcs: joining needs weight 3, so these links bring nothing in. In a full arc, a member's salience decides who goes, and links add to that a little.
- **Live path and test:** heartbeat → gate and dream, `test_the_heartbeat_links_what_it_saves_and_what_it_dreams_of`.

## Known limits

- Only memories that go through the consolidation gate are linked when saved. Those written directly (`add_memory`, which links by keyword, the journal, her own messages, a peer's words) are not.
- A memory saved while the embedding model is not ready is not linked later by the backfill; a dream about it, or a new memory like it, can still link it.
- Existing memories are not linked in one go. They gain links as new memories and dreams reach them.
- After the links that brought it neighbours fade, a dream finds neighbours by meaning again.
