# Keep the user's message when the reply fails (#301, bridge half)

Approved by the owner on 2026-12-24 (decision sheet v1; S11 and S12 added the same day, after a review of the plan). `[S1]` and so on name the sheet's lines.

## Problem

`respond()` writes the user's message and the reply together, after the reply has arrived. When the model call fails (an expired login, a usage limit, a crash, the app closing), nothing is written: the message is gone from the conversation, she never learns it existed, and no memory can form from it. The app half (#323) gives the text back to the composer, so sending it again is the normal next step.

## Design

- **When.** The user's message is appended to the active-conversation file after this turn's context and earlier lines have been read, and before any model call, the compaction call inside `apply_budget` included [S1, S2]. The prompt of a message answered the first time is byte-for-byte what it is today [S2].
- **The reply.** The image rows and the reply are appended when the reply arrives. If the first write failed, message, image rows and reply are appended together, as today [S3]. `persistence_ok` in the result keeps its meaning: the whole turn is on disk.
- **Unanswered** means that no reply follows the message. Nothing is stored for it, and nothing in her prompt mentions it [S7, S8].
- **Sending it again.** When the last line of the conversation is a user line with exactly the text being sent, that line is used: it is left out of the history, the prompt shows the message once with the time it was first sent, no second line is written, and the reply follows it [S5, S9, S10]. The text compared is the one that is stored, so it includes the lines for attached files.
- **For how long.** The line is used again until 30 minutes after it was written, the gap that also ends a session (`_SESSION_GAP_MINUTES`). Later, or when its time cannot be read, the message gets a new line with the new time [S11]. Silence is read from the last user line, so a late resend on the old line would look like hours away.
- **Already read by the memory pass.** When the session's extraction cursor is at or past that line, or a pass is running right now (it holds the session's extraction lock), the line is not used again. A second line is written, so the reply is never extracted without its question [S6].
- **Stop.** The model call behind a reply cannot be cancelled. When the client has left (Stop, or a closed window), `/stream` keeps the conversation's lock until the reply has ended and is written [S12]. Until then a new message is refused with `session_busy`, and the app gives the text back; a snapshot or a close waits. Before, the lock was let go at the next frame that could not be sent, about 15 seconds later. When the bridge itself stops, it waits here until its grace time (30 seconds) is over, as it does for every open connection. The app shows a plain sentence for `session_busy` instead of the code.
- **Last seen.** `presence_state.record_inbound_turn` runs when the message is written, whether or not the reply arrives. On a resend it gets the time of the resend [S4]. Nothing reads that field for silence today.

No new file, field or setting. An older brain reads the same rows.

## Wiring

- **Reads:** the active-conversation file and the extraction cursor (`read_cursor`).
- **Feeds,** through that file: the next turn's history, memory extraction, compaction and rollover, the archive, `/chat/history` (so a reload shows the message), body energy and session length, the felt-time chat log, reply-lag and presence statistics.
- An unanswered message is now extracted into memory like any other line, once the conversation has been quiet for 5 minutes.

## Tests

Through the real `respond()`, in a temp home, with a provider that fails:

- the message is on disk while the model call runs, and after it failed; the reply follows it when it succeeds;
- the prompt of a first-time message is unchanged (messages and options compared with the code before the change);
- a resend stores the message once, with the first time, and the prompt holds it once; also after several failures, after a restart, and with an attached file;
- a resend after another message, after 30 minutes, or after or during a memory pass, writes a second line;
- a failed first write still stores the pair, in order;
- a rollover while the reply is on its way leaves message and reply in the successor, in order;
- last seen moves on a failed turn, and to the resend's own time;
- on a real bridge and socket: after Stop, a new message is refused until the reply has ended, and a snapshot or close waits for it; a reply that fails after the client left frees the conversation; an unanswered message is extracted, and its resend is extracted together with the reply.

## Known states

- A failure while her context is being built, before the write, still loses the message. That step makes no model call.
- After a failed first try, the message counts as contact. A user back after three days reads as just back on the resend, where the prompt of the first try still said three days; and during any reply `get_body_state` already counts the message being answered.
- A failed one-shot `nell chat "…"` leaves a conversation with only that line, and each new command starts another one.
- When a disk takes the first write but fails to confirm it, the message is written again with the reply and shows twice.
- A stopped reply that takes long keeps the conversation busy that long.

## Deferred

Nothing.
