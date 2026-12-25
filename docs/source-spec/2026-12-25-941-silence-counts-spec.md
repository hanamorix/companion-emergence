# Silence after her message counts (#941)

Decided by the owner on 2026-12-25: a message passed over counts as ignored after a day, and an answer in the normal chat box within an hour is unclear.

## Problem

She holds back after messages that were ignored: three in a row make her wait 8 hours between notifications instead of 4, six make it 24. But only the card's close button was ever recorded. The state `unanswered`, and the memory text for it, existed since the first version and nothing set them. Saying nothing at all left the message at `read` for good.

## Design

For every message she sent on her own that the user saw and neither answered on its card nor closed, the first line the user wrote in the chat after seeing it decides:

| First chat line | Recorded | When | Her memory of the message then says |
|---|---|---|---|
| within an hour | `acknowledged_unclear` | at the next check | she can't tell if it was a response |
| later, within 24 hours | `unanswered` | when the 24 hours are over | nothing was said about it |
| none within 24 hours | nothing | | that it was seen, as before: the user was away |

- **The clock starts when the user saw it:** the first `read`, which the app sends once the card has been on a visible window for two seconds. A message that never reached the screen is never counted.
- **The Reply button and the close button win.** They are recorded as before, also after one of these states: a late reply still resets the count. An answer that arrives while the check runs stands.
- **Voice edits don't count.** They wait for a yes or no however long it takes (#925).
- **A week back.** Messages sent more than seven days ago are left alone, so the first check after an update doesn't count months of old silence at once.
- **If a conversation can't be read,** nothing is recorded and the review goes on; the next check tries again.

No new file, field, setting or text. An older brain knows both states already.

## Wiring

- **Runs in** the initiate review job (every 15 minutes), before it reads the user's presence, so the check that follows already counts what was just recorded.
- **Reads** the outreach log, the open conversations, and the archived ones written since.
- **Feeds**
  - the ignore streak, and through it the gaps between her messages (`gates.py`);
  - her memory of the message, which recall can bring up;
  - the "Recent outbound" and "Pending uncertainty" lines in her chat prompt, for messages of the last 24 hours;
  - her record of how earlier messages went, which the editorial step reads (working since #979).

## Known limits

- A card on a visible window that nobody is looking at counts as seen.
- Whether a chat line was about her message isn't judged. Within the hour it is unclear whatever it says; later it is silence whatever it says.
- A reply in the few milliseconds between writing the state and writing the memory leaves the older memory text. The log and the count are right.
