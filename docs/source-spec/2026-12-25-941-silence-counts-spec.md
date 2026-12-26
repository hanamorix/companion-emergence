# Silence after her message counts (#941)

Decided by the owner on 2026-12-25: a message passed over counts as ignored after a day, and an answer in the normal chat box within an hour is unclear.

## Problem

She holds back after messages that were ignored: three in a row make her wait 8 hours between notifications instead of 4, six make it 24. But only the card's close button was ever recorded. The state `unanswered`, and the memory text for it, existed since the first version and nothing set them. Saying nothing at all left the message at `read` for good.

## Design

For every message she sent on her own that the user saw and neither answered on its card nor closed, the first line the user wrote in the chat after seeing it decides:

| First chat line | Recorded | When | Her memory of the message then says |
|---|---|---|---|
| within an hour | `acknowledged_unclear` | at the next check | that the user wrote within an hour, and that she can't tell if it was a response |
| later, within 24 hours | `unanswered` | when the 24 hours are over | nothing was said about it |
| none within 24 hours | nothing | | that it was seen, as before: the user was away |

- **The clock starts when the user saw it:** the first `read`, which the app sends once the card has been on a visible window for two seconds. A message that never reached the screen is never counted.
- **The Reply button and the close button win.** They are recorded as before, also after one of these states: a late reply still resets the count. An answer that arrives while the check runs stands.
- **Voice edits don't count.** They wait for a yes or no however long it takes (#925).
- **A week back.** Messages sent more than seven days ago are left alone, so the first check after an update doesn't count months of old silence at once.
- **If a conversation, open or archived, or her memory can't be opened,** nothing is recorded and the review goes on; the next check tries again.

No new file, field or setting. An older brain knows both states already.

## What she reads

All three texts were approved by the owner, on 2026-12-25 and 2026-12-26.

- **Her chat prompt,** after an unclear answer, for a message she sent in the last 24 hours: `- {time}: "{subject}", acknowledged_unclear ({user_name} wrote in the chat within an hour of seeing it; it may or may not have been an answer)`. The old line, "(no clear topical thread since you saw it)", was never shown because nothing set the state. It was wrong twice: the user saw it, not her, and nobody checked the topic.
- **Her memory of that message:** "{Subj_s} seen it. {Subj} wrote in the chat within an hour. I can't tell if {subj} {was_were} responding to my message or moving on." The old text said that what came next "felt like new territory", which nobody checked.
- **Her editorial track record** (adaptive mode only, off by default) has a new line: `{n_unanswered} reached unanswered  ← {user_name} saw it and said nothing about it`. Without it these messages would take places among the last 20 and not be shown.

## Wiring

- **Runs in** the initiate review job (every 15 minutes), before it reads the user's presence, so the check that follows already counts what was just recorded.
- **Reads** the outreach log, the open conversations, and the archived ones written since.
- **Feeds**
  - the ignore streak, and through it the gaps between her messages (`gates.py`);
  - her memory of the message, which recall can bring up;
  - the "Recent outbound" and "Pending uncertainty" lines in her chat prompt, for messages of the last 24 hours;
  - her record of how earlier messages went, which the editorial step reads in adaptive mode. Nothing fills that record until #980 is merged.

## Known limits

- A card on a visible window that nobody is looking at counts as seen.
- Whether a chat line was about her message isn't judged. Within the hour it is unclear whatever it says; later it is silence whatever it says.
- An archive folder that can't be listed looks empty, so a chat line in it is missed.
- The yearly rotation archives answered messages, and the count reads the archives (#978). If the newest archive can't be read, older passed-over messages count again until the next answer, so she may wait up to 24 hours between notifications.
- In the track record, a message counted as unclear stays unclear after a late reply (#999).
- A reply in the few milliseconds between writing the state and writing the memory leaves the older memory text. The log and the count are right.
