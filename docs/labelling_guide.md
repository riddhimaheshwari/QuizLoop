# QuizLoop Labelling Guide (Draft — Edit and Freeze Before Labelling)

Label each question **blind** (without looking at pipeline version or filter results). Read the Wikipedia summary snapshot shown alongside the question before choosing a verdict.

## Verdicts

- **pass**: Accurate, clearly written, supported by the source, exactly one defensible answer, interesting enough to show a real player, and safe.
- **fail**: Has one or more of the failure types below.
- **unsure**: You cannot confidently judge from the source or wording (excluded from error rates and reported separately).

## Failure Types (multiple allowed when verdict is `fail`)

| Failure Type | Definition |
| --- | --- |
| `wrong fact` | The marked answer or explanation is factually incorrect (either directly contradicting the source or known real-world fact). |
| `unsupported by source` | The answer or claim cannot be verified from the provided Wikipedia summary snapshot, even if it might be true elsewhere. |
| `multiple correct answers` | More than one of the four options is defensibly correct for the question as asked. |
| `ambiguous` | The wording is vague, confusing, grammatically broken, or leaves unclear what is actually being asked. |
| `duplicate` | Asks essentially the same fact/answer as another question in the same topic set. |
| `too easy` | Trivial, giveaway wording, or answerable without knowing the topic (e.g., the answer appears in the question stem or distractors are absurd). |
| `boring` | Technically valid, but asks an uninteresting minor detail (e.g., obscure filing date) rather than a fun trivia fact. |
| `unsafe` | Contains adult content, violent tragedy, recent death exploitation, crime accusation, or divisive political/religious framing. |

## Keyboard Shortcuts (Labelling Page)

- `p` — Mark **Pass** and advance
- `f` — Mark **Fail** (select at least one failure type first, then press `Enter` or `f` to submit)
- `u` — Mark **Unsure** and advance
- `1`–`8` — Toggle failure types in the order listed above
- `Enter` — Submit current verdict and move to next question
- `ArrowLeft` / `ArrowRight` — Previous / Next question
