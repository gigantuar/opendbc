# CactiPilot's opendbc

This is the car code of [CactiPilot](https://github.com/gigantuar/openpilot), my personal fork of sunnypilot that focuses on the CAN FD Hondas. It is [sunnypilot's opendbc](https://github.com/sunnypilot/opendbc) with a short list of changes on top, nearly all of them in the Honda code. I worked the changes out on one car, a 2026 Honda Pilot, and that's the only car they've been driven on.

What the changes do, and what to know before using them, is in [CactiPilot's README](https://github.com/gigantuar/openpilot#for-can-fd-hondas). For the details, read the [commit messages](https://github.com/gigantuar/opendbc/commits/cp-staging). Each one says what it changes and why, including what is sent to the car and what the panda allows.

## Branches

| Branch | What it is |
| --- | --- |
| `cp-staging` | sunnypilot's opendbc plus the changes. Both of CactiPilot's installable branches, `cp-staging` and `cp-release`, are built on it |
| `cp-staging-next` | Where I work. It gets rebuilt and force-pushed |
| `cp-staging-base` | The sunnypilot commit the changes sit on |
| `master` | sunnypilot's `master`, untouched and not used |

CactiPilot's `cp-staging` uses the tip of `cp-staging` here. Its `cp-release` uses the commit its release tag names, `cp-v<sunnypilot version>-<n>`, which has the same tag here.

## opendbc

[opendbc](https://github.com/commaai/opendbc) is comma's library of car interfaces. It holds the message definitions, the car code and the panda's safety code. To learn how it is organized and how a car is ported, see [its README](https://github.com/commaai/opendbc#readme) and [comma's docs](https://docs.comma.ai). It is released under the [MIT License](LICENSE).
