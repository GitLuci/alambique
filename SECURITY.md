# Security

Alambique handles sensitive material: your AI sessions, which often contain code, file
paths and, sometimes, credentials. Its security model is simple and local.

## What Alambique guarantees

- **Nothing leaves your machine.** There is no server, telemetry or upload. The only
  network traffic is what you start: the proxy forwarding your own requests upstream, the
  eval talking to the model server you point it at, and training downloading base models.
- **The proxy listens only on `127.0.0.1`.** The bind address is fixed; there is no option
  to expose it.
- **Authentication headers are never stored.** The proxy forwards `Authorization` and
  `x-api-key` upstream and forgets them; a test checks that the API key never reaches the
  database or its WAL files.
- **Secret scrubbing cannot be disabled.** Every interaction is scrubbed before it can be
  exported; nothing with `scrub_status = pending` is ever exported.

## What it does not guarantee

- **Scrubbing is pattern-based.** It catches common key and token formats, credentials in
  URLs and `password = ...` assignments, but it cannot recognize every secret. Review your
  exports before training or sharing anything.
- **Your local store is plain SQLite.** Protect `~/.alambique/` like any other folder that
  holds your work: disk encryption, backups, permissions.
- **A trained model can memorize its training data.** Do not share a model trained on data
  you would not share.

## Reporting a vulnerability

Please report security issues privately through GitHub's
[security advisories](https://github.com/GitLuci/alambique/security/advisories/new)
rather than in a public issue. Include steps to reproduce and the version or commit you
tested.
