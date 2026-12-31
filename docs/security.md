# Security engineering and threat model

## Trust boundary

ModelOps Studio is intended for one person's local development machine.
Browsers and remote HTTP clients are untrusted; runtime files and the internal
trainer run with the local operator's privileges. A malicious administrator
who can replace the code, metadata database and artifacts is outside this
initial boundary. Do not interpret localhost or hashes as complete protection.

| Threat | Mitigation design | Evidence to verify |
|---|---|---|
| Unauthenticated operation | Generated local role bearer tokens | Invalid/missing token tests |
| Role escalation | Server-side endpoint authorization | Engineer vs reviewer vs predictor tests |
| Browser leakage | Same-origin serving, token fragment cleared, no source secrets | UI/network inspection |
| Oversized upload/workload | Byte/row/column/queue/time and validation bounds | Boundary and overload tests |
| Path traversal | Store-generated paths, containment checks | Malicious ID/archive/path fixtures |
| Arbitrary training code | Allowlisted algorithms and hyperparameters | Invalid configuration tests |
| Executable model loading | No model upload API, trusted worker artifacts, hash/path checks | Corrupt/unapproved file tests |
| Failed release | Verify and warm before atomic switch | Existing version still predicts |
| Credential disclosure | Runtime access file private; redact tokens from logs/audit | Source/deliverable inspection |
| Sensitive observations | Synthetic demo; bounded metadata and telemetry | Retention and feedback checks |
| Dependency vulnerability | Pin coherent versions and run audits | Actual scan output and triage |
| Host exposure | Loopback default; container published to loopback | Bind and port checks |

No table entry is a claim of independently audited production security. See
[verification](verification.md) for actual tests and limits.

## Local credentials

`<data>/local-access.json` is generated at runtime and contains bearer
secrets scoped to admin, engineer, reviewer, viewer and predictor roles. It
must not be committed or put in a source bundle. Limit file access to the
local operator. Use only the authorized login flow; never store a token in the
frontend source, command output posted to chat or public screenshot. Browser
session access is not durable account management. Close the session/sign out
when using a shared machine. Rotation should invalidate old credentials, not
be confused with signing out of one tab.

## Trusted serialization

Joblib/pickle-like model artifacts can execute code during deserialization.
Use only internally generated records written by the trusted trainer. Validate
model path containment and recorded SHA-256 first; hashes detect accidental
corruption but cannot defend against an attacker who controls both bytes and
DB. Do not deserialize arbitrary user-provided files. If remote artifact
sharing is needed, redesign with explicit trusted types/signatures and an
independent security review.

## Exposure and runtime hygiene

Default bound host is 127.0.0.1. Docker container listens inside its isolated
network; Compose publishes to 127.0.0.1 on the host. Do not run arbitrary
`--host 0.0.0.0` on the host or port-forward the local API. Docker runs
non-root with dropped capabilities and persistent private storage. Keep
runtime storage, logs, uploaded data, tokens and model artifacts separate
from repository. Backups contain secrets/private data and need restricted
access.

The configuration has no public GitHub publication or externally hosted
service. Credentials/real data are not required for synthetic verification.
Production would additionally require HTTPS, identity federation and
short-lived sessions, tenant isolation, stronger resource controls,
encrypted storage, audited operational policies, independent penetration
testing, monitoring retention/privacy review, backups and disaster recovery.

### Local hardening verification

The API enforces one runtime directory owner via an OS file lock, preventing a
second server from interfering with worker reconciliation or release state.
Browser auto-open occurs only after the actual Uvicorn server binds; failed binds
never open a token-bearing URL. The scheduler claims due intervals in a
transaction and preserves a concurrent disable; already-claimed work may finish.
Dataset parsing runs off the API event loop. Worker supervision retains and reaps
its owned subprocess before dispatching another; any unregistered generated
artifact left by a crash is quarantined on startup.

The unfiltered clean-environment dependency scan surfaced one transitive Pillow
advisory (CVE-2026-137940), without a published fix at the scan time. ModelOps
Studio neither accepts image uploads nor performs ImageMath processing on
user-supplied images. This risk is scoped, not dismissed; see SECURITY.md for
the exact exception and release limitation.
