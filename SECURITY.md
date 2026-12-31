# Security policy

## Scope and support

ModelOps Studio is a local engineering and portfolio system. It is not a
certified production control plane, financial risk service, or multi-tenant
host. The initial supported mode is one trusted operator on one machine with
one API process and a bounded local training worker.

## Responsible reporting

Report potential vulnerabilities privately to the maintainer (Sourish Saha)
through an already authorized communication channel. Include the affected
version, a minimal reproduction based on synthetic data, expected and actual
behavior, and severity. Do not share secrets, personal data, or executable
untrusted artifacts. No guarantee of a remediation service-level agreement is
made.

## Operational boundaries

- Default to localhost. Container-internal bind is distinct from host exposure:
  Compose binds published port 8009 to `127.0.0.1` only.
- Keep runtime directories, role tokens, databases, uploaded datasets and model
  files private. Repository code and synthetic data generators are separate
  from runtime material. No credentials should be committed.
- Use separate role tokens. Authenticated operations must enforce RBAC on the
  server, not merely hide buttons.
- Do not upload arbitrary models or execute arbitrary training code. Internal
  model serialization is trusted only for a registered, checksum-verified
  locally generated artifact. Pickle/joblib deserialization can execute code;
  a checksum is integrity verification, not a trust guarantee.
- Treat uploaded content, metadata, prediction inputs and generated logs as
  untrusted; use documented bounds and avoid real personal data in demos.
- Keep Python/Node/Docker dependencies current within tested compatibility
  ranges; run dependency audits and record findings instead of claiming
  blanket safety.
- If file/database integrity or token secrecy is uncertain, stop the service.
  Rotate credentials according to the current configuration and revalidate
  every affected artifact before reactivation.

Public exposure, cloud hosting, third-party integrations, live customer data
or financial decisions require independent scope and security review plus the
owner's explicit approval.

See [security engineering](docs/security.md) and
[verification](docs/verification.md) for controls and remaining checks.

## Known dependency advisory

The clean Python 3.12 environment's unfiltered `pip-audit` scan on 29 December
2026 reported one transitive dependency advisory: Pillow 13.0.0,
CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9. The advisory concerns ImageMath
integer divide/modulo on crafted mode-I image pixels. The scanned advisory
listed **no fixed version** at this checkpoint. ModelOps Studio accepts CSV
and bounded Parquet, not image/TIFF uploads, and does not invoke Pillow's
ImageMath on uploaded content; Pillow is a transitive MLflow/matplotlib
dependency. This reduces the reachable scope, not a guarantee of security.

The finding is disclosed and must be reviewed when an upstream fix is available.
The CI check isolates this exact known advisory, so other findings still fail.
The unfiltered scan must remain part of release/security review. Do not expose
the service publicly until dependency and operational security review is complete.
