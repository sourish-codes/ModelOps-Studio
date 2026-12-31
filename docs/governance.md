# Governance and audit

Local ModelOps Studio generates scoped credentials for administrator,
ML engineer, reviewer, viewer and prediction API client. Scope is enforced
at the API boundary. Client controls may reflect permissions for usability
but are not authentication or authorization.

The initial endpoint-role matrix is:

| Role | Read workspace | Train/evaluate/drift/retrain | Approve/reject | Deploy/rollback/manage schedules | Predict/feedback |
|---|---|---|---|---|---|
| Administrator | Yes | Yes | Yes | Yes | Yes |
| ML engineer | Yes | Yes | No | No | Yes |
| Reviewer | Yes | No | Yes | No | No |
| Viewer | Yes | No | No | No | No |
| Prediction client | No | No | No | No | Yes |

The administrator is deliberately privileged in the local scope. Reviewer
approval checks actor independence from training where applicable; deployment
is administrator-only. Exercise all five tokens with positive and negative
cases. Exact allowed operations follow server implementation. Review should record decision and rationale.
Access to sensitive dataset preview deserves a deliberate policy.

Major actions record a stable actor/role, event name, timestamp, resource ID,
outcome and reason where relevant. Never write raw tokens, passwords or
unnecessarily sensitive payloads to audit records. Ordinary API routes do not
allow editing or deleting past events. A local administrator with OS/database
access can still modify data; no claim of tamper-proof audit or regulatory
certification is made.

Lineage allows a deployed response version to be traced back through release,
approval, gate, model artifact checksum, run, job and dataset version. Inspect
each ID rather than relying on name-based joins or a mutable alias.
