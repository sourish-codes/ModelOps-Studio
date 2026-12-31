# DevOps, reproducible setup and recovery

## Local run

Create an independent virtual environment using compatible dependency wheels,
install `requirements.txt`, and build the Vite frontend via the committed
npm lock file and `npm ci`. Run the launcher from repository root, default
localhost only:

```bash
python -m modelops.launch --port 8009 --open-browser
```

Use an interpreter validated for the dependency set. Windows virtual
environment activation is optional; invoke
`.venv\Scripts\python.exe` directly if shell policy prevents activation.

A typical source folder contains `modelops/`, `frontend/`, `tests/`,
`docs/` and `benchmarks/`; runtime state is generated separately. The
configuration variable `MODELOPS_DATA_DIR` changes the private runtime base.
When testing, use a fresh throwaway data directory and preserve the user's
actual database and credentials. Avoid changing existing project environments.

## Container

```bash
docker compose config
docker compose up --build
curl --fail http://127.0.0.1:8009/health
docker compose down
```

The multi-stage build uses Node for frontend compilation and a slim Python
3.12 runtime. Only the compiled frontend and server source are copied into
the runtime image; local data, source secrets and environments are excluded.
The service runs with UID/GID 10001, no added capabilities, and
`no-new-privileges`. Compose maps port 8009 to host loopback, initializes
signal handling, and mounts a named persistent data volume.

If host port 8009 is occupied, change only the host-side mapping to another
unused loopback port. Never bind the host interface publicly by accident.
The engine must be running; Docker client installation alone doesn't prove
container support. The health check polls the minimal HTTP endpoint; inspect
the application release state separately.

Don't run `docker compose down -v` merely to restart. It intentionally
removes application runtime data. For backup, stop writes gracefully and
copy the entire private dataset/model/metadata/tracking directory together;
a SQLite file alone doesn't include linked artifacts or all tracking state.
Restore into a separate test directory first, verify integrity/lineage and
perform a prediction before using it. No tested backup-restore guarantee is
claimed without evidence.

## CI

The checked-in workflow, not yet uploaded or run on GitHub, defines backend
tests/coverage, Python static checks (format reporting advisory during initial
integration), frontend type/build checks (lint runs when configured), dependency audits and real Docker
container build/smoke validation. Use read-only repository permissions and
no required secret/GPU. Check local results and report vulnerabilities honestly
instead of disabling failing tests or merging a broken workflow.

References:
- [GitHub Python build/test guidance](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [Official setup-node action](https://github.com/actions/setup-node)
- [Official setup-python action](https://github.com/actions/setup-python)

Later publish only with the owner's explicit permission. No payment or
cloud service is required for the initial local workflow. On any failure
inspect the specific error, correct the issue and re-run the same verification
rather than claiming configured equals executed.
