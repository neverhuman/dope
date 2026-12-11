# Security policy

## Supported versions and status

Security fixes target the current development branch (`main`) and the latest
released `dope-engine-v*` line. Alpha versions, uncertified engine releases, and
historical research receipts are not certified deployments. See
[docs/release.md](docs/release.md) and
[docs/signed-engine-release.md](docs/signed-engine-release.md) for the
scientific certification and signed-release gates.

## Reporting a vulnerability

Do not open a public issue for a vulnerability. Report security issues through
either VEOX coordinated disclosure channel:

- GitHub private vulnerability reporting on the
  [repository Security page](https://github.com/neverhuman/dope/security/advisories/new)
- Email `security@veox.ai` (VEOX security contact)

If neither channel is reachable, contact a maintainer through their GitHub
profile and ask for a private channel before sending details. Do not put
secrets, private datasets, exploit inputs containing source values, or machine
credentials in a public issue or unencrypted public message. Include the
affected commit or release tag, component (`engine/`, `dope-kernel`,
`ops/merge_guard`, workflows), reproduction steps, impact, and a minimized
synthetic example when possible.

## Coordinated disclosure and caveats

VEOX and DOPE maintainers aim to acknowledge private reports promptly when
available, coordinate a disclosure timeline with the reporter, and publish an
advisory after a fix can be deployed (with reporter credit unless you prefer to
remain anonymous). There is no promised response SLA or bug bounty.

An empirical privacy evaluation does not establish formal differential privacy
or regulatory de-identification (such as HIPAA safe-harbor or expert
determination). Treat `.dope` artifacts and synthetic CSV outputs as derived
data.

## CI and supply-chain boundaries

Fork pull requests run only the `public-smoke` job on GitHub-hosted runners,
with read-only repository permissions and no repository or deployment secrets.
Checkout credentials are not persisted. The `cpu`, `paper-clean`, `security`,
and `jankurai-audit` jobs skip fork pull requests and run on GitHub-hosted
`ubuntu-24.04` / `ubuntu-24.04-arm` runners for same-repository pull requests
and configured branch pushes. Sealed evaluation labels and vendor weights are
excluded from public smoke tests.

Dependency policy is checked with [`deny.toml`](deny.toml) (`cargo deny`),
secret scanning runs via `gitleaks`, and RustSec advisories are checked via
`cargo audit` / `cargo deny`. Keep dependency and workflow checks enabled.
