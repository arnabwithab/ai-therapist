# Security Policy

## Reporting a vulnerability

**Do not open a public issue.** Report privately via
[GitHub Security Advisories](https://github.com/arnabwithab/ai-therapist/security/advisories/new)
(private vulnerability reporting).

Include: what you found, where (file/endpoint/commit), steps to reproduce,
and impact if exploited. Redact secrets — never paste tokens or keys.

Expect an initial response within 7 days. This is a college demo project
maintained part-time, so fixes land on a best-effort basis; critical issues
(RCE, secret exposure, prompt/data exfiltration via the API) come first.

## Scope

In scope: `backend/`, `src/`, `Makefile` targets, and the default configs
that ship in this repo. Out of scope: the vendored
`frontend/index.html` (upstream Local-LLM-Chat — report
upstream), third-party model weights, and findings that require a
committed `.env` or other ignored file (see "Never commit" in
`CONTRIBUTING.md` — secrets must never be in the repo in the first place).

## Ground rules

- No secrets in code, issues, or PRs (`.env`, `HF_TOKEN`, API keys).
- Dependencies are pinned in `uv.lock`; flag vulnerable pins via a
  private report, not a public PR, if exploitation is non-obvious.


## Crisis router and helpline safety

The F029 crisis-risk router (`backend/core/crisis.py`) is an experimental **default-off, fail-open** research gate (`CRISIS_ROUTER=off` by default; on probe/vLLM errors normal generation proceeds). It is not a medical-device safeguard or crisis service.

Helpline numbers in any hard-coded safety reply must be verified against official provider/government pages before edits (verified 2027-01-02: emergency `112`; Tele MANAS `14416`; Vandrevala Foundation official listing `+91 9999 666 555`). The former F029 `CRISIS_REPLY` discrepancy (`1860-2662-345`) was fixed with owner approval on 2027-01-02: `CRISIS_REPLY`, `CRISIS_RESOURCES` and the UI support card (`crisis.HELPLINES`) all use `+91 9999 666 555`.
