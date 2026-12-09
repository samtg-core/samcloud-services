## 2026-12-09 — deploy-host.sh stages the commit's own host configs

- `deploy/sealed/deploy-host.sh` reads `deploy/hosts/<host>/` (with `host.env`) from `<commit>` through `git archive`, not from the working tree. A stage of one commit from a checkout of another used to carry the checkout's configs.
- Staging ships `restart-held.sh` into the deploy directory, so a staged composition can be switched by hand without a second run.
- `tests/test_deploy_host_configs.py` runs the script against a fake `ssh`, with an older commit staged from a dirty newer checkout.
