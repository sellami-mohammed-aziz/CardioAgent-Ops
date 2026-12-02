#!/usr/bin/env bash
# Prerequis : CLI vault installee, VAULT_ADDR et VAULT_TOKEN (root) exportes, GITHUB_REPO=owner/repo
set -euo pipefail
: "${VAULT_ADDR:?}"; : "${VAULT_TOKEN:?}"; : "${GITHUB_REPO:?ex: aziz/cardioagent-ops}"

vault secrets enable -path=secret kv-v2 || true

vault policy write cardioagent-ci - <<'EOF'
path "secret/data/cardioagent/*" {
  capabilities = ["read"]
}
EOF

vault auth enable jwt || true

vault write auth/jwt/config \
  oidc_discovery_url="https://token.actions.githubusercontent.com" \
  bound_issuer="https://token.actions.githubusercontent.com"

# Seul le workflow de CE depot, sur la branche main, peut lire les secrets
vault write auth/jwt/role/github-cardioagent - <<EOF
{
  "role_type": "jwt",
  "user_claim": "repository",
  "bound_audiences": ["vault-cardioagent"],
  "bound_claims": { "repository": "${GITHUB_REPO}", "ref": "refs/heads/main" },
  "token_policies": ["cardioagent-ci"],
  "token_ttl": "15m"
}
EOF
echo "Vault configure."
