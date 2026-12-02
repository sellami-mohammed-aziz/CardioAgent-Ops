#!/usr/bin/env bash
# Prerequis : VAULT_ADDR et VAULT_TOKEN exportes
#   LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY (sinon valeurs factices pour Minikube local)
set -euo pipefail
LANGFUSE_PUBLIC_KEY="${LANGFUSE_PUBLIC_KEY:-pk-lf-local-minikube}"
LANGFUSE_SECRET_KEY="${LANGFUSE_SECRET_KEY:-sk-lf-local-minikube}"

vault kv put secret/cardioagent/app \
  langfuse_public_key="$LANGFUSE_PUBLIC_KEY" \
  langfuse_secret_key="$LANGFUSE_SECRET_KEY"

echo "Secrets applicatifs (Minikube) ecrits dans HashiCorp Vault."
