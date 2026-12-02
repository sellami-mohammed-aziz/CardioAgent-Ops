#!/usr/bin/env bash
# Prerequis : VAULT_ADDR et VAULT_TOKEN exportes, ainsi que :
#   OCI_USER_OCID OCI_TENANCY_OCID OCI_FINGERPRINT OCI_REGION OKE_CLUSTER_OCID OCI_KEY_FILE
#   LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY   (compte Langfuse Cloud ; sinon mets des valeurs bidon et ENABLE_TRACING=false)
set -euo pipefail
: "${OCI_USER_OCID:?}"; : "${OCI_TENANCY_OCID:?}"; : "${OCI_FINGERPRINT:?}"
: "${OCI_REGION:?}"; : "${OKE_CLUSTER_OCID:?}"; : "${OCI_KEY_FILE:?chemin du .pem}"
: "${LANGFUSE_PUBLIC_KEY:?}"; : "${LANGFUSE_SECRET_KEY:?}"

vault kv put secret/cardioagent/oci \
  user_ocid="$OCI_USER_OCID" \
  tenancy_ocid="$OCI_TENANCY_OCID" \
  fingerprint="$OCI_FINGERPRINT" \
  region="$OCI_REGION" \
  cluster_ocid="$OKE_CLUSTER_OCID" \
  private_key=@"$OCI_KEY_FILE"

vault kv put secret/cardioagent/app \
  langfuse_public_key="$LANGFUSE_PUBLIC_KEY" \
  langfuse_secret_key="$LANGFUSE_SECRET_KEY"

echo "Secrets ecrits dans Vault."
