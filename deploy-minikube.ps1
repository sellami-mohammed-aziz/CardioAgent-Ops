# Deploy to Minikube (6 microservices CardioAgent-Ops)
$ErrorActionPreference = 'Continue'

# Set a writable Minikube home directory inside the project
$minikubeHome = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "minikube-home"
$env:MINIKUBE_HOME = $minikubeHome
Write-Host "MINIKUBE_HOME set to $env:MINIKUBE_HOME"

# Verifier / Demarrer Minikube
Write-Host "--- Verification / Demarrage de Minikube ---"
minikube status 2>$null
if ($LASTEXITCODE -ne 0) {
    minikube start --driver=docker --cpus=2 --memory=4000 --wait=all
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Echec du demarrage de Minikube (code $LASTEXITCODE). Verifiez que Docker Desktop est lance."
        exit 1
    }
}

# Verifier que le contexte minikube est actif
Write-Host "--- Configuration du contexte kubectl ---"
kubectl config use-context minikube
kubectl cluster-info

# Pointer Docker CLI vers le daemon Docker interne de Minikube
Write-Host "--- Configuration de docker-env Minikube ---"
& minikube -p minikube docker-env --shell powershell | Invoke-Expression

# Construire les images locales dans Minikube
# Note: vector-db utilise qdrant/qdrant:latest (port 6333) et llm-server est desactive en local (mockMode=true)
if (-not (Test-Path "./audio-engine/final_bundle")) {
    New-Item -ItemType Directory -Force "./audio-engine/final_bundle" | Out-Null
}

$builds = @(
    @{ Name = "audio-engine";       Dockerfile = "./audio-engine/dockerfile" },
    @{ Name = "agent-orchestrator"; Dockerfile = "./agent-orchestrator/Dockerfile" },
    @{ Name = "api-gateway";        Dockerfile = "./api-gateway/Dockerfile" },
    @{ Name = "mlflow-server";      Dockerfile = "./mlflow-server/Dockerfile" }
)
Write-Host "--- Build des images applicatives dans Minikube ---"
foreach ($b in $builds) {
    $svc = $b.Name
    $df  = $b.Dockerfile
    Write-Host "Building cardioagent-local/${svc}:latest (from ${df}) ..."
    docker build -f "$df" -t "cardioagent-local/${svc}:latest" "./${svc}"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Echec du build pour $svc"
        exit 1
    }
}

# Pre-charger qdrant/qdrant:latest dans Minikube si absent
$hasQdrant = docker images -q qdrant/qdrant:latest
if (-not $hasQdrant) {
    Write-Host "Pulling qdrant/qdrant:latest dans Minikube ..."
    docker pull qdrant/qdrant:latest
}

# Nettoyer une eventuelle release Helm bloquee en pending-*
$helmStatusJson = helm status cardio -n cardioagent -o json 2>$null
if ($LASTEXITCODE -eq 0 -and $helmStatusJson) {
    $helmStatus = ($helmStatusJson | ConvertFrom-Json).info.status
    if ($helmStatus -like "pending-*") {
        Write-Host "Release Helm bloquee ($helmStatus), nettoyage avant reinstallation..."
        helm uninstall cardio -n cardioagent
    }
}

# Creer le namespace et le secret Kubernetes (alimente par Vault en CI/CD ou valeurs locales)
Write-Host "--- Creation du namespace et du secret Kubernetes ---"
kubectl create namespace cardioagent --dry-run=client -o yaml | kubectl apply -f -
$lfPub = if ($env:LANGFUSE_PUBLIC_KEY) { $env:LANGFUSE_PUBLIC_KEY } else { "pk-lf-local-minikube" }
$lfSec = if ($env:LANGFUSE_SECRET_KEY) { $env:LANGFUSE_SECRET_KEY } else { "sk-lf-local-minikube" }
kubectl -n cardioagent create secret generic cardio-secrets `
    --from-literal=LANGFUSE_PUBLIC_KEY="$lfPub" `
    --from-literal=LANGFUSE_SECRET_KEY="$lfSec" `
    --dry-run=client -o yaml | kubectl apply -f -

# Deployer le chart Helm complet (6 micro-services)
Write-Host "--- Deploiement du chart Helm helm/cardioagent-ops ---"
helm upgrade --install cardio ./helm/cardioagent-ops `
    -f ./helm/cardioagent-ops/values-minikube.yaml `
    --namespace cardioagent `
    --wait `
    --timeout 15m

if ($LASTEXITCODE -ne 0) {
    Write-Error "Echec du deploiement Helm."
    exit 1
}

# Afficher les pods et services
Write-Host "--- Pods dans le namespace cardioagent ---"
kubectl -n cardioagent get pods -o wide

Write-Host "--- Services dans le namespace cardioagent ---"
kubectl -n cardioagent get svc -o wide

# Health check sur api-gateway
$nodePort = kubectl -n cardioagent get svc cardio-api-gateway -o jsonpath="{.spec.ports[0].nodePort}" 2>$null
$minikubeIp = minikube ip 2>$null

if ($nodePort -and $minikubeIp) {
    Write-Host ""
    Write-Host "=== Health Check ==="
    Write-Host "URL: http://${minikubeIp}:${nodePort}/health"
    try {
        $resp = Invoke-WebRequest -Uri "http://${minikubeIp}:${nodePort}/health" -TimeoutSec 10
        Write-Host "Status: $($resp.StatusCode)"
        Write-Host "Body: $($resp.Content)"
    } catch {
        Write-Host "Health check via NodePort non joignable directement, utilisez : minikube service -n cardioagent cardio-api-gateway"
    }
}

Write-Host ""
Write-Host "=== Deploiement termine ==="
